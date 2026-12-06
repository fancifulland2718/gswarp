"""Profile warm default 3DGS with a fixed visible set and six trainable inputs.

The compact case has prebuilt leaf tensors. The gather and prefilter controls
keep the full input leaves and propagate dense gradients through index_select.
"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import wraps
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch

from binning_readback import intervention, native_forward
from gswarp.fused_ssim import fused_ssim
from sh_ablation.integration import clock_reader, timed_stage
from warp_versions import raster_inputs, rasterizer, torch, wp


@dataclass
class Case:
    name: str
    inputs: dict
    active: torch.Tensor
    scale: int


def fixtures():
    source, fixture_settings = raster_inputs()
    settings_type = type(fixture_settings)
    settings = settings_type(**{k: v for k, v in fixture_settings._asdict().items()
                                if k not in settings_type._field_defaults})
    assert settings.sh_degree == 3 and settings.auto_tune and settings.binning_sort_mode is None
    source_ids = torch.arange(len(source["means3D"]), device="cuda")
    live = source["means3D"][:, 2] > 0
    visible, culled = source_ids[live], source_ids[~live]
    assert visible.numel() == 36842
    extra = 65536 - len(visible)
    sample = culled[torch.arange(extra, device="cuda") * len(culled) // extra]
    cases = []
    for name, ids, scale in (
        ("compact", visible, 5), ("mixed65", torch.cat((visible, sample)).sort().values, 5),
        ("grouped", torch.cat((visible, culled)), 5), ("mixed", source_ids, 5),
        ("small", source_ids, 1), ("wide", source_ids, 12),
    ):
        with torch.no_grad():
            inputs = {k: v.index_select(0, ids) if v.numel() else v for k, v in source.items()}
            inputs["scales"].mul_(scale)
            active = live[ids].nonzero().flatten()
            assert torch.equal(ids[active], visible)
        for k, v in inputs.items():
            v.requires_grad_(source[k].requires_grad)
        cases.append(Case(name, inputs, active, scale))
    return settings, cases


def objective(rgb, target):
    image = rgb.unsqueeze(0)
    return 0.8 * (image - target).abs().mean() + 0.2 * (1 - fused_ssim(image, target))


def task(case, engine, settings, cuda_root):
    data = case.inputs
    leaves = {k: v for k, v in data.items() if v.requires_grad}
    digest = None
    if engine == "cuda":
        forward, digest = native_forward(cuda_root, data, settings)
    else:
        renderer = rasterizer.GaussianRasterizer(settings)

        def forward():
            inputs = data
            if engine in ("gather", "prefilter"):
                ids = case.active if engine == "gather" else renderer.markVisible(data["means3D"]).nonzero().flatten()
                inputs = {k: v.index_select(0, ids) if v.numel() else v for k, v in data.items()}
            return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)
    return forward, leaves, digest


def assess(case, engine, forward, leaves, target):
    out = forward()
    rgb, radii = out[:2]
    loss = objective(rgb, target)
    gradients = torch.autograd.grad(loss, tuple(leaves.values()))
    output_ids = case.active if len(radii) == len(case.inputs["means3D"]) else torch.arange(len(radii), device=radii.device)
    assert torch.equal((radii > 0).nonzero().flatten(), output_ids)
    inactive = case.inputs["means3D"][:, 2] < 0
    for gradient in gradients:
        assert torch.count_nonzero(gradient[inactive]).item() == 0
    active = {k: g[case.active].detach() for k, g in zip(leaves, gradients)}
    images = {"rgb": rgb.detach()}
    if engine == "cuda":
        images["depth"] = out[2].detach()
    else:
        images.update(depth=out[2].depth.detach(), alpha=out[2].alpha.detach())
    return dict(loss=loss.item(), pairs=rgb.grad_fn.num_rendered, images=images,
                radii=radii[output_ids], gradients=active)


def compare(a, b, cross_engine=False):
    keys = ("rgb",) if cross_engine else a["images"].keys()
    assert torch.equal(a["radii"], b["radii"])
    if not cross_engine:
        assert a["pairs"] == b["pairs"]
        for key in keys:
            torch.testing.assert_close(a["images"][key], b["images"][key], atol=0, rtol=0)
    def difference(x, y):
        diff = (x - y).abs()
        return dict(max_abs=diff.max().item(), relative_l1=(diff.sum() / y.abs().sum().clamp_min(1e-30)).item())
    grads = {k: difference(v, b["gradients"][k]) for k, v in a["gradients"].items()}
    if not cross_engine:
        for k, v in a["gradients"].items():
            torch.testing.assert_close(v, b["gradients"][k], rtol=2e-4, atol=5e-6)
    return dict(loss_abs=abs(a["loss"] - b["loss"]), images={k: difference(a["images"][k], b["images"][k]) for k in keys},
                active_gradients=grads)


def step(forward, leaves, target, label=None):
    def marker(phase):
        return torch.cuda.nvtx.range(label + "/" + phase) if label else nullcontext()
    with marker("forward"):
        out = forward()
    with marker("loss"):
        loss = objective(out[0], target)
    with marker("backward"):
        torch.autograd.grad(loss, tuple(leaves.values()))


@contextmanager
def stage_markers():
    from gswarp._internal.backends.warp import backward_ops, binning_ops, preprocess_ops

    def mark(fn, label):
        @wraps(fn)
        def call(*args, **kwargs):
            name = f"radix_{args[2]}" if label == "radix" else label
            with torch.cuda.nvtx.range("vstage/" + name):
                return fn(*args, **kwargs)
        return call

    plan = rasterizer._plan()
    stages = {k: mark(getattr(plan.stages, k), k) for k in ("preprocess", "binning", "render", "backward")}
    traced_plan = replace(plan, stages=replace(plan.stages, **stages))
    with ExitStack() as stack:
        stack.enter_context(patch.object(rasterizer, "_plan", lambda: traced_plan))
        for module, attr, label in (
            (preprocess_ops, "_compute_rgb_from_sh_warp", "sh_forward"),
            (binning_ops, "_warp_radix_sort_pairs_in_place", "radix"),
            (backward_ops, "_backward_render_tiles_warp", "pixel_backward"),
            (backward_ops, "_backward_rgb_from_sh_warp", "sh_backward"),
        ):
            stack.enter_context(patch.object(module, attr, mark(getattr(module, attr), label)))
        yield


def measure(job, target, upstream, args, clock):
    forward, leaves, _ = job
    for _ in range(args.warmups):
        step(forward, leaves, target)
    torch.cuda.synchronize()
    clocks = clock()
    start = perf_counter()
    for _ in range(args.steps):
        step(forward, leaves, target)
    torch.cuda.synchronize()
    step_ms = 1000 * (perf_counter() - start) / args.steps
    samples = []
    for _ in range(args.stages):
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out, (fh, fe) = timed_stage(forward)
        fpeak = torch.cuda.max_memory_allocated() - initial
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        gradients, (bh, be) = timed_stage(lambda: torch.autograd.grad(out[0], tuple(leaves.values()), upstream))
        samples.append((fh, fe, bh, be, fpeak, torch.cuda.max_memory_allocated() - initial))
        del out, gradients
    fields = ("fwd_host_ms", "fwd_event_ms", "bwd_host_ms", "bwd_event_ms", "fwd_extra_bytes", "bwd_extra_bytes")
    return dict(step_ms=step_ms, clocks_mhz=[clocks, clock()],
                **dict(zip(fields, map(median, zip(*samples)))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda-package", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--warmups", type=int, default=4)
    p.add_argument("--stages", type=int, default=5)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    torch.set_num_threads(4)
    settings, cases = fixtures()
    target = torch.rand((1, 3, 800, 800), device="cuda", generator=torch.Generator(device="cuda").manual_seed(41))
    upstream = (target[0] - 0.5) / 640000
    jobs = {}
    report = dict(warp=wp.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  backend=rasterizer._plan().backend.__name__, depth=rasterizer.get_compute_depth(),
                  sort=rasterizer.get_binning_sort_mode(), tuning=settings.auto_tune,
                  blocks=args.blocks, steps=args.steps, stages=args.stages, warmups=args.warmups,
                  reference={}, counts={}, comparisons={}, rows=[])
    refs = {}
    for case in cases:
        engines = ("gs", "cuda", "gather", "prefilter") if case.name == "mixed" else ("gs", "cuda")
        for engine in engines:
            key = case.name + "/" + engine
            job = task(case, engine, settings, args.cuda_package)
            jobs[key] = job
            if args.trace:
                continue
            record = assess(case, engine, *job[:2], target)
            report["counts"][key] = dict(particles=len(case.inputs["means3D"]), visible=len(case.active), pairs=record["pairs"])
            family = "cuda" if engine == "cuda" else "gs"
            if case.name == "compact":
                refs[family] = record
                report["reference"][family] = {"loss": record["loss"], "sha256": job[2]}
            elif case.scale == 5:
                report["comparisons"][key] = compare(record, refs[family])
            if engine == "gs":
                same_case = record
            if engine == "cuda":
                report["comparisons"][case.name + "/cross"] = compare(same_case, record, cross_engine=True)
    if args.trace:
        for job in jobs.values():
            for _ in range(args.warmups):
                step(*job[:2], target)
        torch.cuda.synchronize()
        clock = clock_reader()
        clocks = clock()
        torch.cuda.cudart().cudaProfilerStart()
        with stage_markers(), intervention("stable", 0, 0, True, None, None):
            for key, job in jobs.items():
                # Drain between workloads, queue consecutive steps within one workload.
                for i in range(args.steps):
                    step(*job[:2], target, f"visibility/{key}/{i}")
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        args.output.write_text(json.dumps(dict(warp=wp.__version__, torch=torch.__version__, gpu=report["gpu"],
                                   jobs=list(jobs), steps=args.steps, warmups=args.warmups,
                                   clocks_mhz=[clocks, clock()]), indent=2) + "\n")
        return
    refs.clear()
    del same_case, record
    clock = clock_reader()
    for block in range(args.blocks):
        names = [c.name for c in cases]
        random.Random(717 + block // 2).shuffle(names)
        if block % 2:
            names.reverse()
        for name in names:
            keys = [key for key in jobs if key.split("/")[0] == name]
            if block % 2:
                keys.reverse()
            for key in keys:
                row = measure(jobs[key], target, upstream, args, clock)
                report["rows"].append(dict(key=key, block=block, **row))
        print("block", block, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
