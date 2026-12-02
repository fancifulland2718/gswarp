"""Compare installed Warp releases on fixed raster and loss workloads.

Run once per release in a fresh process. Use separate WARP_CACHE_PATH values
for cold JIT runs. The optional reference stores full CPU tensors.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import platform
import sys
from statistics import median
from time import perf_counter
from unittest.mock import patch

from rasterizer_microbench import DEVICE, _make_inputs, _settings
import torch
import warp as wp

from gswarp import rasterizer
from gswarp.fused_ssim import fused_ssim


class Timings:
    def __init__(self):
        self.pending = []
        self.samples = defaultdict(list)

    def call(self, name, fn, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        before = perf_counter()
        result = fn(*args, **kwargs)
        host = (perf_counter() - before) * 1000
        end.record()
        self.pending.append((name, start, end, host))
        return result

    def collect(self):
        torch.cuda.synchronize(DEVICE)
        for name, start, end, host in self.pending:
            self.samples[name].append([host, start.elapsed_time(end)])
        self.pending.clear()

    def summary(self):
        return {
            name: {
                "host_ms": median(host for host, _ in rows),
                "event_ms": median(event for _, event in rows),
                "n": len(rows),
            }
            for name, rows in self.samples.items()
        }


def raster_inputs():
    n = 300_000
    inputs = _make_inputs(n, 404)
    gen = torch.Generator(device=DEVICE).manual_seed(119)
    # Match the documented visible count and resolution. A new synthetic view
    # fixes the live fraction without requiring historical scene assets.
    with torch.no_grad():
        ids = torch.randperm(n, generator=gen, device=DEVICE)[36_842:]
        inputs["means3D"][ids, 2] = -1
        inputs["scales"].mul_(0.25)
    inputs["sh"] = (
        0.1 * torch.randn(n, 16, 3, generator=gen, device=DEVICE)
    ).requires_grad_()
    inputs["colors_precomp"] = inputs["sh"].new_empty(0)
    return inputs, _settings(800, 800)._replace(sh_degree=3)


def raster_case(args, timing, tensors):
    inputs, settings = raster_inputs()
    leaves = {k: v for k, v in inputs.items() if v.requires_grad}

    def forward():
        return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)

    grad = torch.full((3, 800, 800), 1 / (800 * 800), device=DEVICE)
    torch.cuda.synchronize()
    before = perf_counter()
    output = forward()
    grads = torch.autograd.grad(output[0], tuple(leaves.values()), grad)
    torch.cuda.synchronize()
    first = (perf_counter() - before) * 1000
    for k, value in zip(
        ["color", "radii", *output[2]._fields], [*output[:2], *output[2]]
    ):
        tensors[k] = value.detach().cpu()
    for k, value in zip(leaves, grads):
        tensors["grad_" + k] = value.cpu()
    del output, grads

    for i in range(args.warmups + args.repeats):
        t = timing if i >= args.warmups else Timings()
        out = t.call("raster_fwd", forward)
        t.collect()
        t.call("raster_bwd", torch.autograd.grad, out[0], tuple(leaves.values()), grad)
        t.collect()
    # A separate instrumented pass keeps nested events out of the public times.
    plan = rasterizer._plan()
    pairs = []

    def binning(*a):
        state = timing.call("binning", plan.stages.binning, *a)
        pairs.append(state.num_rendered)
        return state

    instrumented = replace(plan, stages=replace(plan.stages, binning=binning))
    with ExitStack() as patches:
        patches.enter_context(
            patch.object(rasterizer, "_plan", return_value=instrumented)
        )
        for obj, attr, label in [
            (wp.utils, "radix_sort_pairs", "radix"),
            (wp.utils, "array_scan", "scan"),
            (torch.Tensor, "item", "pair_count_item"),
        ]:
            original = getattr(obj, attr)

            def wrapped(*a, _fn=original, _label=label, **kw):
                if _label == "radix":
                    _label = (
                        "depth_radix"
                        if a[2] == len(inputs["means3D"])
                        else "tile_radix"
                    )
                return timing.call(_label, _fn, *a, **kw)

            patches.enter_context(patch.object(obj, attr, wrapped))
        for _ in range(args.repeats):
            forward()
            timing.collect()
    assert len(set(pairs)) == 1
    assert len(timing.samples["pair_count_item"]) == args.repeats
    return dict(
        first_fwd_bwd_ms=first,
        visible=int((tensors["radii"] > 0).sum()),
        pairs=pairs[0],
    )


def ssim_case(h, w, args, timing, tensors):
    generator = torch.Generator(device=DEVICE).manual_seed(217)
    x, y = [
        torch.rand(1, 3, h, w, generator=generator, device=DEVICE) for _ in range(2)
    ]
    x.requires_grad_()
    key = f"ssim_{h}x{w}"

    def forward():
        return fused_ssim(x, y, train=True)

    def train_step():
        return torch.autograd.grad(1 - forward(), x)[0]

    def mixed_step():
        return torch.autograd.grad(
            0.8 * (x - y).abs().mean() + 0.2 * (1 - forward()), x
        )[0]

    torch.cuda.synchronize()
    before = perf_counter()
    score = forward()
    (gradient,) = torch.autograd.grad(score, x)
    torch.cuda.synchronize()
    first = (perf_counter() - before) * 1000
    tensors[key] = score.detach().cpu()
    tensors[key + "_grad"] = gradient.cpu()
    for i in range(args.warmups + args.repeats):
        t = timing if i >= args.warmups else Timings()
        score = t.call(key + "_fwd", forward)
        t.collect()
        t.call(key + "_bwd", torch.autograd.grad, score, x)
        t.collect()
        t.call(key + "_train", train_step)
        t.collect()
        t.call(key + "_l1_train", mixed_step)
        t.collect()
    return first


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    refs = p.add_mutually_exclusive_group()
    refs.add_argument("--save-reference", type=Path)
    refs.add_argument("--reference", type=Path)
    p.add_argument("--wide-off", action="store_true")
    p.add_argument("--side-stream", action="store_true")
    p.add_argument("--warmups", type=int, default=12)
    p.add_argument("--repeats", type=int, default=40)
    args = p.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        p.error("repeats must be positive and warmups must be non-negative")
    if args.wide_off:
        if not hasattr(wp.config, "enable_wide_array_access"):
            p.error("This Warp release has no wide-access switch")
        wp.config.enable_wide_array_access = False
    wp.init()
    stream = (
        torch.cuda.Stream(DEVICE)
        if args.side_stream
        else torch.cuda.current_stream(DEVICE)
    )
    with torch.cuda.stream(stream):
        run(args)


def run(args):
    timing = Timings()
    tensors = {}
    report = dict(
        warp=wp.__version__,
        torch=torch.__version__,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(DEVICE),
        wide_off=args.wide_off,
        side_stream=args.side_stream,
        warmups=args.warmups,
        repeats=args.repeats,
    )
    report.update(
        gswarp=str(Path(sys.modules["gswarp"].__file__).resolve()),
        torch_cuda=torch.version.cuda,
        capability=torch.cuda.get_device_capability(DEVICE),
    )
    report["raster"] = raster_case(args, timing, tensors)
    report["ssim_first_ms"] = {
        f"{h}x{w}": ssim_case(h, w, args, timing, tensors)
        for h, w in [(800, 800), (545, 980)]
    }
    report["timings"] = timing.summary()
    for name, value in tensors.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"non-finite values in {name}")
    if args.save_reference:
        torch.save(tensors, args.save_reference)
    if args.reference:
        refs = torch.load(args.reference, map_location="cpu", weights_only=True)
        if tensors.keys() != refs.keys():
            raise ValueError(
                "reference and current run contain different outputs or gradients"
            )
        errors = {}
        for name, x in tensors.items():
            y = refs[name]
            if name == "radii":
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            elif name.endswith("_grad") and name.startswith("ssim_"):
                torch.testing.assert_close(x, y, rtol=2e-4, atol=1e-10)
            else:
                torch.testing.assert_close(x, y, rtol=2e-4, atol=5e-6)
            delta = (x - y).abs()
            errors[name] = dict(
                max_abs=delta.max().item(),
                rel_l1=delta.sum(dtype=torch.float64).item()
                / max(y.abs().sum(dtype=torch.float64).item(), 1e-30),
            )
        report["errors"] = errors
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
