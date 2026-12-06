"""Compare input gradient subsets with ccfef6c and Graphdeco CUDA."""

import argparse
from contextlib import nullcontext
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from binning_readback import native_forward
from gswarp._internal.backends.warp import backward_ops
from gswarp.fused_ssim import fused_ssim
from rasterizer_microbench import _make_inputs
from sh_ablation.integration import archived_module, clock_reader, timed_stage
from warp_versions import raster_inputs, rasterizer, torch, wp


PROFILES = {
    "all": ("means3D", "means2D", "sh", "opacities", "scales", "rotations"),
    "sh": ("sh",),
    "geometry": ("means3D", "means2D", "opacities", "scales", "rotations"),
    "opacity": ("opacities",),
    "sh_screen": ("sh", "means2D"),
}


def run_case(args, old, n, profile):
    inputs, settings = raster_inputs()
    with torch.no_grad():
        if args.all_visible:
            inputs["means3D"][:, 2].copy_(_make_inputs(300_000, 404)["means3D"][:, 2])
        inputs["scales"].mul_(5)
        if args.strided_sh:
            inputs["sh"] = inputs["sh"].repeat_interleave(2, dim=-1)[:, :, ::2]
    inputs = {k: v[:n].detach().requires_grad_(k in PROFILES[profile]) for k, v in inputs.items()}
    leaves = tuple(inputs[name] for name in PROFILES[profile])
    native, digest = native_forward(args.cuda_package, inputs, settings)
    rng = torch.Generator(device="cuda").manual_seed(41)
    target = torch.rand((1, 3, 800, 800), device="cuda", generator=rng)
    upstream = (target[0] - 0.5) / (800 * 800)
    clock = clock_reader()

    def gs():
        return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)

    def step(forward):
        img = forward()[0].unsqueeze(0)
        loss = 0.8 * (img - target).abs().mean() + 0.2 * (1 - fused_ssim(img, target))
        return loss.detach(), torch.autograd.grad(loss, leaves)

    def baseline():
        return patch.object(backward_ops, "_rasterize_gaussians_backward_python", old)

    with baseline():
        reference_loss, reference = step(gs)
    loss, actual = step(gs)
    torch.testing.assert_close(loss, reference_loss, rtol=0, atol=0)
    errors = {}
    for name, a, b in zip(PROFILES[profile], actual, reference):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=5e-6)
        delta = (a - b).abs()
        errors[name] = dict(max_abs=delta.max().item(), relative_l1=(delta.sum() / b.abs().sum()).item())
    del reference, actual
    rows = []
    for block, order in enumerate(permutations(("old", "new", "cuda"))):
        for engine in order:
            forward = native if engine == "cuda" else gs
            with baseline() if engine == "old" else nullcontext():
                for _ in range(args.warmups):
                    step(forward)
                torch.cuda.synchronize()
                clocks = clock()
                begin = perf_counter()
                for _ in range(args.steps):
                    step(forward)
                torch.cuda.synchronize()
                step_ms = 1000 * (perf_counter() - begin) / args.steps
                host, event, peak = [], [], []
                for _ in range(args.stages):
                    out = forward()
                    torch.cuda.synchronize()
                    initial = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    grads, times = timed_stage(lambda: torch.autograd.grad(out[0], leaves, upstream))
                    peak.append(torch.cuda.max_memory_allocated() - initial)
                    host.append(times[0])
                    event.append(times[1])
                    pairs = out[0].grad_fn.num_rendered
                    del out, grads
                rows.append(dict(block=block, engine=engine, pairs=pairs, step_ms=step_ms,
                                 host_ms=median(host), event_ms=median(event), extra_bytes=median(peak),
                                 clocks_mhz=[clocks, clock()]))
    return dict(n=n, visible=(gs()[1] > 0).sum().item(), profile=profile, native_sha256=digest,
                loss=loss.item(), gradient_errors=errors, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--cuda-package", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--points", nargs="+", type=int, choices=(65_536, 300_000), default=(65_536, 300_000))
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=("all", "sh", "geometry"))
    p.add_argument("--all-visible", action="store_true")
    p.add_argument("--strided-sh", action="store_true")
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--stages", type=int, default=6)
    args = p.parse_args()
    os.environ["GSWARP_WARP_BACKEND"] = "stable"
    rasterizer.set_compute_depth(True)
    torch.set_num_threads(4)
    old = archived_module(args.baseline, "backward_ops")
    kernels = archived_module(args.baseline, "backward_kernels")
    old._backward_render_tiles_warp32_kernel = kernels._backward_render_tiles_warp32_kernel
    old._backward_rgb_from_sh_v3_warp_kernel = kernels._backward_rgb_from_sh_v3_warp_kernel
    old._C4_LAUNCH_CACHE_RENDER_BWD = {}
    old._C4_LAUNCH_CACHE_SH_V3 = {}

    def prior(*args, forward_state=None, input_grads=None):
        return old._rasterize_gaussians_backward_python(*args, forward_state=forward_state)

    result = dict(warp=wp.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  all_visible=args.all_visible, strided_sh=args.strided_sh,
                  warmups=args.warmups, steps=args.steps, stages=args.stages, cases=[])
    for n in args.points:
        for name in args.profiles:
            result["cases"].append(run_case(args, prior, n, name))
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(n, name, flush=True)


if __name__ == "__main__":
    main()
