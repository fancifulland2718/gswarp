"""Measure RGB-only raster gradients and a raster + L1/SSIM training loss.

--baseline is a checkout of d9b57da. --cuda-package contains Graphdeco's
native diff_gaussian_rasterization extension. All engines share the inputs.
"""

import argparse
import itertools
import json
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from binning_readback import native_forward
from gswarp.fused_ssim import fused_ssim
from gswarp._internal.backends.warp import backward_ops
from rasterizer_microbench import _make_inputs
from sh_ablation.integration import archived_module, clock_reader, timed_stage
from warp_versions import raster_inputs, rasterizer, torch, wp


def control_blocks(forward, leaves, upstream, old, repeats):
    output = forward()
    image, _, meta = output
    weights = (upstream, *(torch.full_like(v, 1 / v.numel()) for v in meta))
    del output, image, meta
    controls = []
    for selection, ids in (("rgb", (0,)), ("metadata", (3, 4, 5)), ("all", tuple(range(6)))):
        for block, order in enumerate(itertools.permutations(("old", "new", "materialized"))):
            for mode in order:
                with ExitStack() as stack:
                    if mode != "new":
                        stack.enter_context(patch.object(backward_ops.rasterize_gaussians_backward_typed, "accepts_missing_grads", False))
                    if mode == "old":
                        stack.enter_context(patch.object(backward_ops, "_rasterize_gaussians_backward_python", old))
                    samples = []
                    for _ in range(repeats + 1):
                        rgb, _, meta = forward()
                        outputs = (rgb, *meta)
                        selected = tuple(outputs[i] for i in ids)
                        grads = tuple(weights[i] for i in ids)
                        torch.cuda.synchronize()
                        _, times = timed_stage(lambda: torch.autograd.grad(selected, leaves, grads))
                        samples.append(times)
                    controls.append(dict(loss=selection, engine=mode, block=block,
                                         host_ms=median(h for h, _ in samples[1:]),
                                         event_ms=median(e for _, e in samples[1:])))
    return controls


def measure(args, old, points, read_clock):
    data, settings = raster_inputs()
    with torch.no_grad():
        if args.all_visible:
            data["means3D"][:, 2].copy_(_make_inputs(300_000, 404)["means3D"][:, 2])
        data["scales"].mul_(5)
    data = {k: v[:points].detach().requires_grad_(v.requires_grad) if v.numel() else v for k, v in data.items()}
    leaves = tuple(v for v in data.values() if v.requires_grad)
    native, digest = native_forward(args.cuda_package, data, settings)
    target = torch.rand((1, 3, 800, 800), device="cuda", generator=torch.Generator(device="cuda").manual_seed(41))
    upstream = (target[0] - 0.5) / (800 * 800)

    def gs():
        return rasterizer.rasterize_gaussians(**data, raster_settings=settings)

    def photometric_loss(forward):
        image = forward()[0].unsqueeze(0)
        return 0.8 * (image - target).abs().mean() + 0.2 * (1 - fused_ssim(image, target))

    def training_step(forward):
        torch.autograd.grad(photometric_loss(forward), leaves)

    def backward(output):
        return torch.autograd.grad(output[0], leaves, upstream)

    rows = []
    with patch.object(backward_ops.rasterize_gaussians_backward_typed, "accepts_missing_grads", False), \
            patch.object(backward_ops, "_rasterize_gaussians_backward_python", old):
        reference = backward(gs())
        if args.check_only:
            old_loss = photometric_loss(gs)
            old_gradients = torch.autograd.grad(old_loss, leaves)
    result = gs()
    visible = (result[1] > 0).sum().item()
    actual = backward(result)
    del result
    errors = {}
    for name, gradient, expected in zip((k for k, v in data.items() if v.requires_grad), actual, reference):
        errors[name] = (gradient - expected).abs().max().item()
        torch.testing.assert_close(gradient, expected, rtol=2e-4, atol=5e-6)
    del actual, reference
    if args.check_only:
        loss = photometric_loss(gs)
        torch.testing.assert_close(loss, old_loss, rtol=0, atol=0)
        gradients = torch.autograd.grad(loss, leaves)
        photometric = {}
        for name, gradient, expected in zip((k for k, v in data.items() if v.requires_grad), gradients, old_gradients):
            torch.testing.assert_close(gradient, expected, rtol=2e-4, atol=5e-6)
            diff = (gradient - expected).abs()
            photometric[name] = dict(max_abs=diff.max().item(), relative_l1=(diff.sum() / expected.abs().sum()).item())
        return dict(points=points, visible=visible, loss=loss.item(), max_abs_grad_diff=errors, photometric=photometric)
    for index, order in enumerate(itertools.permutations(("old", "new", "cuda"))):
        for engine in order:
            forward = native if engine == "cuda" else gs
            with ExitStack() as stack:
                if engine == "old":
                    stack.enter_context(patch.object(backward_ops.rasterize_gaussians_backward_typed, "accepts_missing_grads", False))
                    stack.enter_context(patch.object(backward_ops, "_rasterize_gaussians_backward_python", old))
                for _ in range(args.warmups):
                    training_step(forward)
                torch.cuda.synchronize()
                start_clock = read_clock()
                start = perf_counter()
                for _ in range(args.steps):
                    training_step(forward)
                torch.cuda.synchronize()
                elapsed = 1000 * (perf_counter() - start) / args.steps
                host, events, peaks = [], [], []
                for _ in range(args.stages):
                    out = forward()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    initial = torch.cuda.memory_allocated()
                    gradients, (h, e) = timed_stage(lambda: backward(out))
                    peaks.append(torch.cuda.max_memory_allocated() - initial)
                    host.append(h)
                    events.append(e)
                    pairs = out[0].grad_fn.num_rendered
                    del out, gradients
                rows.append(dict(n=points, pairs=pairs, block=index, engine=engine, photometric_ms=elapsed,
                                 raster_bwd_host_ms=median(host), raster_bwd_event_ms=median(events),
                                 extra_torch_peak_bytes=median(peaks), clocks_mhz=[start_clock, read_clock()]))
        print(points, index, flush=True)
    controls = control_blocks(gs, leaves, upstream, old, args.stages) if args.controls and points == 300_000 else []
    return dict(points=points, visible=visible, max_abs_grad_diff=errors, native_sha256=digest, rows=rows, controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cuda-package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--controls", action="store_true", help="measure explicit and absent gradients at 300K")
    parser.add_argument("--check-only", action="store_true", help="compare losses and gradients without timing")
    parser.add_argument("--all-visible", action="store_true", help="restore the positive depths of the original fixture")
    parser.add_argument("--points", type=int, nargs="+", choices=(65_536, 300_000), default=(65_536, 300_000))
    args = parser.parse_args()
    os.environ["GSWARP_WARP_BACKEND"] = "stable"
    rasterizer.set_compute_depth(True)
    old = archived_module(args.baseline, "backward_ops")
    old._backward_render_tiles_warp32_kernel = archived_module(args.baseline, "backward_kernels")._backward_render_tiles_warp32_kernel
    old._C4_LAUNCH_CACHE_RENDER_BWD = {}
    def prior_backward(*args, forward_state=None, input_grads=None):
        return old._rasterize_gaussians_backward_python(*args, forward_state=forward_state)

    torch.set_num_threads(4)
    results = dict(torch=torch.__version__, warp=wp.__version__, device=torch.cuda.get_device_name(),
                   steps=args.steps, stages=args.stages, warmups=args.warmups, all_visible=args.all_visible, cases=[])
    for points in args.points:
        results["cases"].append(measure(args, prior_backward, points, clock_reader()))
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
