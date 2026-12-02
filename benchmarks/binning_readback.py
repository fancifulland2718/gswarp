"""Compare warm public forwards with the Graphdeco CUDA extension on identical tensors.

An Nsight Systems capture uses --trace and --capture-range=cudaProfilerApi.
The scratch and early-copy modes are benchmark interventions on one default stream.
"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
from unittest.mock import patch

import torch
import warp as wp

from warp_versions import Timings, raster_inputs, rasterizer
from gswarp._internal.backends.warp import binning_ops


@contextmanager
def intervention(mode, count, tiles, trace, wall_samples, fixed_count):
    marker = torch.cuda.nvtx.range if trace else lambda name: nullcontext()
    with ExitStack() as stack:
        scratch_bytes = 0
        if mode == "scratch":
            original = wp.utils.array_scan
            scratch_bytes = wp.utils.array_scan_temp_storage_size(count, wp.int32, "cuda:0")
            scratch = wp.from_torch(torch.empty(scratch_bytes, dtype=torch.uint8, device="cuda:0"))

            def scan(src, dst, **kwargs):
                return original(src, dst, temp_storage=scratch, **kwargs)

            stack.enter_context(patch.object(wp.utils, "array_scan", scan))
        if mode == "early":
            if count * tiles > 2**31 - 1:
                raise ValueError("early-copy probe requires the int32-safe count path")
            host = torch.empty((), dtype=torch.int32, pin_memory=True)
            ready = torch.cuda.Event()
            original_scan = binning_ops._inclusive_scan_i32
            address = None

            def enqueue(src):
                nonlocal address
                offsets = original_scan(src)
                tail = offsets[-1]
                address = tail.data_ptr()
                with marker("rb_enqueue"):
                    host.copy_(tail, non_blocking=True)
                    ready.record()
                return offsets

            stack.enter_context(patch.object(binning_ops, "_inclusive_scan_i32", enqueue))
        if mode in ("early", "fixed-count") or trace or wall_samples is not None:
            original_item = torch.Tensor.item

            def item(source):
                if source.is_cuda and source.dtype in (torch.int32, torch.int64) and source.numel() == 1:
                    with marker("rb_item"):
                        start = perf_counter_ns() if wall_samples is not None else 0
                        if mode == "early":
                            assert source.data_ptr() == address
                            ready.synchronize()
                            value = original_item(host)
                        elif mode == "fixed-count":
                            value = fixed_count
                        else:
                            value = original_item(source)
                        if wall_samples is not None:
                            wall_samples.append((perf_counter_ns() - start) / 1000)
                        return value
                return original_item(source)

            stack.enter_context(patch.object(torch.Tensor, "item", item))
        yield scratch_bytes


def native_forward(package_root, inputs, settings):
    sys.path.insert(0, str(package_root.resolve()))
    import diff_gaussian_rasterization as native

    binary = Path(native._C.__file__).resolve()
    if not binary.is_relative_to(package_root.resolve()):
        raise RuntimeError(f"CUDA extension resolved outside requested package: {binary}")
    fields = {k: getattr(settings, k) for k in native.GaussianRasterizationSettings._fields}
    fields.update(debug=False, antialiasing=False)
    options = native.GaussianRasterizationSettings(**fields)
    return lambda: native.rasterize_gaussians(**inputs, raster_settings=options), hashlib.sha256(binary.read_bytes()).hexdigest()


def run(args):
    if args.engine == "advanced":
        os.environ["GSWARP_WARP_BACKEND"] = "advanced"
    else:
        os.environ["GSWARP_WARP_BACKEND"] = "stable"
    inputs, settings = raster_inputs()
    with torch.no_grad():
        inputs["scales"].mul_(args.scale)
    if args.points != len(inputs["means3D"]):
        inputs = {k: v[:args.points].detach().requires_grad_(v.requires_grad) if v.numel() else v for k, v in inputs.items()}
    if args.sort:
        settings = settings._replace(binning_sort_mode=args.sort)
    binary = None
    if args.engine == "cuda":
        forward, binary = native_forward(args.cuda_package_root, inputs, settings)
    else:
        def forward():
            return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)
    leaves = {k: v for k, v in inputs.items() if v.requires_grad}
    grad = torch.full((3, 800, 800), 1 / 640000, device="cuda:0")
    timer = Timings()
    # Counterfactual for an immutable fixture only. Never reuse a frame's count in gswarp.
    fixed_count = forward()[0].grad_fn.num_rendered if args.engine == "fixed-count" else None
    wall = [] if args.host_probe else None
    native_clock = None
    if args.engine == "cuda" and args.host_probe:
        # Optional diagnostic build exporting the duration of the last count cudaMemcpy.
        probe = ctypes.CDLL(sys.modules["diff_gaussian_rasterization"]._C.__file__)
        native_clock = probe.gswarp_last_count_copy_us
        native_clock.restype = ctypes.c_double
    item_samples = wall if args.engine != "cuda" else None
    with intervention(args.engine, args.points, 2500, args.trace and args.engine != "cuda", item_samples, fixed_count) as scratch_bytes:
        for _ in range(args.warmups):
            out = forward()
            torch.autograd.grad(out[0], tuple(leaves.values()), grad)
            torch.cuda.synchronize()
        if args.trace:
            torch.cuda.cudart().cudaProfilerStart()
        if wall is not None:
            wall.clear()
        block_start = perf_counter_ns()
        for _ in range(args.repeats):
            marker = torch.cuda.nvtx.range("rb_forward") if args.trace else nullcontext()
            with marker:
                out = timer.call("fwd", forward)
            if native_clock is not None:
                wall.append(native_clock())
            if not args.queued:
                timer.collect()
            if not args.trace or args.queued:
                grads = timer.call("bwd", torch.autograd.grad, out[0], tuple(leaves.values()), grad)
            if not args.queued and not args.trace:
                timer.collect()
        if args.queued:
            torch.cuda.synchronize()
        block_ms = (perf_counter_ns() - block_start) / (1e6 * args.repeats)
        if args.trace:
            torch.cuda.cudart().cudaProfilerStop()
        if args.queued:
            timer.collect()
        pairs = out[0].grad_fn.num_rendered
    if fixed_count is not None:
        assert forward()[0].grad_fn.num_rendered == pairs == fixed_count
    result = dict(engine=args.engine, scale=args.scale, n=args.points, sort=settings.binning_sort_mode if args.engine != "cuda" else "Graphdeco packed",
                  pairs=pairs, visible=int((out[1] > 0).sum()), timings=timer.summary(), trace=args.trace,
                  scratch_bytes=scratch_bytes, native_sha256=binary, python=platform.python_version(), torch=torch.__version__,
                  warp=wp.__version__, device=torch.cuda.get_device_name(), warmups=args.warmups,
                  queued=args.queued, block_ms_per_iteration=block_ms)
    if wall is not None:
        assert len(wall) == args.repeats
        result["cudaMemcpy_wall_us" if native_clock else "item_wall_us"] = wall
    if args.save or args.compare:
        snapshot = dict(color=out[0].detach().cpu(), radii=out[1].cpu(),
                        **{"grad_" + k: g.cpu() for k, g in zip(leaves, grads)})
        if args.save:
            torch.save(snapshot, args.save)
        if args.compare:
            ref = torch.load(args.compare, weights_only=True)
            result["errors"] = {}
            for k, x in snapshot.items():
                y = ref[k]
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                delta = (x - y).abs()
                result["errors"][k] = dict(max_abs=delta.max().item(), mean_abs=delta.double().mean().item(),
                                            rel_l1=delta.double().sum().item() / max(y.abs().double().sum().item(), 1e-30))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=["cuda", "stable", "advanced", "scratch", "early", "fixed-count"], required=True)
    p.add_argument("--cuda-package-root", type=Path)
    p.add_argument("--points", type=int, choices=[65536, 300000], default=300000)
    p.add_argument("--scale", type=float, default=1)
    p.add_argument("--sort", choices=["warp_depth_stable_tile", "warp_radix"])
    p.add_argument("--trace", action="store_true")
    p.add_argument("--host-probe", action="store_true")
    p.add_argument("--queued", action="store_true", help="enqueue each backward and the next forward without a host barrier")
    p.add_argument("--warmups", type=int, default=10)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--output", type=Path, required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--save", type=Path)
    g.add_argument("--compare", type=Path)
    args = p.parse_args()
    if args.engine == "cuda" and not args.cuda_package_root:
        p.error("--cuda-package-root must point to the built Graphdeco package")
    if args.trace and (args.save or args.compare):
        p.error("run correctness outside tracing")
    if args.host_probe and args.trace:
        p.error("collect --host-probe outside tracing")
    if args.repeats < 1 or args.warmups < 1:
        p.error("warmups and repeats must be positive")
    torch.set_num_threads(4)
    run(args)
