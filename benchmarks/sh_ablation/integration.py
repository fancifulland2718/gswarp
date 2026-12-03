"""Compare the integrated SH backward, its predecessor, and Graphdeco on one GPU.

Run from the integrated checkout. --baseline is a checkout of 4168fa7 and
--cuda-package points at an installed native diff_gaussian_rasterization.
"""

import argparse
import ctypes
import importlib.util
import itertools
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCHMARKS.parent), str(BENCHMARKS)]

from binning_readback import native_forward
from gswarp._internal.backends.warp import backward_ops
from rasterizer_microbench import _make_inputs
from warp_versions import raster_inputs, rasterizer, torch, wp


def archived_module(baseline, name):
    path = baseline / "gswarp/_internal/backends/warp" / (name + ".py")
    key = backward_ops.__package__ + ".archived_" + name
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


def archived_backward(baseline):
    kernels = archived_module(baseline, "backward_kernels")
    ops = archived_module(baseline, "backward_ops")
    ops._backward_rgb_from_sh_v3_warp_kernel = kernels._backward_rgb_from_sh_v3_warp_kernel

    def backward(means, camera, sh, degree, clamp, upstream, radii, interop=None, *, need_coefficients=True, need_position=True):
        assert need_coefficients and need_position, "the archived SH ablation measures both derivatives"
        return ops._backward_rgb_from_sh_warp(means, camera, sh, degree, clamp, upstream, interop)

    return backward


def clock_reader():
    try:
        lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        device = ctypes.c_void_p()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)):
            return lambda: None
    except (OSError, AttributeError):
        return lambda: None

    def read():
        clocks = []
        for kind in (1, 2):
            value = ctypes.c_uint()
            status = lib.nvmlDeviceGetClockInfo(device, kind, ctypes.byref(value))
            clocks.append(None if status else value.value)
        return clocks

    return read


def timed_stage(fn):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    t = perf_counter()
    result = fn()
    host = (perf_counter() - t) * 1000
    end.record()
    end.synchronize()
    return result, (host, start.elapsed_time(end))


def run_case(case, args, old_backward, clock):
    size, view = case.split("-")
    inputs, settings = raster_inputs()
    with torch.no_grad():
        if view == "high":
            inputs["means3D"][:, 2].copy_(_make_inputs(300_000, 404)["means3D"][:, 2])
        inputs["scales"].mul_(5)
    inputs = {
        k: v[:int(size)].detach().requires_grad_(v.requires_grad) if v.numel() else v
        for k, v in inputs.items()
    }
    leaves = tuple(v for v in inputs.values() if v.requires_grad)
    grad = torch.randn(
        (3, 800, 800), device="cuda", generator=torch.Generator(device="cuda").manual_seed(908)
    ) / 640000
    native, digest = native_forward(args.cuda_package, inputs, settings)
    current = backward_ops._backward_rgb_from_sh_warp

    def gs_forward():
        return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)

    def backward(out):
        return torch.autograd.grad(out[0], leaves, grad)

    rows = []
    for i, order in enumerate(itertools.permutations(("old", "new", "cuda"))):
        for mode in order:
            forward = native if mode == "cuda" else gs_forward
            backward_ops._C4_LAUNCH_CACHE_SH_V3.clear()
            with patch.object(backward_ops, "_backward_rgb_from_sh_warp", old_backward if mode == "old" else current):
                for _ in range(6):
                    backward(forward())
                torch.cuda.synchronize()
                before = clock()
                start = perf_counter()
                for _ in range(args.repeats):
                    backward(forward())
                torch.cuda.synchronize()
                step = (perf_counter() - start) * 1000 / args.repeats
                after = clock()
                fwd, bwd = [], []
                for _ in range(7):
                    out, f = timed_stage(forward)
                    _, b = timed_stage(lambda: backward(out))
                    fwd.append(f)
                    bwd.append(b)
                rows.append(dict(
                    round=i, mode=mode, step_ms=step, clocks_sm_mem_mhz=[before, after],
                    fwd_host=median(x[0] for x in fwd), fwd_event=median(x[1] for x in fwd),
                    bwd_host=median(x[0] for x in bwd), bwd_event=median(x[1] for x in bwd),
                    visible=int((out[1] > 0).sum()), pairs=out[0].grad_fn.num_rendered,
                ))
    return rows, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cuda-package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(4)
    old_backward = archived_backward(args.baseline.resolve())
    clock = clock_reader()
    result = dict(warp=wp.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  repeats=args.repeats, cases={})
    for case in ("65536-low", "300000-low", "300000-high"):
        rows, digest = run_case(case, args, old_backward, clock)
        result["cases"][case] = rows
        result["cuda_sha256"] = digest
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(case, flush=True)


if __name__ == "__main__":
    main()
