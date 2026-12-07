"""Compare public wall time, fenced launch time, and device-resident raster time."""
import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge_dynamic_binning import fence, scene, standard, step, ti
from gswarp._internal.backends.forge import runtime, tiles, vulkan_buffers
from gswarp._internal.backends.forge.runtime import launch
from gswarp._internal.backends.select import clear_method_plan_cache


def measure(fn, device, count):
    start = time.perf_counter_ns()
    for _ in range(count):
        fn()
    fence(device)
    return (time.perf_counter_ns() - start) / (1e6 * count)


def resident_args(kernel, args):
    result = []
    for param, arg in zip(kernel._primal.arguments, args, strict=True):
        if not isinstance(arg, torch.Tensor):
            result.append(arg)
            continue
        host = arg.detach().contiguous().cpu().numpy()
        rank = param.annotation.ndim
        native = ti.ndarray(param.annotation.dtype, tuple(host.shape[:rank]))
        native.from_numpy(host)
        result.append(native)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", required=True, choices=("cuda", "vulkan", "cpu"))
    ap.add_argument("--mode", choices=("auto", "pixel", "warp32", "subgroup", "subgroup_vote"), default="auto")
    ap.add_argument("--io", choices=("external", "device"), default="device")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--points", type=int, default=8192)
    ap.add_argument("--side", type=int, default=192)
    ap.add_argument("--scale", type=float, default=2)
    ap.add_argument("--samples", type=int, default=9)
    ap.add_argument("--nvtx", action="store_true", help="Mark the warm public steps for Nsight Systems")
    args = ap.parse_args()
    if min(args.points, args.side, args.samples) < 1 or args.scale <= 0:
        ap.error("points, side, samples and scale must be positive")
    os.environ.update(GSWARP_DSL="forge", GSWARP_ARCH=args.arch, GSWARP_FORGE_RASTER=args.mode,
                      GSWARP_FORGE_VULKAN_IO=args.io)
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if args.arch == "cuda" else "cpu")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    with patch.object(scene, "DEVICE", torch.device("cpu")):
        host = scene._make_inputs(args.points, 64)
    with torch.no_grad():
        host["means3D"][::8, 2] = 2.25
    data = {k: t.detach().to(device).requires_grad_(t.requires_grad) for k, t in host.items()}
    with patch.object(scene, "DEVICE", device):
        config = scene._settings(args.side, args.side)._replace(binning_sort_mode="warp_radix", scale_modifier=args.scale)

    def call():
        return step(data, config)

    with patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="external", GSWARP_FORGE_RASTER="pixel"):
        reference = call()
    errors = {}
    for name, value in call().items():
        if value.is_floating_point():
            torch.testing.assert_close(value, reference[name], rtol=3e-5, atol=2e-6)
            errors[name] = float((value.detach() - reference[name].detach()).abs().max())
        else:
            torch.testing.assert_close(value, reference[name], rtol=0, atol=0)
            errors[name] = 0
    for _ in range(4):
        call()
    fence(device)
    with torch.cuda.nvtx.range("gswarp.public_steps") if args.nvtx else nullcontext():
        wall = [measure(call, device, 4) for _ in range(args.samples)]
    render, adjoint = tiles.raster_kernels(last_workload=True)
    saved = {}
    spans = defaultdict(list)
    original = runtime._submit_borrowed

    def capture(kernel, argv, *rest):
        if kernel in (render, adjoint):
            saved[kernel] = argv
        return original(kernel, argv, *rest)

    def timed(fn):
        def wrapper(*argv, **kwargs):
            fence(device)
            start = time.perf_counter_ns()
            result = fn(*argv, **kwargs)
            fence(device)
            spans[fn.__name__].append((time.perf_counter_ns() - start) / 1e6)
            return result
        return wrapper

    with ExitStack() as stack:
        for module in (runtime, vulkan_buffers):
            stack.enter_context(patch.object(module, "_submit_borrowed", capture))
        for name in ("preprocess_stage", "_build_binning_state", "render_stage", "rasterize_gaussians_backward_typed"):
            stack.enter_context(patch.object(standard, name, timed(getattr(standard, name))))
        clear_method_plan_cache()
        for _ in range(args.samples):
            call()
    clear_method_plan_cache()
    assert set(saved) == {render, adjoint} and len(spans) == 4
    resident = {}
    for kernel, argv in saved.items():
        bound = resident_args(kernel, argv)
        launch(kernel, *bound)
        fence(device)
        samples = []
        for _ in range(args.samples):
            if kernel is adjoint:
                for index in vulkan_buffers.output_indices(kernel, ("g_xy", "g_conic", "g_opacity", "g_rgb", "g_z")):
                    bound[index].fill(0)
                fence(device)
            samples.append(measure(lambda: launch(kernel, *bound), device, 8))
        resident[kernel.__name__] = samples
    prog = ti.lang.impl.get_runtime().prog
    report = {
        "arch": args.arch, "mode": args.mode, "io": args.io, "points": args.points,
        "side": args.side, "scale": args.scale, "case_sort": config.binning_sort_mode,
        "wall_ms": wall, "fenced_ms": dict(spans), "resident_ms": resident,
        "parity_max_abs": errors, "routing": standard.get_runtime_tuning_report(),
        "kernels": [f"{k.__module__}.{k.__name__}" for k in (render, adjoint)],
    }
    if args.arch == "vulkan":
        report["device"] = json.loads(prog._vulkan_runtime_diagnostics()["device_json"])
        caps = prog.get_device_caps()
        names = ("spirv_has_atomic_float_add", "spirv_has_subgroup_arithmetic",
                 "spirv_has_subgroup_shuffle", "spirv_has_subgroup_shuffle_relative")
        report["caps"] = {name: caps.get(name) for name in names}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.arch, args.mode, "step", statistics.median(wall),
          "stages", {k: round(statistics.median(v), 3) for k, v in spans.items()},
          "resident", {k: round(statistics.median(v), 3) for k, v in resident.items()})


if __name__ == "__main__":
    main()
