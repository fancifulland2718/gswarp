"""Small CUDA DSL comparison. Run once per backend in a fresh Python process."""

import argparse
import json
import os
import platform
import statistics
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from rasterizer_microbench import _make_inputs, _settings

from gswarp import distCUDA2, fused_ssim, rasterize_gaussians, set_tile_coverage_mode
from gswarp import rasterizer_flow as flow
from gswarp._internal.backends.select import resolve_backend


def measured(operation):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    before = time.perf_counter_ns()
    result = operation()
    submitted = time.perf_counter_ns()
    end.record()
    end.synchronize()
    return result, (
        (submitted - before) / 1e6,
        start.elapsed_time(end),
        (time.perf_counter_ns() - before) / 1e6,
    )


def summary(samples):
    return dict(
        zip(("submit_ms", "stream_span_ms", "wall_ms"), map(statistics.median, zip(*samples)))
    )


def profile_stages(render, backward, plan):
    records = {}

    def occupied():
        free, total = torch.cuda.mem_get_info()
        return total - free

    memory = {"start": occupied()}

    def wrap(name):
        fn = getattr(plan.stages, name)

        def call(*args):
            result, timing = measured(lambda: fn(*args))
            records[name] = timing[2]
            memory[name] = occupied()
            if name == "binning":
                records["tile_pairs"] = result.num_rendered
            return result

        return call

    names = ("preprocess", "features", "binning", "render", "build_state")
    staged = replace(plan, stages=replace(plan.stages, **{name: wrap(name) for name in names}))
    with patch("gswarp._internal.frontend.common.plan_for", return_value=staged):
        outputs = render()
        measured(lambda: backward(outputs))
        memory["after_backward"] = occupied()
    return records, memory


def device_activity(step):
    # CUPTI kernel durations measured in a separate, instrumented iteration.
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    kernels = [e for e in events if not e.name.startswith(("Memcpy", "Memset"))]
    return {
        "kernels": len(kernels),
        "kernel_sum_ms": sum(e.time_range.elapsed_us() for e in kernels) / 1000,
        "transfers": [e.name for e in events if e.name.startswith("Memcpy")],
    }


def raster_operations(n, size, spread, sort):
    s = _settings(size, size)._replace(binning_sort_mode=sort)
    data = _make_inputs(n, 64)
    with torch.no_grad():
        data["scales"].mul_(spread)
    params = [t for t in data.values() if t.requires_grad]
    weights = torch.full((3, size, size), 1 / (3 * size**2), device="cuda")

    def forward():
        return rasterize_gaussians(**data, raster_settings=s)

    def backward(outputs):
        return torch.autograd.grad(outputs[0], params, weights)

    def step():
        return backward(forward())

    return forward, backward, step


def case(dsl, n, size, spread, repeats, profile_gpu, sort):
    forward, backward, step = raster_operations(n, size, spread, sort)
    torch.cuda.synchronize()
    initial = torch.cuda.mem_get_info()[0]
    _, first = measured(step)
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    fwd, bwd, both = [], [], []
    for _ in range(repeats):
        out, ft = measured(forward)
        _, bt = measured(lambda out=out: backward(out))
        del out
        fwd.append(ft)
        bwd.append(bt)
        _, st = measured(step)
        both.append(st)
    report = {
        "count": n,
        "size": size,
        "scale_factor": spread,
        "first_call_ms": first[2],
        "forward": summary(fwd),
        "backward": summary(bwd),
        "step": summary(both),
        "torch_peak_increment_bytes": torch.cuda.max_memory_allocated() - allocated,
        "device_free_delta_bytes": initial - torch.cuda.mem_get_info()[0],
    }
    stages, memory = profile_stages(forward, backward, resolve_backend("baseline_3dgs"))
    report["isolated_stage_wall_ms"] = stages
    report["device_occupied_bytes_at_boundaries"] = memory
    report["sampled_device_peak_bytes"] = max(memory.values())
    if dsl == "forge":
        import taichi_forge as ti

        report["runtime_memory"] = asdict(ti.runtime.stats().memory)
    else:
        from gswarp import get_warp_cache_report

        report["runtime_workspace_bytes"] = get_warp_cache_report()["workspace_tensor_bytes"]
    if profile_gpu:
        report["step_device_activity"] = device_activity(step)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsl", choices=("warp", "forge"), required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--sort",
        choices=("torch", "warp_radix", "warp_depth_stable_tile"),
        default="warp_depth_stable_tile",
    )
    parser.add_argument(
        "--coverage", choices=("snugbox", "accutile_sweep", "conic_rect"), default="accutile_sweep"
    )
    parser.add_argument("--profile-gpu", action="store_true")
    parser.add_argument(
        "--raster-case",
        type=int,
        nargs=3,
        action="append",
        metavar=("COUNT", "SIZE", "SCALE"),
        help="Raster scene for timing or Nsight capture (repeatable).",
    )
    parser.add_argument(
        "--nsight",
        action="store_true",
        help="Capture three warmed raster steps with cudaProfilerApi.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.update(GSWARP_DSL=args.dsl, GSWARP_WARP_BACKEND="stable")
    set_tile_coverage_mode(args.coverage)
    torch.manual_seed(64)
    scenes = args.raster_case or (
        [(4096, 128, 2)] if args.nsight else [(64, 64, 1), (512, 64, 1), (4096, 128, 2)]
    )
    if args.nsight:
        if len(scenes) != 1:
            parser.error("Choose one --raster-case for Nsight.")
        _, _, step = raster_operations(*scenes[0], args.sort)
        for _ in range(5):
            step()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for _ in range(3):
                step()
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        return
    if args.output is None:
        parser.error("--output is required for timing results")
    report = {
        "dsl": args.dsl,
        "coverage": args.coverage,
        "sort": args.sort,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "warp": version("warp-lang"),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "repeats": args.repeats,
    }
    if args.dsl == "forge":
        report["forge"] = version("taichi-forge")
        report["runtime"] = version("taichi-forge-runtime")
    report["raster"] = [
        case(args.dsl, n, size, f, args.repeats, args.profile_gpu, args.sort)
        for n, size, f in scenes
    ]
    x = torch.rand(1, 3, 128, 128, device="cuda", requires_grad=True)
    y = torch.rand_like(x)
    points = torch.rand(4096, 3, device="cuda")
    for name, fn in (
        ("ssim_step", lambda: torch.autograd.grad(fused_ssim(x, y), x)),
        ("knn", lambda: distCUDA2(points)),
    ):
        _, cold = measured(fn)
        samples = [measured(fn)[1] for _ in range(args.repeats)]
        report[name] = {"first_call_ms": cold[2], **summary(samples)}
    if args.dsl == "forge":
        with patch.dict(os.environ, GSWARP_FORGE_KNN="morton"):
            _, first = measured(lambda: distCUDA2(points))
            samples = [measured(lambda: distCUDA2(points))[1] for _ in range(args.repeats)]
            report["knn_morton"] = {"first_call_ms": first[2], **summary(samples)}
    config = flow.GaussianRasterizationSettings(**_settings(64, 64)._asdict())._replace(
        binning_sort_mode=args.sort, enable_flow_grad=True, compute_flow_aux=True
    )
    scene = _make_inputs(512, 64)
    params = [t for t in scene.values() if t.requires_grad]

    def flow_step():
        out = flow.rasterize_gaussians(**scene, raster_settings=config)
        return torch.autograd.grad(out[0].mean() + out[3].mean(), params)

    _, first = measured(flow_step)
    samples = [measured(flow_step)[1] for _ in range(args.repeats)]
    report["flow_512"] = {
        "first_call_ms": first[2],
        "top_k": flow.get_flow_topk(),
        **summary(samples),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
