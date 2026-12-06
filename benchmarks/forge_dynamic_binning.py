"""Replay four changing Gaussian footprints through one bounded sort workspace."""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rasterizer_microbench as scene

from gswarp import rasterize_gaussians
from gswarp._internal.api.runtime_context import bind_execution_options, resolve_execution_options
from gswarp._internal.backends.forge import standard
from gswarp._internal.backends.forge.runtime import ti
from gswarp._internal.backends.forge.tile_workspace import current_tile_sort_workspace
from gswarp._internal.backends.select import clear_method_plan_cache
from gswarp._internal.coverage import BASELINE_3DGS_COVERAGE
from gswarp.forge import tile_sort_workspace


def step(data, settings):
    color, radii, aux = rasterize_gaussians(**data, raster_settings=settings)
    params = {name: t for name, t in data.items() if t.requires_grad}
    grads = torch.autograd.grad(color.mean() + 0.1 * aux.depth.mean(), tuple(params.values()))
    return {
        "color": color.detach(),
        "radii": radii,
        **aux._asdict(),
        **dict(zip(("grad_" + k for k in params), grads, strict=True)),
    }


def fence(device):
    ti.sync()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, frames, repeats, device):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for frame in frames:
            fn(frame)
        fence(device)
        samples.append((time.perf_counter_ns() - start) / (1e6 * len(frames)))
    return {"median_ms": statistics.median(samples), "ms_per_frame": samples}


def memory(program):
    stats = program._runtime_statistics_snapshot()["memory"]
    fields = ("live_resources", "retiring_resources", "device_requested_live_bytes", "device_raw_bytes")
    return {k: stats[k] for k in fields if k in stats}


def compare_snapshot(outputs, reference):
    errors = {}
    for name, actual in outputs.items():
        expected = reference[name]
        if actual.shape != expected.shape:
            errors[name] = {"shape": list(actual.shape), "reference_shape": list(expected.shape)}
        elif actual.is_floating_point():
            delta = actual.double() - expected.double()
            errors[name] = {"max_abs": float(delta.abs().max()),
                            "relative_l2": float(delta.norm() / expected.double().norm().clamp_min(1e-15))}
        else:
            errors[name] = {"mismatches": int((actual != expected).sum())}
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), required=True)
    parser.add_argument("--sort", choices=("warp_depth_stable_tile", "warp_radix"),
                        default="warp_depth_stable_tile")
    parser.add_argument("--providers", nargs="+", default=["ordinary", "native", "prefix"],
                        choices=("ordinary", "native", "prefix", "device_prefix", "fidelityfx"))
    parser.add_argument("--compiler", type=Path)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--side", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Save this provider's four correctness views")
    parser.add_argument("--reference", type=Path, help="Compare against a saved provider's views")
    args = parser.parse_args()
    if (args.snapshot or args.reference) and len(args.providers) != 1:
        parser.error("specify one provider for a cross-device snapshot")
    snapshots = []
    reference = torch.load(args.reference, map_location="cpu", weights_only=True) if args.reference else None
    if min(args.points, args.side, args.repeats) <= 0:
        parser.error("points, side and repeats must be positive")
    if "fidelityfx" in args.providers and (
        args.arch != "vulkan" or args.compiler is None or args.sort != "warp_depth_stable_tile"
    ):
        parser.error("fidelityfx needs Vulkan, an ordered tile sort and --compiler")
    os.environ.update(GSWARP_DSL="forge", GSWARP_ARCH=args.arch)
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if args.arch == "cuda" else "cpu")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    with patch.object(scene, "DEVICE", torch.device("cpu")):
        host = scene._make_inputs(args.points, 64)
    with torch.no_grad():
        host["means3D"][::8, 2] = 2.25
    data = {k: t.detach().to(device).requires_grad_(t.requires_grad) for k, t in host.items()}
    with patch.object(scene, "DEVICE", device):
        settings = scene._settings(args.side, args.side)._replace(binning_sort_mode=args.sort)
    frames = [settings._replace(scale_modifier=scale) for scale in (0.5, 2.0, 1.0, 4.0)]
    projected, expected = [], []
    original = standard._build_binning_state

    def capture(p, height, width):
        bins = original(p, height, width)
        projected.append(p)
        expected.append({"ids": bins.point_list, "ranges": bins.ranges})
        return bins

    with patch.object(standard, "_build_binning_state", capture):
        clear_method_plan_cache()
        for frame in frames:
            outputs = step(data, frame)
            expected[-1].update({k: v.detach() for k, v in outputs.items()})
    # The method plan retains its bound stage. Drop the capture before timing.
    clear_method_plan_cache()
    counts = [len(x["ids"]) for x in expected]
    capacity = max(counts)
    program = ti.lang.impl.get_runtime().prog
    result = {
        "arch": args.arch, "sort": args.sort, "points": args.points, "side": args.side,
        "counts": counts, "capacity": capacity, "torch": str(torch.__version__),
        "python": platform.python_version(), "torch_threads": torch.get_num_threads(),
        "forge": ".".join(map(str, ti.__version__)), "providers": {},
    }
    if args.arch == "vulkan":
        result["device"] = json.loads(program._vulkan_runtime_diagnostics()["device_json"])
        result["passive_fidelityfx_status"] = ti.hardware.status("sort.radix.fidelityfx").to_dict()
    elif device.type == "cuda":
        result["device"] = torch.cuda.get_device_name(device)

    options = resolve_execution_options(standard, settings, coverage_contract=BASELINE_3DGS_COVERAGE)

    def bin_frame(index):
        with bind_execution_options(standard, options):
            return original(projected[index], args.side, args.side)

    for provider in args.providers:
        errors = {}
        scope = nullcontext()
        if provider != "ordinary":
            compiler = args.compiler if provider == "fidelityfx" else None
            scope = tile_sort_workspace(capacity, provider=provider, compiler_path=compiler)
        with scope:
            start = time.perf_counter_ns()
            bin_frame(0)
            fence(device)
            first_bin_ms = (time.perf_counter_ns() - start) / 1e6
            for i, frame in enumerate(frames):
                bins = bin_frame(i)
                actual = {"ids": bins.point_list, "ranges": bins.ranges, **step(data, frame)}
                if args.snapshot or args.reference:
                    snapshots.append({k: v.detach().cpu().clone() for k, v in actual.items()})
                for key, target in expected[i].items():
                    value = actual[key].detach()
                    if value.is_floating_point():
                        torch.testing.assert_close(value, target, atol=2e-6, rtol=2e-5)
                        err = float((value - target).abs().max()) if target.numel() else 0
                        errors[key] = max(errors.get(key, 0), err)
                    else:
                        torch.testing.assert_close(value, target, atol=0, rtol=0)
            fence(device)
            before = memory(program)
            profile = (torch.cuda.nvtx.range(f"gswarp.binning.{provider}")
                       if device.type == "cuda" else nullcontext())
            with profile:
                bin_times = measure(bin_frame, range(len(frames)), args.repeats, device)
            step_times = measure(lambda f: step(data, f), frames, args.repeats, device)
            report = {
                "first_bin_ms": first_bin_ms,
                "binning": bin_times,
                "step": step_times,
                "max_abs": errors,
                "integer_fields_exact": True,
                "warm_forge_memory": before,
                "final_forge_memory": memory(program),
            }
            workspace = current_tile_sort_workspace()
            if workspace:
                (entry,) = workspace.plans.values()
                plan = entry[-1]
                facts = plan.statistics() if provider == "fidelityfx" else plan.report()
                report["plan"] = {k: facts[k] for k in (
                    "kind", "count", "capacity", "workspace_bytes", "workspace_bytes_last_observed",
                    "scratch_bytes", "prefix_strategy", "physical_plan_id", "target"
                ) if k in facts}
            result["providers"][provider] = report
        print(provider, "bin", round(bin_times["median_ms"], 3),
              "step", round(step_times["median_ms"], 3), flush=True)
    if args.snapshot:
        torch.save(snapshots, args.snapshot)
    if reference is not None:
        result["reference_errors"] = [compare_snapshot(a, b) for a, b in zip(snapshots, reference, strict=True)]
    assert len(projected) == len(frames), "a cached correctness stage ran in the measured path"
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
