"""Time a public raster step and its binning stage on host-visible Torch inputs."""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rasterizer_microbench as scene

from gswarp import rasterize_gaussians
from gswarp._internal.backends.forge import standard
from gswarp._internal.backends.select import clear_method_plan_cache


def measure(count, size, scale, mode, repeats, snapshots, reference):
    with patch.object(scene, "DEVICE", torch.device("cpu")):
        data = scene._make_inputs(count, 64)
        settings = scene._settings(size, size)._replace(binning_sort_mode=mode)
    with torch.no_grad():
        data["scales"].mul_(scale)
        # Repeat depths across emission chunks, with unequal colors and opacity.
        data["means3D"][::8, 2] = 2.25
    params = {k: x for k, x in data.items() if x.requires_grad}
    weights = torch.full((3, size, size), 1 / (3 * size * size))
    bin_samples, step_samples = [], []
    original = standard._build_binning_state
    bins = None

    def timed_bins(projected, height, width):
        nonlocal bins
        start = time.perf_counter_ns()
        bins = original(projected, height, width)
        bin_samples.append((time.perf_counter_ns() - start) / 1e6)
        return bins

    clear_method_plan_cache()
    with patch.object(standard, "_build_binning_state", timed_bins):
        for run in range(3 + repeats):
            start = time.perf_counter_ns()
            color, radii, aux = rasterize_gaussians(**data, raster_settings=settings)
            grads = torch.autograd.grad(color, tuple(params.values()), weights)
            if run >= 3:
                step_samples.append((time.perf_counter_ns() - start) / 1e6)
    row = {
        "points": count,
        "side": size,
        "pairs": len(bins.point_list),
        "mode": mode,
        "bin_ms": statistics.median(bin_samples[3:]),
        "step_ms": statistics.median(step_samples),
    }
    if snapshots or reference:
        outputs = {
            "color": color.detach(),
            "radii": radii,
            **{name: tensor.detach() for name, tensor in aux._asdict().items()},
            "ranges": bins.ranges,
            "point_ids": bins.point_list,
        }
        outputs.update(zip(("grad_" + k for k in params), grads, strict=True))
        filename = f"{count}-{size}-{scale}-{mode}.pt"
        if snapshots:
            snapshots.mkdir(parents=True, exist_ok=True)
            torch.save(outputs, snapshots / filename)
        if reference:
            expected = torch.load(reference / filename, weights_only=True)
            if expected.keys() != outputs.keys():
                raise AssertionError(f"Different output fields for {filename}")
            errors = {}
            for key, value in outputs.items():
                value = value.detach()
                target = expected[key].detach()
                if value.is_floating_point():
                    torch.testing.assert_close(value, target, atol=1e-6, rtol=2e-5)
                    errors[key] = {"max_abs": float((value - target).abs().max())}
                else:
                    torch.testing.assert_close(value, target, atol=0, rtol=0)
                    errors[key] = {"mismatches": 0}
            row["errors"] = errors
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--arch", choices=("cpu", "vulkan"), default="vulkan")
    parser.add_argument("--provider", choices=("auto", "host", "native"), default="auto")
    parser.add_argument(
        "--raster-case", type=int, nargs=3, action="append", metavar=("POINTS", "SIDE", "SCALE")
    )
    parser.add_argument(
        "--sort",
        choices=("torch", "warp_radix", "warp_depth_stable_tile"),
        nargs="+",
        default=("warp_depth_stable_tile", "warp_radix"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--snapshots", type=Path, help="Save public outputs, full tile lists and six gradients"
    )
    parser.add_argument("--compare", type=Path, help="Check every field against saved snapshots")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if any(min(case) <= 0 for case in args.raster_case or ()):
        parser.error("POINTS, SIDE and SCALE must be positive")
    os.environ.update(GSWARP_DSL="forge", GSWARP_FORGE_ARCH=args.arch)
    import taichi_forge as ti

    torch.set_num_threads(4)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    prog = ti.lang.impl.get_runtime().prog
    device = (
        json.loads(prog._vulkan_runtime_diagnostics()["device_json"])
        if args.arch == "vulkan"
        else {"arch": prog.config().arch.name}
    )
    report = {
        "device": device,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "repeats": args.repeats,
        "provider": args.provider,
        "cases": [],
    }
    if args.provider == "native" and (
        args.arch != "vulkan" or not prog.vulkan_radix_sort_available()
    ):
        parser.error("--provider native needs a Vulkan device with the Forge radix provider")
    os.environ["GSWARP_FORGE_VULKAN_SORT"] = args.provider
    for count, size, scale in args.raster_case or ((512, 64, 1), (4096, 128, 2), (16384, 256, 2)):
        for mode in args.sort:
            report["cases"].append(
                measure(count, size, scale, mode, args.repeats, args.snapshots, args.compare)
            )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
