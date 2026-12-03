"""Compare stable global-depth traversal with tile lists on the same RTX 5090."""

import argparse
import json
import os
import platform
import statistics
from pathlib import Path
from unittest.mock import patch

import torch

from forge_dynamic_binning import fence, scene, standard, step, ti
from forge_raster_hardware import measure
from forge_rtx5090_gap import compare, cross_device_error
from gswarp._internal.backends.select import clear_method_plan_cache


CASES = [(16, 32), (64, 64), (512, 64), (512, 192), (1024, 192), (2048, 192),
         (4096, 192), (8192, 192)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--points", type=int, nargs="+", choices=sorted({n for n, _ in CASES}))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    os.environ.update(GSWARP_DSL="forge", GSWARP_FORGE_ARCH=args.arch,
                      GSWARP_FORGE_VULKAN_IO="resident", GSWARP_FORGE_VULKAN_SORT="auto")
    torch.set_num_threads(4)
    device = torch.device("cpu" if args.arch == "vulkan" else "cuda:0")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    program = ti.lang.impl.get_runtime().prog
    props = torch.cuda.get_device_properties(0)
    expected_uuid = str(props.uuid).lower().replace("gpu-", "").replace("-", "")
    uuid = (json.loads(program._vulkan_runtime_diagnostics()["device_json"])["device_uuid"]
            if args.arch == "vulkan" else ti.interop.current_cuda_device_uuid().hex())
    if "RTX 5090" not in props.name or uuid.lower() != expected_uuid:
        raise RuntimeError(f"Expected the same RTX 5090, got {props.name}, {uuid}, {expected_uuid}")
    report = {"arch": args.arch, "uuid": uuid, "python": platform.python_version(),
              "torch": str(torch.__version__), "samples": args.samples, "frames_per_sample": 4,
              "reverse": args.reverse, "cases": {}}
    reference = torch.load(args.reference, weights_only=True) if args.reference else {}
    snapshot = {}
    for n, side in CASES:
        if args.points and n not in args.points:
            continue
        label = f"{n}x{side}x{side}"
        with patch.object(scene, "DEVICE", torch.device("cpu")):
            host = scene._make_inputs(n, 64)
        with torch.no_grad():
            host["means3D"][::8, 2] = 2.25
        inputs = {k: t.detach().to(device).requires_grad_(t.requires_grad) for k, t in host.items()}
        with patch.object(scene, "DEVICE", device):
            settings = scene._settings(side, side)._replace(scale_modifier=2.0)
        modes = {"tile_pixel": ("warp_radix", "pixel"), "global_pixel": ("global_depth", "pixel")}
        if args.arch == "cuda":
            modes["tile_auto"] = ("warp_radix", "auto")
        row = {"ms": {}, "max_abs_vs_tile_pixel": {}, "candidate_entries": {}}
        report["cases"][label] = row
        build_bins = standard._build_binning_state

        def record_bins(projected, h, w):
            bins = build_bins(projected, h, w)
            assert isinstance(bins, standard.GlobalDepthOrder) == (route == "global_pixel")
            assert (projected.counts is None) == (route == "global_pixel")
            row["coverage_mode_id"] = projected.coverage_mode
            row["candidate_entries"][route] = bins.num_rendered
            return bins

        calls = {}
        for route, (sort, raster) in modes.items():
            cfg = settings._replace(binning_sort_mode=sort)
            calls[route] = lambda cfg=cfg: step(inputs, cfg)
            os.environ["GSWARP_FORGE_RASTER"] = raster
            with patch.object(standard, "_build_binning_state", record_bins):
                clear_method_plan_cache()
                value = calls[route]()
            clear_method_plan_cache()
            if route == "tile_pixel":
                baseline = value
            row["max_abs_vs_tile_pixel"][route] = {k: compare(v, baseline[k]) for k, v in value.items()}
            if route == "global_pixel":
                if args.snapshot:
                    snapshot[label] = {k: v.detach().cpu() for k, v in value.items()}
                if reference:
                    row["cross_api_errors"] = {k: cross_device_error(v, reference[label][k]) for k, v in value.items()}
            calls[route]()
            fence(device)
            row["ms"][route] = []
        assert row["candidate_entries"].keys() == modes.keys()
        for i in range(args.samples):
            order = list(reversed(modes)) if (i + args.reverse) % 2 else list(modes)
            for route in order:
                os.environ["GSWARP_FORGE_RASTER"] = modes[route][1]
                row["ms"][route].append(measure(calls[route], device, 4))
        print(label, {k: round(statistics.median(v), 3) for k, v in row["ms"].items()}, flush=True)
    if args.snapshot:
        torch.save(snapshot, args.snapshot)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
