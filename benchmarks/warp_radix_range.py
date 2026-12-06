"""Measure public forward and instrumented binning at fixed N and varying tile overlap."""

import argparse
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp

from warp_versions import Timings, raster_inputs, rasterizer


def measure(inputs, settings, backend, warmups, repeats):
    os.environ["GSWARP_WARP_BACKEND"] = backend
    plan = rasterizer._plan()
    assert ("bounded_radix" in plan.capabilities) == (backend == "advanced")

    def forward():
        return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)

    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(warmups):
        forward()
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    timer = Timings()
    for _ in range(repeats):
        timer.call("forward", forward)
        timer.collect()

    states = []

    def binning(*args):
        state = timer.call("binning", plan.stages.binning, *args)
        states[:] = [state]
        return state

    ranges = []
    original = wp.utils.radix_sort_pairs

    def radix(keys, values, count, **kw):
        ranges.append(kw.get("end_bit"))
        return timer.call("radix_" + str(len(ranges)), original, keys, values, count, **kw)

    wrapped = replace(plan, stages=replace(plan.stages, binning=binning))
    with patch.object(rasterizer, "_plan", return_value=wrapped), patch.object(wp.utils, "radix_sort_pairs", radix):
        for i in range(repeats):
            ranges.clear()
            output = forward()
            timer.collect()
            if i + 1 < repeats:
                del output
    state = states[0]
    expected = [None, None] if settings.binning_sort_mode == "warp_depth_stable_tile" else [None]
    if backend == "advanced":
        tile_bits = (state.grid_x * state.grid_y - 1).bit_length()
        expected[-1] = tile_bits if len(expected) == 2 else 32 + tile_bits
    assert ranges == expected, (ranges, expected)
    return {
        "backend": backend, "pairs": state.num_rendered, "end_bits": ranges, "timings": timer.summary()
    }, snapshot(output, state, inputs)


def snapshot(output, state, inputs):
    # Keep the reference on the host. A second live 300K graph changes WDDM residency.
    result = {"point_list": state.point_list.cpu(), "ranges": state.ranges.cpu()}
    for k, v in zip(("image", "radii", *output[2]._fields), (*output[:2], *output[2])):
        result[k] = v.detach().cpu()
    leaves = {k: v for k, v in inputs.items() if v.requires_grad}
    grad = torch.full_like(output[0], 1 / output[0][0].numel())
    for k, v in zip(leaves, torch.autograd.grad(output[0], tuple(leaves.values()), grad)):
        result["grad_" + k] = v.cpu()
    return result


def compare(reference, current):
    errors = {}
    for k, x in reference.items():
        y = current[k]
        if k.startswith("grad_"):
            torch.testing.assert_close(x, y, rtol=2e-4, atol=5e-6)
            errors[k] = (x - y).abs().max().item()
        else:
            torch.testing.assert_close(x, y, atol=0, rtol=0)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scales", nargs="+", type=float, default=[1, 5, 12])
    p.add_argument("--warmups", type=int, default=10)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--side-stream", action="store_true")
    args = p.parse_args()
    if args.repeats < 1 or args.warmups < 0 or any(scale <= 0 for scale in args.scales):
        p.error("scales and repeats must be positive and warmups must be non-negative")
    torch.set_num_threads(4)
    report = dict(warp=wp.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  side_stream=args.side_stream, warmups=args.warmups, repeats=args.repeats, cases=[])
    stream = torch.cuda.Stream() if args.side_stream else torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        for scale in args.scales:
            inputs, settings = raster_inputs()
            with torch.no_grad():
                inputs["scales"].mul_(scale)
            for mode in ("warp_depth_stable_tile", "warp_radix"):
                case = dict(scale=scale, mode=mode, blocks=[])
                previous = None
                for backend in ("stable", "advanced", "advanced", "stable"):
                    row, values = measure(inputs, settings._replace(binning_sort_mode=mode), backend,
                                          args.warmups, args.repeats)
                    case["blocks"].append(row)
                    if previous is not None:
                        row["max_abs_grad_delta"] = compare(previous, values)
                        previous = None
                    else:
                        previous = values
                report["cases"].append(case)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(scale, mode, row["pairs"], flush=True)


if __name__ == "__main__":
    main()
