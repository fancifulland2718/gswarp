"""Sample the Python cost of binning inside an otherwise normal warmed public forward."""

import argparse
import cProfile
from dataclasses import replace
import json
import os
from pathlib import Path
import pstats
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from raster_visibility_cost import fixtures
from warp_versions import rasterizer, torch


def profile_binning(steps, blocks):
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    settings, cases = fixtures()
    data = next(case.inputs for case in cases if case.name == "small")
    plan = rasterizer._plan()
    profile = cProfile.Profile()
    rows = []

    def binning(*args, **kwargs):
        start = perf_counter_ns()
        if instrument:
            profile.enable()
        try:
            return plan.stages.binning(*args, **kwargs)
        finally:
            if instrument:
                profile.disable()
            times.append((perf_counter_ns() - start) / 1e6)

    replaced = replace(plan, stages=replace(plan.stages, binning=binning))
    def forward():
        return rasterizer.rasterize_gaussians(**data, raster_settings=settings)

    for _ in range(6):
        forward()
    torch.cuda.synchronize()
    with patch.object(rasterizer, "_plan", lambda: replaced):
        for block in range(blocks):
            for instrument in ((False, True) if block % 2 == 0 else (True, False)):
                times = []
                for _ in range(steps):
                    out = forward()
                    torch.cuda.synchronize()
                    del out
                rows.append(dict(block=block, profiled=instrument, stage_ms=median(times)))
    stats = pstats.Stats(profile).strip_dirs().stats
    calls = steps * blocks
    details = [dict(function=f"{file}:{line} {name}", calls_per_forward=nc/calls,
                    self_us=self_s*1e6/calls, cumulative_us=total_s*1e6/calls)
               for (file, line, name), (_, nc, self_s, total_s, _) in stats.items()]
    return dict(steps=steps, blocks=blocks, rows=rows,
                functions=sorted(details, key=lambda x: -x["cumulative_us"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--blocks", type=int, default=6)
    args = p.parse_args()
    args.output.write_text(json.dumps(profile_binning(args.steps, args.blocks), indent=2) + "\n")
