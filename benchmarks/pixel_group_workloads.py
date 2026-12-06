"""Check pixel-adjoint trials at fixed visibility and different projected footprints."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import tempfile
from time import perf_counter

from pixel_group_trials import GROUP_TRIALS, pixel_group_trial, replace_full_adjoint
from raster_visibility_cost import step
from sh_ablation.integration import clock_reader
from sparse_forward import test_cases
from warp_versions import rasterizer, torch, wp


CASES = ("mixed65", "small", "wide", "high", "high_small")


def run(args, folder):
    settings, cases = test_cases(args.cases)
    target = torch.rand((1, 3, 800, 800), generator=torch.Generator(device="cuda").manual_seed(119),
                        device="cuda")
    kernels = {name: (pixel_group_trial(folder, name)._backward_render_tiles_warp32_kernel, {})
               for name in args.modes if name in GROUP_TRIALS}
    rows = []
    rng = random.Random(args.seed)
    clock = clock_reader()
    for case in cases:
        leaves = {k: v for k, v in case.inputs.items() if v.requires_grad}
        def forward():
            return rasterizer.rasterize_gaussians(**case.inputs, raster_settings=settings)
        for block in range(args.blocks):
            if block % 2 == 0:
                order = list(args.modes)
                rng.shuffle(order)
            else:
                order.reverse()
            for position, mode in enumerate(order):
                with replace_full_adjoint(*kernels[mode]) if mode in kernels else nullcontext():
                    for _ in range(3):
                        step(forward, leaves, target)
                    torch.cuda.synchronize()
                    before = clock()
                    start = perf_counter()
                    for _ in range(args.steps):
                        step(forward, leaves, target)
                    torch.cuda.synchronize()
                    total_ms = 1000 * (perf_counter() - start)
                rows.append(dict(case=case.name, mode=mode, block=block, position=position, steps=args.steps,
                                 total_ms=total_ms, clocks=[before, clock()]))
        args.output.write_text(json.dumps(dict(warp=wp.__version__, rows=rows), indent=2) + "\n")
        print(case.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", required=True, choices=["new", "aa", *GROUP_TRIALS])
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=797)
    p.add_argument("--output", type=Path, required=True)
    with tempfile.TemporaryDirectory() as folder:
        run(p.parse_args(), Path(folder))
