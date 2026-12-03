"""Separate pixel termination from loop code generation using fixed tile lists."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile

from sparse_forward import test_cases, variant
from warp_versions import rasterizer, torch, wp
from gswarp._internal.backends.warp import render_ops
from gswarp._stream import execution_context


def replay(modules, case, settings, blocks, steps):
    rgb, _, _ = rasterizer.rasterize_gaussians(**case.inputs, raster_settings=settings)
    state = rgb.grad_fn.forward_state
    pre, bins = state.preprocess, state.binning
    max_list = int((bins.ranges[:, 1] - bins.ranges[:, 0]).max())
    # Every alpha is bounded by opacity. Even max_list samples at this
    # cap leave transmittance >= 1e-3, above the 1e-4 termination threshold.
    cap = -math.expm1(math.log(1e-3) / max_list)
    low = pre.conic_opacity.clone()
    low[:, 3].clamp_(max=cap)
    results = dict(cap=cap, max_list=max_list, pairs=bins.num_rendered, rows=[])
    states = {"normal": pre, "no_stop": replace(pre, conic_opacity=low)}
    tasks = {}
    for label, inputs in states.items():
        reference = None
        for name, module in modules.items():
            # Allocate once per variant and use distinct recorded commands so
            # one subsequent parameter update cannot redirect another replay.
            cache = module._C4_LAUNCH_CACHE_FWD_RENDER_TILED256
            cache.clear()
            outputs = module._render_tiles_warp(inputs, bins, inputs.rgb, settings.bg,
                settings.image_height, settings.image_width, capture_backward_interop=True)
            cmd, = cache.values()
            tasks[label, name] = (cmd, outputs)
            if reference is None:
                reference = outputs[:4]
            else:
                assert all(torch.equal(a, b) for a, b in zip(outputs[:4], reference))
    for block in range(blocks):
        order = list(tasks)
        if block % 2:
            order.reverse()
        for label, name in order:
            cmd, _owners = tasks[label, name]
            for _ in range(3):
                cmd.launch()
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(steps):
                cmd.launch()
            b.record()
            b.synchronize()
            results["rows"].append(dict(block=block, mask=label, mode=name, ms=a.elapsed_time(b) / steps))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--register-control", action="store_true", help="Also compile the old loop with a 64-register limit (Warp 1.20).")
    args = p.parse_args()
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    settings, cases = test_cases(["small", "mixed", "wide", "high_small"])
    with tempfile.TemporaryDirectory() as folder, execution_context(torch.device("cuda:0")):
        modules = dict(base=variant(Path(folder), "base"), current=render_ops)
        if args.register_control:
            modules["reg64"] = variant(Path(folder), "reg64")
        stats = {c.name: replay(modules, c, settings, args.blocks, args.steps) for c in cases}
    args.output.write_text(json.dumps(dict(warp=wp.__version__, steps=args.steps, cases=stats), indent=2) + "\n")
