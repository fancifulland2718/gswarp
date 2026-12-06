"""Replay sorted particle-to-tile emission on saved public forward inputs."""

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import tempfile

from sparse_forward import count_aware_binning, test_cases
from warp_versions import rasterizer, torch, wp
from gswarp._internal.backends.warp.binning_kernels import _duplicate_with_keys_from_order_warp_kernel
from gswarp._internal.backends.warp.constants import TILE_COVERAGE_ACCUTILE_SWEEP
from gswarp._internal.backends.warp.math_kernels import _compute_tile_rect_compat_snugbox_cov2d_wp


@wp.kernel(enable_backward=False)
def rect_area(xy: wp.array(dtype=wp.vec2), radius: wp.array(dtype=wp.int32),
              conic: wp.array(dtype=wp.vec4), cov: wp.array(dtype=wp.vec3),
              nx: int, ny: int, areas: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if radius[i] <= 0:
        areas[i] = 0
        return
    r = _compute_tile_rect_compat_snugbox_cov2d_wp(xy[i][0], xy[i][1], cov[i][0], cov[i][2],
                                                  conic[i][3], radius[i], nx, ny)
    areas[i] = (r[2] - r[0]) * (r[3] - r[1])


def replay(case, settings, kernels, blocks, steps):
    out = rasterizer.rasterize_gaussians(**case.inputs, raster_settings=settings)
    state = out[0].grad_fn.forward_state
    pre, bins = state.preprocess, state.binning
    count = pre.tiles_touched
    ids = torch.argsort(pre.depths.view(torch.int32), stable=True).int()
    offsets = count[ids.long()].cumsum(0, dtype=torch.int32)
    assert int(offsets[-1]) == bins.num_rendered
    data = [wp.from_torch(v, dtype=t) for v, t in ((pre.points_xy_image, wp.vec2), (pre.radii, wp.int32),
            (pre.conic_opacity, wp.vec4), (pre.conic_2d_inv, wp.vec3))]
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    areas = torch.empty_like(count)
    wp.launch(rect_area, len(ids), inputs=[*data, bins.grid_x, bins.grid_y, wp.from_torch(areas)], stream=stream)
    valid = count > 0
    assert torch.all(count <= areas)
    full = valid & (count == areas)
    info = dict(particles=len(ids), pairs=bins.num_rendered, active=int(valid.sum()), full=int(full.sum()),
                full_multi=int((full & (areas > 1)).sum()), full_pairs=int(count[full].sum()),
                one_tile=int((count == 1).sum()))
    destinations = [torch.empty_like(bins.point_list) for _ in range(2)]
    inputs = [*data, wp.from_torch(ids), wp.from_torch(offsets), bins.grid_x, bins.grid_y, TILE_COVERAGE_ACCUTILE_SWEEP,
              wp.from_torch(torch.zeros(1, dtype=torch.int64, device=count.device))]
    commands = {}
    ranges = bins.ranges[:bins.grid_x * bins.grid_y]
    expected_tiles = torch.repeat_interleave(torch.arange(len(ranges), device=count.device),
                     (ranges[:, 1] - ranges[:, 0]).long(), output_size=bins.num_rendered)
    for name, kernel in kernels.items():
        commands[name] = wp.launch(kernel, len(ids), inputs=inputs, outputs=[wp.from_torch(v) for v in destinations],
                                   stream=stream, record_cmd=True)
        commands[name].launch()
        tiles, points = destinations
        order = tiles.argsort(stable=True)
        assert torch.equal(points[order], bins.point_list), (case.name, name)
        assert torch.equal(tiles[order], expected_tiles)
    samples = []
    for block in range(blocks):
        order = list(commands)
        random.Random(512 + block // 2).shuffle(order)
        if block % 2:
            order.reverse()
        for name in order:
            cmd = commands[name]
            for _ in range(4):
                cmd.launch()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(steps):
                cmd.launch()
            end.record()
            end.synchronize()
            samples.append(dict(block=block, mode=name, ms=start.elapsed_time(end) / steps))
    return dict(counts=info, blocks=samples, median_ms={name: median(r["ms"] for r in samples if r["mode"] == name)
                                                        for name in commands})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cases", nargs="+", default=["mixed65", "small", "mixed", "wide", "high_small", "high"])
    args = p.parse_args()
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    settings, cases = test_cases(args.cases)
    with tempfile.TemporaryDirectory() as folder:
        kernels = {"base": _duplicate_with_keys_from_order_warp_kernel}
        for name in ("zero", "full", "both"):
            kernels[name] = count_aware_binning(Path(folder), name).__globals__["_duplicate_with_keys_from_order_warp_kernel"]
        results = {c.name: replay(c, settings, kernels, args.blocks, args.steps) for c in cases}
    args.output.write_text(json.dumps(dict(warp=wp.__version__, steps=args.steps, cases=results), indent=2) + "\n")
