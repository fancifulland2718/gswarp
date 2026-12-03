"""Count candidate visits and accepted pixel lanes in saved gswarp forward state."""

import argparse
import json
import os
from pathlib import Path

from raster_visibility_cost import fixtures
from warp_versions import rasterizer, torch, wp
from gswarp._internal.backends.warp.math_kernels import _compute_alpha, _compute_power


@wp.kernel(enable_backward=False)
def count_visits(
    ranges: wp.array2d(dtype=wp.int32),
    points: wp.array(dtype=wp.int32),
    centers: wp.array(dtype=wp.vec2),
    conics: wp.array(dtype=wp.vec4),
    last: wp.array(dtype=wp.int32),
    width: int,
    height: int,
    grid_x: int,
    group_width: int,
    counts: wp.array2d(dtype=wp.int32),
):
    tid = wp.tid()
    tile = tid // 256
    group = (tid % 256) // 32
    lane = tid % 32
    across = 16 // group_width
    x = tile % grid_x * 16 + group % across * group_width + lane % group_width
    y = tile // grid_x * 16 + group // across * (32 // group_width) + lane // group_width
    start = ranges[tile, 0]
    prefix = int(0)
    if x < width and y < height and ranges[tile, 1] > start:
        prefix = last[y * width + x]
    steps = wp.tile_extract(wp.tile_reduce(wp.max, wp.tile(prefix)), 0)
    prefixes = wp.tile_extract(wp.tile_sum(wp.tile(prefix)), 0)
    nonempty = int(0)
    accepted = int(0)
    sparse = int(0)
    for pos in range(steps):
        use = int(0)
        if pos < prefix:
            idx = points[start + pos]
            center = centers[idx]
            conic = conics[idx]
            power = _compute_power(conic, center[0] - float(x), center[1] - float(y))
            if power <= 0.0 and _compute_alpha(conic, power) >= 1.0 / 255.0:
                use = 1
        votes = wp.tile_extract(wp.tile_sum(wp.tile(use)), 0)
        if votes > 0:
            nonempty += 1
            accepted += votes
            if votes <= 4:
                sparse += 1
    if lane == 0:
        counts[tid // 32, 0] = steps
        counts[tid // 32, 1] = prefixes
        counts[tid // 32, 2] = nonempty
        counts[tid // 32, 3] = accepted
        counts[tid // 32, 4] = sparse


def count(case, settings):
    out = rasterizer.rasterize_gaussians(**case.inputs, raster_settings=settings)
    st = out[0].grad_fn.forward_state
    pre, bins = st.preprocess, st.binning
    tiles = bins.grid_x * bins.grid_y
    lengths = bins.ranges[:tiles, 1] - bins.ranges[:tiles, 0]
    assert int(lengths.sum()) == bins.num_rendered
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    result = dict(pairs=bins.num_rendered, nonempty_tiles=int((lengths > 0).sum()), tiles=tiles,
                  max_tile_references=int(lengths.max()))
    for width in (16, 8):
        counts = torch.empty((tiles * 8, 5), dtype=torch.int32, device=out[0].device)
        args = [wp.from_torch(bins.ranges), wp.from_torch(bins.point_list), wp.from_torch(pre.points_xy_image, wp.vec2),
                wp.from_torch(pre.conic_opacity, wp.vec4), wp.from_torch(st.n_contrib.flatten()),
                settings.image_width, settings.image_height, bins.grid_x, width, wp.from_torch(counts)]
        wp.launch(count_visits, dim=tiles * 256, inputs=args, block_dim=32, stream=stream)
        steps, prefixes, nonempty, accepts, sparse = counts.sum(dim=0, dtype=torch.int64).tolist()
        assert 0 < nonempty <= steps <= 8 * bins.num_rendered
        assert nonempty <= accepts <= prefixes <= 32 * steps
        assert prefixes == int(st.n_contrib.sum())
        result[f"{32 // width}x{width}"] = dict(warp_steps=steps, pixel_prefixes=prefixes,
                nonempty_steps=nonempty, accepted_lanes=accepts, steps_with_one_to_four_votes=sparse)
    assert result["2x16"]["accepted_lanes"] == result["4x8"]["accepted_lanes"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    settings, cases = fixtures()
    results = {case.name: count(case, settings) for case in cases if case.name in ("mixed", "small", "wide", "compact")}
    assert results["mixed"] == results["compact"]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
