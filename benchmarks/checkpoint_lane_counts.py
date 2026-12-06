"""Count active lanes per Gaussian for rectangular 32-pixel backward groups."""

import argparse
import json
from pathlib import Path

from checkpoint_replay import inputs_from_ply, load_views
from gswarp._internal.backends.warp.math_kernels import _compute_alpha, _compute_power
from warp_versions import rasterizer, torch, wp


@wp.kernel(enable_backward=False)
def count_lanes(ranges: wp.array(dtype=wp.int32), ids: wp.array(dtype=wp.int32),
                centers: wp.array(dtype=wp.vec2), conics: wp.array(dtype=wp.vec4),
                last: wp.array(dtype=wp.int32), width: int, height: int, nx: int, group_width: int,
                counts: wp.array(dtype=wp.int32)):
    tid = wp.tid()
    tile = tid // 256
    lane = tid % 256
    across = 16 // group_width
    x = (tile % nx) * 16 + (lane // 32 % across) * group_width + lane % group_width
    y = (tile // nx) * 16 + (lane // (32 * across)) * (32 // group_width) + lane % 32 // group_width
    end = int(0)
    if x < width and y < height:
        end = last[y * width + x]
    limit = wp.tile_extract(wp.tile_reduce(wp.max, wp.tile(end)), 0)
    start = ranges[tile * 2]
    for j in range(limit):
        active = int(0)
        if j < end:
            idx = ids[start + j]
            center = centers[idx]
            conic = conics[idx]
            power = _compute_power(conic, center[0] - float(x), center[1] - float(y))
            if power <= 0.0 and _compute_alpha(conic, power) >= 1.0 / 255.0:
                active = 1
        total = wp.tile_extract(wp.tile_sum(wp.tile(active)), 0)
        if lane % 32 == 0:
            counts[8 * (start + j) + lane // 32] = total


def histogram(state, width, height, group_width=16):
    bins, pre = state.binning, state.preprocess
    counts = torch.full((8 * bins.num_rendered,), -1, device="cuda", dtype=torch.int32)
    arrays = ((bins.ranges.flatten(), wp.int32), (bins.point_list, wp.int32),
              (pre.points_xy_image, wp.vec2), (pre.conic_opacity, wp.vec4),
              (state.n_contrib.flatten(), wp.int32))
    wp.launch(count_lanes, dim=256 * bins.grid_x * bins.grid_y, block_dim=32,
              inputs=[*(wp.from_torch(t, dtype=dtype) for t, dtype in arrays),
                      width, height, bins.grid_x, group_width, wp.from_torch(counts)],
              stream=wp.stream_from_torch(torch.cuda.current_stream()))
    hist = torch.bincount(counts.long() + 1, minlength=34).tolist()
    padded = torch.nn.functional.pad(state.n_contrib.reshape(height, width),
                                     (0, 16 * bins.grid_x - width, 0, 16 * bins.grid_y - height))
    group_height = 32 // group_width
    groups = padded.reshape(bins.grid_y, 16 // group_height, group_height,
                            bins.grid_x, 16 // group_width, group_width)
    assert sum(hist[1:]) == int(groups.amax(dim=(2, 5)).sum())
    assert len(hist) == 34 and sum(hist) == counts.numel()
    return dict(pairs=bins.num_rendered, past_last=hist[0], active_lanes=hist[1:])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--views", type=int, default=6)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--max-width", type=int, default=1600)
    p.add_argument("--widths", nargs="+", type=int, choices=(4, 8, 16), default=[16])
    args = p.parse_args()
    ply = args.checkpoint / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
    data = inputs_from_ply(ply)
    records = []
    for view in load_views(args):
        image, _, _ = rasterizer.rasterize_gaussians(**data, raster_settings=view.settings)
        hits = set()
        for width in args.widths:
            counts = histogram(image.grad_fn.forward_state, view.settings.image_width, view.settings.image_height, width)
            hits.add(sum(i * n for i, n in enumerate(counts["active_lanes"])))
            records.append(dict(view=view.name, group_width=width, **counts))
        assert len(hits) == 1, f"Grouping changed the accepted pixel contributions for {view.name}"
    args.output.write_text(json.dumps(records, indent=2) + "\n")
