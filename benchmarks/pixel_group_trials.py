"""Generate local Warp pixel-adjoint variants for the checkpoint replay."""
from contextlib import contextmanager
from functools import lru_cache
import subprocess
from textwrap import indent
from unittest.mock import patch

from gswarp._internal.backends.warp import backward_ops
from sparse_forward import ROOT, load_module


@lru_cache(maxsize=1)
def baseline_adjoint():
    path = "gswarp/_internal/backends/warp/backward_kernels.py"
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}",
                                    "show", f"7d880b9:{path}"], cwd=ROOT, encoding="utf8")


@contextmanager
def replace_full_adjoint(kernel, cache):
    # Share one private launch cache across repeated blocks of this trial.
    with patch.multiple(backward_ops, _backward_render_tiles_warp32_kernel=kernel,
                        _backward_render_tiles_rgb_kernel=kernel, _C4_LAUNCH_CACHE_RENDER_BWD=cache):
        yield


def pixel_group_trial(folder, name, source=None):
    if source is None:
        source = baseline_adjoint()
    if name == "base16":
        return load_module(folder, name, source)
    start = source.index("    def _render_adjoint_kernel")
    before, body = source[:start], source[start:]
    if name.startswith("group"):
        width = 8 if name.startswith("group8") else 4
        across = 16 // width
        body = body.replace("(local_id % BLOCK_X)", f"((local_id // 32 % {across}) * {width} + local_id % {width})", 1)
        body = body.replace("(local_id // BLOCK_X)", f"((local_id // {32 * across}) * {32 // width} + local_id % 32 // {width})", 1)
    if "hybrid" in name:
        marker = "                    if wp.static(write_features):\n                        t_feat"
        start = body.index(marker)
        end = body.index("        return _backward_render_tiles_warp32_kernel", start)
        writes = """                    if wp.tile_extract(s_has_contribution, 0) <= 4:
                        if has_contribution != 0:
                            if wp.static(write_features):
                                wp.atomic_add(grad_feature, destination, my_grad_feat)
                            if compute_depth != 0:
                                wp.atomic_add(grad_depths, destination, my_grad_depth)
                            if wp.static(write_footprint):
                                wp.atomic_add(grad_points_xy, destination, my_grad_xy)
                                wp.atomic_add(grad_conic_opacity, destination, my_grad_co)
                    else:
"""
        body = body[:start] + writes + indent(body[start:end], "    ") + body[end:]
    elif name == "batch32":
        start = body.index("            for step in range(warp_max_lc):")
        end = body.index("        return _backward_render_tiles_warp32_kernel", start)
        inner = body[body.index("                my_grad_feat =", start):end]
        inner = inner.replace("xy = points_xy_image[coll_id]", "xy = wp.tile_extract(batch_xy, j)")
        inner = inner.replace("con_o = conic_opacity[coll_id]", "con_o = wp.tile_extract(batch_co, j)")
        # Extract uniformly: tiled collectives must be reached by the entire block.
        inner = inner.replace("                    xy = wp.tile_extract(batch_xy, j)\n", "")
        inner = inner.replace("                    con_o = wp.tile_extract(batch_co, j)\n", "")
        batch = """            for chunk in range((warp_max_lc + 31) // 32):
                top = warp_max_lc - 1 - chunk * 32
                slot = top - local_id % 32
                point = point_list[start + wp.max(slot, 0)]
                batch_ids = wp.tile(point)
                coord = wp.vec2(points_xy_image[point])
                conic = wp.vec4(conic_opacity[point])
                batch_xy = wp.tile(coord, preserve_type=True)
                batch_co = wp.tile(conic, preserve_type=True)
                for j in range(wp.min(32, top + 1)):
                    pos = top - j
                    coll_id = wp.tile_extract(batch_ids, j)
                    xy = wp.tile_extract(batch_xy, j)
                    con_o = wp.tile_extract(batch_co, j)
"""
        body = body[:start] + batch + indent(inner, "    ") + body[end:]
    elif not name.startswith("group") and name != "rgb":
        raise ValueError(name)
    if "rgb" in name:
        body = body.replace("if compute_depth != 0:", "if wp.static(False):")
        body = body.replace("if has_alpha_grad != 0:", "if wp.static(False):")
    return load_module(folder, name, before + body)


GROUP_TRIALS = ("base16", "group8", "group4", "hybrid4", "batch32", "group4_hybrid", "group8_hybrid",
                "rgb", "group8_rgb", "group8_hybrid_rgb")
