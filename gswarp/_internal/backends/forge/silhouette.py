"""Use conservative Vulkan MAX mip levels to select seeds for a masked object."""
from contextlib import ExitStack

import numpy as np

from ...silhouette import silhouette_queries
from .runtime import ti


@ti.kernel
def _upload(alpha: ti.types.ndarray(ti.u8, ndim=2), image: ti.types.rw_texture(2, fmt=ti.Format.r32f)):
    for y, x in alpha:
        image.store(ti.Vector([x, y]), ti.math.vec4(ti.cast(alpha[y, x], ti.f32)))


@ti.kernel
def _intersect(source: ti.types.texture(2), pyramid: ti.types.texture(2),
               cells: ti.types.ndarray(ti.i32, ndim=2), keep: ti.types.ndarray(ti.i32, ndim=1)):
    for i in keep:
        level = cells[i, 4]
        if keep[i] != 0 and level >= 0:
            value = 0.0
            for xs, ys in ti.static(ti.ndrange(2, 2)):
                pos = ti.math.ivec2(cells[i, xs * 2], cells[i, ys * 2 + 1])
                if level == 0:
                    value = ti.max(value, source.fetch(pos, 0).x)
                else:
                    value = ti.max(value, pyramid.fetch(pos, level - 1).x)
            if value == 0:
                keep[i] = 0


def silhouette_seed_mask(points, views, *, half_extent, source_path, compiler_path):
    """Return a host boolean mask in seed order. Views yield (world-to-clip matrix, uint8 HW alpha).

    A seed is excluded when a fully visible bounding cube projects only onto
    transparent cells in any training view. half_extent is in world units.
    The result describes the finite cubes at initialization.
    """
    if ti.lang.impl.get_runtime().prog is None or ti.lang.impl.current_cfg().arch != ti.vulkan:
        raise RuntimeError("silhouette_seed_mask requires an active Vulkan runtime")
    factory = ti.hardware.image.VulkanSpdPlan
    keep = ti.ndarray(ti.i32, max(1, len(points)))
    keep.fill(1)
    cells = ti.ndarray(ti.i32, (keep.shape[0], 5))
    shape = None
    with ExitStack() as owners:
        for alpha, queries in silhouette_queries(points, views, half_extent):
            if not len(points):
                continue
            if shape != alpha.shape:
                owners.close()
                shape = alpha.shape
                size = shape[::-1]
                upload = ti.ndarray(ti.u8, shape)
                src = ti.Texture(ti.Format.r32f, size)
                plan = None
                out = src
                if max(size) > 1:
                    physical, levels = factory.output_layout(size, boundary="clamp")
                    out = ti.Texture(ti.Format.r32f, physical, mip_levels=levels)
                    plan = owners.enter_context(factory(src, out, reduction="max", boundary="clamp",
                                                        source_path=source_path, compiler_path=compiler_path))
            upload.from_numpy(alpha)
            cells.from_numpy(queries)
            _upload(upload, src)
            if plan is not None:
                plan.run()
            _intersect(src, out, cells, keep)
        return keep.to_numpy()[:len(points)].astype(np.bool_)
