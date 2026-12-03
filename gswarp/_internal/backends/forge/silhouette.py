"""Use conservative Vulkan MAX mip levels to select seeds for a masked object."""
from contextlib import ExitStack

import numpy as np

from ...silhouette import seed_positions, silhouette_queries, silhouette_views
from .runtime import ti


@ti.kernel
def _upload(alpha: ti.types.ndarray(ti.u8, ndim=3), image: ti.types.rw_texture(2, fmt=ti.Format.r32f), view: ti.i32):
    for y, x in ti.ndrange(alpha.shape[1], alpha.shape[2]):
        image.store(ti.Vector([x, y]), ti.math.vec4(ti.cast(alpha[view, y, x], ti.f32)))


@ti.func
def _occupied(source: ti.template(), pyramid: ti.template(), lo, hi, level):
    value = 0.0
    for x, y in ti.static(ti.ndrange(2, 2)):
        pos = ti.math.ivec2(lo.x if ti.static(x == 0) else hi.x, lo.y if ti.static(y == 0) else hi.y)
        if level == 0:
            value = ti.max(value, source.fetch(pos, 0).x)
        else:
            value = ti.max(value, pyramid.fetch(pos, level - 1).x)
    return value != 0


@ti.kernel
def _intersect_host_cells(source: ti.types.texture(2), pyramid: ti.types.texture(2),
                          cells: ti.types.ndarray(ti.i32, ndim=2), keep: ti.types.ndarray(ti.i32, ndim=1)):
    for i in keep:
        level = cells[i, 4]
        if keep[i] != 0 and level >= 0:
            if not _occupied(source, pyramid, ti.math.ivec2(cells[i, 0], cells[i, 1]),
                             ti.math.ivec2(cells[i, 2], cells[i, 3]), level):
                keep[i] = 0


@ti.kernel
def _project_intersect(source: ti.types.texture(2), pyramid: ti.types.texture(2),
                       points: ti.types.ndarray(ti.f64, ndim=2), camera: ti.types.ndarray(ti.f64, ndim=3),
                       keep: ti.types.ndarray(ti.i32, ndim=1), width: ti.i32, height: ti.i32, v: ti.i32):
    size = ti.math.ivec2(width, height)
    for i in keep:
        if keep[i] == 0:
            continue
        clip = ti.Vector.zero(ti.f64, 4)
        for j in ti.static(range(4)):
            clip[j] = (points[i, 0] * camera[v, 0, j] + points[i, 1] * camera[v, 1, j]
                       + points[i, 2] * camera[v, 2, j]) + camera[v, 3, j]
        wlo, whi = clip.w - camera[v, 4, 3], clip.w + camera[v, 4, 3]
        if wlo <= 0 or clip.z <= camera[v, 4, 2] or clip.w - clip.z <= camera[v, 5, 0]:
            continue
        known = True
        lo, hi = ti.math.ivec2(0), ti.math.ivec2(0)
        for axis in ti.static(range(2)):
            a, b = clip[axis] - camera[v, 4, axis], clip[axis] + camera[v, 4, axis]
            lower = a / (wlo if a < 0 else whi)
            upper = b / (whi if b < 0 else wlo)
            if lower < -1 or upper > 1:
                known = False
            else:
                lo[axis] = ti.max(0, ti.cast(ti.floor(((lower + 1) * size[axis] - 1) * 0.5), ti.i32))
                hi[axis] = ti.min(size[axis] - 1, ti.cast(ti.ceil(((upper + 1) * size[axis] - 1) * 0.5), ti.i32))
        if known:
            span = ti.max(hi.x - lo.x, hi.y - lo.y)
            level = 0
            while span > 0:
                level += 1
                span >>= 1
            if not _occupied(source, pyramid, lo >> level, hi >> level, level):
                keep[i] = 0


def _view_batches(views, half_extent):
    # Bound the staging allocation independently of the number of cameras. A
    # caller may reuse the same mutable mask when yielding successive views.
    masks = cameras = None
    used = 0
    for p, alpha in silhouette_views(views):
        if masks is None or masks.shape[1:] != alpha.shape:
            if used:
                yield masks, cameras, used
            lanes = max(1, min(8, (8 << 20) // alpha.nbytes))
            masks = np.zeros((lanes, *alpha.shape), dtype=np.uint8)
            cameras = np.zeros((lanes, 6, 4), dtype=np.float64)
            used = 0
        masks[used] = alpha
        cameras[used, :4] = p
        cameras[used, 4] = half_extent * abs(p[:3]).sum(axis=0)
        cameras[used, 5, 0] = half_extent * abs(p[:3, 3] - p[:3, 2]).sum()
        used += 1
        if used == len(masks):
            yield masks, cameras, used
            used = 0
    if used:
        yield masks, cameras, used


def silhouette_seed_mask(points, views, *, half_extent, source_path, compiler_path):
    """Return a host boolean mask in seed order. Views yield (world-to-clip matrix, uint8 HW alpha).

    A seed is excluded when a fully visible bounding cube projects only onto
    transparent cells in any training view. half_extent is in world units.
    The result describes the finite cubes at initialization.
    """
    if ti.lang.impl.get_runtime().prog is None or ti.lang.impl.current_cfg().arch != ti.vulkan:
        raise RuntimeError("silhouette_seed_mask requires an active Vulkan runtime")
    points = seed_positions(points, half_extent)
    if not len(points):
        for _ in silhouette_views(views):
            pass
        return np.empty(0, dtype=np.bool_)
    factory = ti.hardware.image.VulkanSpdPlan
    keep = ti.ndarray(ti.i32, len(points))
    keep.fill(1)
    device_projection = ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64")
    if device_projection:
        positions = ti.ndarray(ti.f64, (keep.shape[0], 3))
        positions.from_numpy(np.ascontiguousarray(points))
        prepared = _view_batches(views, half_extent)
    else:
        cells = ti.ndarray(ti.i32, (keep.shape[0], 5))
        prepared = ((alpha[None], data, 1) for alpha, data in silhouette_queries(points, views, half_extent))
    shape = None
    with ExitStack() as owners:
        for alpha, data, count in prepared:
            if shape != alpha.shape:
                owners.close()
                shape = alpha.shape
                size = (shape[2], shape[1])
                upload = ti.ndarray(ti.u8, shape)
                if device_projection:
                    camera = ti.ndarray(ti.f64, data.shape)
                src = ti.Texture(ti.Format.r32f, size)
                plan = None
                out = src
                if max(size) > 1:
                    physical, levels = factory.output_layout(size, boundary="clamp")
                    out = ti.Texture(ti.Format.r32f, physical, mip_levels=levels)
                    plan = owners.enter_context(factory(src, out, reduction="max", boundary="clamp",
                                                        source_path=source_path, compiler_path=compiler_path))
            upload.from_numpy(alpha)
            if device_projection:
                camera.from_numpy(data)
            else:
                cells.from_numpy(data)
            for v in range(count):
                _upload(upload, src, v)
                if plan is not None:
                    plan.run()
                if device_projection:
                    _project_intersect(src, out, positions, camera, keep, *size, v)
                else:
                    _intersect_host_cells(src, out, cells, keep)
        return keep.to_numpy().astype(np.bool_)
