"""Gaussian-to-tile expansion and per-pixel front-to-back compositing."""

import json
import os
from functools import lru_cache
from inspect import signature

import numpy as np
import torch

from ...._tuning import raster_workload_class as _workload_key
from ...depth import INVERSE_DEPTH
from .coverage import band_interval, intersects, uses_bands
from .geometry import array, indices, pairs, points, scalars, vec2, vec3
from .runtime import active_arch, ti

# Packed depth keys and already depth-ordered tile IDs have different host costs.
NATIVE_PACKED_MIN_PAIRS = 65_536
NATIVE_ORDERED_MIN_PAIRS = 262_144

# Released Forge packages may not expose private uninitialized allocations.
_sort_scratch_kwargs = {"zero_fill": False} if "zero_fill" in signature(ti.ndarray).parameters else {}

longs = array(ti.i64, ndim=1)
pixels = array(ti.f32, ndim=3)
image_indices = array(ti.i32, ndim=2)


@ti.kernel
def depth_payload(z: scalars, counts: longs, depths: indices, payload: longs):
    for i in counts:
        depths[i] = ti.bit_cast(z[i], ti.i32)
        # Preserve an oversized count through sorting for the int32 total check.
        count = ti.min(counts[i], ti.i64(1) << 31)
        payload[i] = (count << 32) | i


@ti.kernel
def unpack_payload(payload: longs, order: longs, points_out: indices, counts_out: longs):
    for i in order:
        value = ti.cast(payload[order[i]], ti.u64)
        points_out[i], counts_out[i] = ti.cast(value, ti.i32), ti.cast(value >> 32, ti.i64)


@ti.func
def pair_key(tile, depth):
    return (ti.cast(tile, ti.i64) << 32) | ti.bit_cast(depth, ti.i32)


@ti.func
def emit_pair(
    pos, point, tile, depth, packed: ti.template(), keys: ti.template(), ids: ti.template()
):
    if ti.static(packed):
        keys[pos] = pair_key(tile, depth)
    else:
        keys[pos] = tile
    ids[pos] = point


@ti.func
def coverage_records(r, mode):
    sx, sy = r.z - r.x, r.w - r.y
    area = ti.i64(sx) * sy
    size = 0
    if uses_bands(area, mode):
        size = ti.min(sx, sy)
    elif area > 1 and mode == 2:
        size = 1  # Up to 64 exact tile predicates in one bit mask.
    return size


@ti.kernel
def record_sizes(rect: array(ti.math.ivec4, ndim=1), mode: ti.i32, sizes: longs):
    for i in rect:
        sizes[i] = coverage_records(rect[i], mode)


@ti.kernel
def build_coverage(rect: array(ti.math.ivec4, ndim=1), xy: pairs, conic: points,
                   opacity: scalars, mode: ti.i32, record_ends: longs,
                   records: array(ti.math.ivec2, ndim=1), counts: longs,
                   declared: array(ndim=1), validate: ti.template()):
    """Count from the same integer decisions that the emit kernels will consume."""
    for i in rect:
        r = rect[i]
        sx, sy = r.z - r.x, r.w - r.y
        area = ti.i64(sx) * sy
        count = area
        first = ti.i64(0)
        if i > 0:
            first = record_ends[i - 1]
        if record_ends[rect.shape[0] - 1] > records.shape[0]:
            # The bounded device plan publishes scratch demand and retries
            # before consuming any partial coverage or touching the pair list.
            count = record_ends[i] - first
        elif record_ends[i] > first:
            threshold = 2 * ti.log(ti.max(255 * opacity[i], 1.0))
            count = ti.i64(0)
            if uses_bands(area, mode):
                across = sy <= sx
                point = xy[i] if across else xy[i].yx
                q = conic[i] if across else conic[i].zyx
                u0, u1, v0 = r.x, r.z, r.y
                if not across:
                    u0, u1, v0 = r.y, r.w, r.x
                for j in range(ti.min(sx, sy)):
                    span = band_interval(point, q, threshold, v0 + j, u0, u1)
                    records[first + j] = span
                    count += ti.max(0, span.y - span.x)
            else:
                mask = ti.Vector([ti.u32(0), ti.u32(0)])
                for j in range(ti.i32(area)):
                    if intersects(xy[i], conic[i], threshold, r.xy + ti.Vector([j % sx, j // sx])):
                        mask[j // 32] |= ti.u32(1) << (j % 32)
                        count += 1
                records[first] = ti.cast(mask, ti.i32)
        if ti.static(validate):
            if record_ends[rect.shape[0] - 1] <= records.shape[0] and count != declared[i]:
                # An externally supplied count cannot safely index this coverage.
                count = ti.i64(1) << 31
        counts[i] = count


@ti.func
def emit_rows(rect: ti.template(), ends: ti.template(), z: ti.template(),
              record_ends: ti.template(), records: ti.template(), mode, nx, order: ti.template(),
              ordered: ti.template(), packed: ti.template(), keys: ti.template(), ids: ti.template(),
              publish: ti.template(), extent: ti.template()):
    for j in range(rect.shape[0]):
        if ti.static(publish):
            total = ends[rect.shape[0] - 1]
            if j == rect.shape[0] - 1:
                n = ti.cast(total, ti.i32) if 0 <= total <= keys.shape[0] else -1
                ti.device_extent_publish(extent, keys.shape[0], n)
            if total < 0 or total > keys.shape[0]:
                continue
        i = j
        if ti.static(ordered):
            i = order[j]
        r = rect[i]
        pos = ti.i64(0)
        if j > 0:
            pos = ends[j - 1]
        sx, sy = r.z - r.x, r.w - r.y
        area = ti.i64(sx) * sy
        first = ti.i64(0)
        if i > 0:
            first = record_ends[i - 1]
        if uses_bands(area, mode):
            across = sy <= sx
            for row in range(ti.min(sx, sy)):
                span = records[first + row]
                for u in range(span.x, span.y):
                    tile = (r.y + row) * nx + u if across else u * nx + r.x + row
                    emit_pair(pos, i, tile, z[i], packed, keys, ids)
                    pos += 1
        elif mode == 2 and area > 1:
            mask = ti.cast(records[first], ti.u32)
            for bit in range(ti.i32(area)):
                if mask[bit // 32] & (ti.u32(1) << (bit % 32)):
                    tile = (r.y + bit // sx) * nx + r.x + bit % sx
                    emit_pair(pos, i, tile, z[i], packed, keys, ids)
                    pos += 1
        else:
            for y in range(r.y, r.w):
                for x in range(r.x, r.z):
                    emit_pair(pos, i, y * nx + x, z[i], packed, keys, ids)
                    pos += 1


@ti.kernel
def emit(rect: array(ti.math.ivec4, ndim=1), ends: longs, z: scalars,
         record_ends: longs, records: array(ti.math.ivec2, ndim=1), mode: ti.i32,
         nx: ti.i32, order: indices, ordered: ti.template(), packed: ti.template(),
         keys: array(ndim=1), ids: array(ndim=1)):
    emit_rows(rect, ends, z, record_ends, records, mode, nx, order, ordered, packed, keys, ids, False, ids)


@ti.kernel
def emit_prefix(rect: array(ti.math.ivec4, ndim=1), ends: longs, z: scalars,
                record_ends: longs, records: array(ti.math.ivec2, ndim=1), mode: ti.i32,
                nx: ti.i32, order: indices, ordered: ti.template(), packed: ti.template(),
                keys: array(ndim=1), ids: array(ndim=1), extent: indices):
    emit_rows(rect, ends, z, record_ends, records, mode, nx, order, ordered, packed, keys, ids, True, extent)


@ti.kernel
def pack_keys(keys: longs, ids: indices, depths: scalars):
    for i in keys:
        keys[i] = pair_key(keys[i], depths[ids[i]])


@ti.func
def gather_ids(ids: ti.template(), order: ti.template(), index):
    return ids[order[index]]


@ti.func
def mark_range(k, n, sorted_keys: ti.template(), packed: ti.template(), ranges_out: ti.template()):
    shift = ti.static(32 if packed else 0)
    tile = sorted_keys[k] >> shift
    if k == 0 or sorted_keys[ti.max(k - 1, 0)] >> shift != tile:
        ranges_out[tile][0] = k
    if (
        k + 1 == n
        or sorted_keys[ti.min(k + 1, n - 1)] >> shift != tile
    ):
        ranges_out[tile][1] = k + 1


@ti.kernel
def ranges(
    sorted_keys: array(ndim=1),
    packed: ti.template(),
    ranges_out: array(ti.math.ivec2, ndim=1),
    ids: indices,
    permutation: longs,
    sorted_ids: indices,
):
    for k in range(sorted_keys.shape[0]):
        sorted_ids[k] = gather_ids(ids, permutation, k)
        mark_range(k, sorted_keys.shape[0], sorted_keys, packed, ranges_out)


@ti.kernel
def export_ranges(
    keys: array(ndim=1),
    ids: array(ndim=1),
    packed: ti.template(),
    ranges_out: array(ti.math.ivec2, ndim=1),
    sorted_ids: indices,
):
    # The destination shape is the active prefix of possibly larger plan storage.
    for k in range(sorted_ids.shape[0]):
        sorted_ids[k] = ti.cast(ids[k], ti.i32)
        mark_range(k, sorted_ids.shape[0], keys, packed, ranges_out)


@ti.func
def write_prefix_ranges(keys: ti.template(), ids: ti.template(), extent: ti.template(),
                        ranges_out: ti.template(), sorted_ids: ti.template()):
    for k in range(ti.device_extent_count(extent)):
        sorted_ids[k] = ti.cast(ids[k], ti.i32)
        mark_range(k, ti.device_extent_count(extent), keys, True, ranges_out)


@ti.kernel
def export_prefix_ranges(
    keys: longs, ids: array(ti.u32, ndim=1), extent: indices, ends: longs,
    ranges_out: array(ti.math.ivec2, ndim=1), sorted_ids: indices, total: longs,
):
    total[0] = ends[ends.shape[0] - 1]
    write_prefix_ranges(keys, ids, extent, ranges_out, sorted_ids)


@ti.kernel
def export_sorted_prefix(keys: longs, ids: array(ti.u32, ndim=1), extent: indices,
                         ranges_out: array(ti.math.ivec2, ndim=1), sorted_ids: indices):
    write_prefix_ranges(keys, ids, extent, ranges_out, sorted_ids)


@ti.kernel
def publish_pair_count(ends: longs, total: longs):
    total[0] = ends[ends.shape[0] - 1]


@ti.kernel
def coverage_totals(record_ends: longs, ends: longs, totals: longs):
    totals[0] = record_ends[record_ends.shape[0] - 1]
    totals[1] = ends[ends.shape[0] - 1]


@ti.kernel
def pad_radix_tail(keys: array(ndim=1), ids: array(ti.u32, ndim=1), extent: indices, packed: ti.template()):
    for i in range(ti.device_extent_count(extent), keys.shape[0]):
        if ti.static(packed):
            keys[i] = ti.i64(0x7fff_ffff_ffff_ffff)
        else:
            keys[i] = ti.u32(0xffff_ffff)
        ids[i] = 0


def vulkan_sort_policy(torch_mode=False):
    # The explicit legacy "torch" mode retains its Vulkan host/device crossover.
    return os.environ.get("GSWARP_FORGE_VULKAN_SORT", "auto" if torch_mode else "prefer_native")


def use_native_tile_sort(count, *, packed, torch_mode=False):
    program = ti.lang.impl.get_runtime().prog
    if program.config().arch == ti.cuda:
        return not torch_mode and program.cuda_device_radix_sort_available()
    if program.config().arch != ti.vulkan:
        return False
    mode = vulkan_sort_policy(torch_mode)
    if mode == "prefer_native":
        return program.vulkan_radix_sort_available()
    if mode == "host":
        return False
    if mode == "auto":
        if count < 32768:
            return False
        thresholds = native_sort_thresholds(vulkan_raster_caps())
        threshold = thresholds["packed" if packed else "ordered"]
        return count >= threshold and program.vulkan_radix_sort_available()
    if mode != "native":
        raise ValueError("GSWARP_FORGE_VULKAN_SORT must be prefer_native, auto, host or native")
    if not program.vulkan_radix_sort_available():
        raise RuntimeError("Native Vulkan radix sort is unavailable on the active Forge device")
    return True


def tile_sort_end_bit(packed, tile_count):
    # Keep a distinct all-ones tile code for padding even at powers of two.
    if packed and getattr(ti.algorithms.PreparedSortPlan, "supports_bit_range", False):
        return min(64, 32 + int(tile_count).bit_length())
    return None


def prepare_tile_sort(keys, values, end_bit):
    if end_bit is None:
        return ti.algorithms.PreparedSortPlan(keys, values)
    return ti.algorithms.PreparedSortPlan(keys, values, end_bit=end_bit)


def native_tile_sort(emit_args, ids, ranges, *, packed, checkpoint=None):
    # Scratch belongs to this sort. The exported arrays belong to this forward.
    # emit writes both arrays over the exact pair count before the sort reads them.
    keys = ti.ndarray(ti.i64 if packed else ti.i32, len(ids), **_sort_scratch_kwargs)
    values = ti.ndarray(ti.i32, len(ids), **_sort_scratch_kwargs)
    from .runtime import launch

    launch(emit, *emit_args, packed, keys, values, outputs=())
    sort_and_export(keys, values, packed, ranges, ids, checkpoint)


def sort_and_export(keys, values, packed, ranges, ids, checkpoint=None):
    bits = tile_sort_end_bit(packed, ranges.shape[0])
    with prepare_tile_sort(keys, values, bits) as plan:
        plan.run()
        export_tile_list(keys, values, packed, ranges, ids, checkpoint)


def export_tile_list(keys, values, packed, ranges, ids, checkpoint):
    from .vulkan_buffers import publish

    args = keys, values, packed, ranges, ids
    outputs, zero = ("ranges_out", "sorted_ids"), ("ranges_out",)
    if checkpoint is None:
        publish(export_ranges, *args, outputs=outputs, zero=zero)
    else:
        checkpoint.launch(export_ranges, args, outputs, zero)


def host_ordered_ids(keys, ids, ranges):
    """Break tile ties in a nonempty depth-ordered list by their unique emission slot."""
    count = len(ids)
    tags = keys.numpy().astype(np.uint64)
    tags <<= 32
    tags |= np.arange(count, dtype=np.uint32)
    tags.sort()
    tiles = (tags >> 32).astype(np.int32)
    starts = np.r_[0, np.flatnonzero(tiles[1:] != tiles[:-1]) + 1]
    occupied = tiles[starts]
    bounds = ranges.numpy()
    bounds[occupied, 0] = starts
    bounds[occupied, 1] = np.r_[starts[1:], count]
    return torch.from_numpy(ids.numpy()[tags.astype(np.uint32)])


@ti.func
def power_at(delta, conic):
    dx, dy = delta
    a, b, c = conic
    return -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy


@ti.func
def sample(delta, conic, opacity):
    power = power_at(delta, conic)
    g = ti.exp(ti.min(power, 0.0))
    alpha = ti.min(0.99, opacity * g) if power <= 0 else 0.0
    return g, alpha


@ti.func
def record_flow(
    success,
    top_k,
    plane,
    pixel,
    point,
    contribution,
    delta,
    contributors: ti.template(),
    weights: ti.template(),
    offsets: ti.template(),
):
    if success < top_k:
        slot = success * plane + pixel
        contributors[slot], weights[slot] = point, contribution
        offsets[slot], offsets[top_k * plane + slot] = delta.x, delta.y


@ti.func
def image_adjoints(gc: ti.template(), gz: ti.template(), ga: ti.template(), y, x, depth_mode, present: ti.template()):
    rgb, depth, alpha = vec3(0), 0.0, 0.0
    if ti.static(present[0]):
        rgb = vec3(gc[0, y, x], gc[1, y, x], gc[2, y, x])
    if ti.static(present[1]):
        depth = gz[0, y, x] if depth_mode else 0.0
    if ti.static(present[2]):
        alpha = ga[0, y, x]
    return rgb, depth, alpha


@ti.func
def depth_feature(z, mode):
    return 1.0 / z if mode == INVERSE_DEPTH else z


@ti.func
def depth_feature_grad(value, mode, grad):
    return -value * value * grad if mode == INVERSE_DEPTH else grad


@ti.func
def adjoint_terms(a, g, before, d_alpha, grad_rgb, grad_z, delta, q, w, h, opacity):
    d_power = opacity * g * d_alpha
    dx, dy = delta
    center = -0.5 * d_power * vec2(w * (q.x * dx + q.y * dy), h * (q.y * dx + q.z * dy))
    conic = -0.5 * d_power * vec3(dx * dx, dx * dy, dy * dy)
    return center, conic, g * d_alpha, before * a * grad_rgb, before * a * grad_z


@ti.func
def accumulate_adjoint(
    i,
    a,
    g,
    before,
    d_alpha,
    grad_rgb,
    grad_z,
    delta,
    q,
    w,
    h,
    opacity: ti.template(),
    g_xy: ti.template(),
    g_conic: ti.template(),
    g_opacity: ti.template(),
    g_rgb: ti.template(),
    g_z: ti.template(),
    write_depth: ti.template(),
):
    center, conic, op, rgb, z = adjoint_terms(
        a, g, before, d_alpha, grad_rgb, grad_z, delta, q, w, h, opacity[i]
    )
    g_xy[i] += center
    g_conic[i] += conic
    g_opacity[i] += op
    g_rgb[i] += rgb
    if ti.static(write_depth):
        g_z[i] += z


@ti.func
def global_candidate(r, tx, ty, xy: ti.template(), conic: ti.template(), opacity: ti.template(), i, mode: ti.template()):
    # Match pair emission on demand, including clamped support and sweep rounding.
    accepted = r.x <= tx < r.z and r.y <= ty < r.w
    if ti.static(mode != 0):
        if accepted:
            sx, sy = r.z - r.x, r.w - r.y
            area = sx * sy
            threshold = 2 * ti.log(ti.max(255 * opacity[i], 1.0))
            if uses_bands(area, mode):
                if sy <= sx:
                    span = band_interval(xy[i], conic[i], threshold, ty, r.x, r.z)
                    accepted = span.x <= tx < span.y
                else:
                    span = band_interval(xy[i].yx, conic[i].zyx, threshold, tx, r.y, r.w)
                    accepted = span.x <= ty < span.y
            elif area > 1:
                accepted = intersects(xy[i], conic[i], threshold, ti.math.ivec2(tx, ty))
    return accepted


@lru_cache(maxsize=4)
def pixel_kernels(global_mode=None):
    """Specialize just the candidate traversal. Both layouts share compositing and its adjoint."""
    global_order = global_mode is not None
    region_array = array(ti.math.ivec4 if global_order else ti.math.ivec2, ndim=1)

    @ti.kernel
    def render(
        ranges_in: region_array,
        ids: indices,
        xy: pairs,
        conic: points,
        opacity: scalars,
        rgb: points,
        z: scalars,
        bg: scalars,
        depth_enabled: ti.i32,
        color: pixels,
        depth: pixels,
        alpha: pixels,
        last: image_indices,
        transmittance: pixels,
        top_k: ti.i32,
        write_flow: ti.template(),
        contributors: indices,
        weights: scalars,
        offsets: scalars,
    ):
        for y, x in last:
            nx = (last.shape[1] + 15) // 16
            interval = ti.math.ivec2(0, ids.shape[0])
            if ti.static(not global_order):
                interval = ranges_in[(y // 16) * nx + x // 16]
            trans, weight, depth_sum, rgb_sum = 1.0, 0.0, 0.0, vec3(0)
            success = 0
            end = interval.x
            for k in range(interval.x, interval.y):
                i = ids[k]
                if ti.static(global_order):
                    if not global_candidate(ranges_in[i], x // 16, y // 16, xy, conic, opacity, i, global_mode):
                        continue
                _, a = sample(xy[i] - vec2(x, y), conic[i], opacity[i])
                if a >= 1 / 255:
                    next_trans = trans * (1 - a)
                    if next_trans < 1e-4:
                        break
                    if ti.static(write_flow):
                        record_flow(
                            success,
                            top_k,
                            last.shape[0] * last.shape[1],
                            y * last.shape[1] + x,
                            i,
                            a * trans,
                            xy[i] - vec2(x, y),
                            contributors,
                            weights,
                            offsets,
                        )
                        success += 1
                    rgb_sum += (a * trans) * rgb[i]
                    weight += a * trans
                    if depth_enabled:
                        depth_sum += (a * trans) * depth_feature(z[i], depth_enabled)
                    trans = next_trans
                    end = k + 1
            for channel in ti.static(range(3)):
                color[channel, y, x] = rgb_sum[channel] + trans * bg[channel]
            depth[0, y, x], alpha[0, y, x], last[y, x] = depth_sum, weight, end
            transmittance[0, y, x] = trans


    return render, pixel_adjoint(global_mode)


@lru_cache(maxsize=32)
def pixel_adjoint(global_mode=None, image_grads=(True, True, True)):
    global_order = global_mode is not None
    region_array = array(ti.math.ivec4 if global_order else ti.math.ivec2, ndim=1)

    @ti.kernel
    def backward(
        ranges_in: region_array,
        ids: indices,
        xy: pairs,
        conic: points,
        opacity: scalars,
        rgb: points,
        z: scalars,
        bg: scalars,
        depth_enabled: ti.i32,
        transmittance: pixels,
        last: image_indices,
        gc: pixels,
        gz: pixels,
        ga: pixels,
        g_xy: pairs,
        g_conic: points,
        g_opacity: scalars,
        g_rgb: points,
        g_z: scalars,
    ):
        for y, x in last:
            h, w = last.shape[0], last.shape[1]
            start = 0
            if ti.static(not global_order):
                start = ranges_in[(y // 16) * ((w + 15) // 16) + x // 16].x
            end = last[y, x]
            trans = transmittance[0, y, x]
            grad_rgb, grad_z, grad_a = image_adjoints(gc, gz, ga, y, x, depth_enabled, image_grads)
            # Accumulated loss sensitivity of the sub-composite behind this splat.
            behind = vec3(bg[0], bg[1], bg[2]).dot(grad_rgb)
            for j in range(end - start):
                i = ids[end - 1 - j]
                if ti.static(global_order):
                    if not global_candidate(ranges_in[i], x // 16, y // 16, xy, conic, opacity, i, global_mode):
                        continue
                delta = xy[i] - vec2(x, y)
                g, a = sample(delta, conic[i], opacity[i])
                if a >= 1 / 255:
                    trans /= 1 - a
                    value = 0.0
                    if ti.static(image_grads[1]):
                        value = depth_feature(z[i], depth_enabled)
                    local = grad_rgb.dot(rgb[i]) + grad_z * value + grad_a
                    d_alpha = trans * (local - behind)
                    behind = a * local + (1 - a) * behind
                    accumulate_adjoint(
                        i,
                        a,
                        g,
                        trans,
                        d_alpha,
                        grad_rgb,
                        depth_feature_grad(value, depth_enabled, grad_z),
                        delta,
                        conic[i],
                        w,
                        h,
                        opacity,
                        g_xy,
                        g_conic,
                        g_opacity,
                        g_rgb,
                        g_z,
                        ti.static(image_grads[1]),
                    )

    return backward


render, backward = pixel_kernels()


@lru_cache(maxsize=1)
def _vulkan_raster_caps(generation):
    program = ti.lang.impl.get_runtime().prog
    device = json.loads(program._vulkan_runtime_diagnostics()["device_json"])
    caps = program.get_device_caps()
    return {
        "device": device["device_name"],
        "vendor_id": device["vendor_id"],
        "device_id": device["device_id"],
        "uuid": device["device_uuid"],
        "subgroup_size": device["subgroup_size"],
        "workgroup_limit": min(device["max_workgroup_invocations"], device["max_workgroup_size_x"]),
        "subgroup_basic": bool(caps.get("spirv_has_subgroup_basic")),
        "subgroup_arithmetic": bool(caps.get("spirv_has_subgroup_arithmetic")),
        "subgroup_shuffle_relative": bool(caps.get("spirv_has_subgroup_shuffle_relative")),
        "native_f32_atomic_add": bool(caps.get("spirv_has_atomic_float_add")),
    }


def vulkan_raster_caps():
    return dict(_vulkan_raster_caps(ti.lang.impl.runtime_generation()))


def native_sort_thresholds(caps):
    # RTX 5090 crossover from paired host/native runs; keep the general cutoffs elsewhere.
    if (caps["vendor_id"], caps["device_id"]) == (0x10DE, 0x2B85):
        return {"packed": 32768, "ordered": 98304}
    return {"packed": NATIVE_PACKED_MIN_PAIRS, "ordered": NATIVE_ORDERED_MIN_PAIRS}


@lru_cache(maxsize=1)
def _cuda_raster_caps(generation):
    return dict(ti.lang.impl.get_runtime().prog._cuda_device_identity())


# Measured RTX 5090 workload classes (power-of-two ceilings for tile count,
# Gaussian count and mean pairs per tile). An unknown class keeps the device default.
_grouped_5090 = frozenset({(1024, 65536, 256), (1024, 4096, 16),
                           (4096, 65536, 128), (4096, 4096, 8)})
_sparse_sh_5090 = frozenset({(4096, 2097152, 512), (4096, 2097152, 1024)})
# Measured RGB runs cover these early Truck classes and Lego/Chair's fixed
# 524288-point class; these are not a rectangular range.
# See benchmarks/results/forge-phase-gap-5090.json. Sparse SH remains separate.
_dense_rgb_5090 = _sparse_sh_5090 | {
    (4096, 262144, 256), (4096, 262144, 512),
    (4096, 524288, 256), (4096, 524288, 512),
    (4096, 1048576, 512), (4096, 1048576, 1024),
    (4096, 2097152, 2048),
}
_grouped_no_depth_cuda_5090 = _dense_rgb_5090 | {(4096, 131072, 256)}
_shared_cuda_5090 = frozenset({(512, 65536, 512), (1024, 65536, 256), (4096, 65536, 128)})
_shared_vulkan_5090 = _shared_cuda_5090 | _grouped_5090 | {
    (128, 4096, 64), (128, 65536, 1024), (512, 4096, 32),
}
_last_selection = None
_last_forward = None


def _is_5090(arch, caps):
    if not caps:
        return False
    if arch == ti.cuda:
        return caps.get("device_name") == "NVIDIA GeForce RTX 5090" and caps.get("device_compute_capability") == 120
    identity = caps.get("vendor_id"), caps.get("device_id"), caps.get("subgroup_size")
    return arch == ti.vulkan and identity == (0x10de, 0x2b85, 32)


def prefer_sparse_sh(workload):
    if _workload_key(workload) not in _sparse_sh_5090:
        return False
    arch = active_arch()
    generation = ti.lang.impl.runtime_generation()
    if arch == ti.cuda:
        return _is_5090(arch, _cuda_raster_caps(generation))
    return arch == ti.vulkan and _is_5090(arch, _vulkan_raster_caps(generation))


def select_subgroup_sum(request, caps):
    """Prepare a fixed-width shuffle only when the device contract permits it."""
    if request not in ("auto", "arithmetic", "shuffle"):
        raise ValueError("GSWARP_FORGE_SUBGROUP_SUM must be auto, arithmetic or shuffle")
    capable = caps.get("subgroup_size") == 32 and caps.get("subgroup_shuffle_relative", False)
    if request == "shuffle" and not capable:
        raise ValueError("shuffle sum requires 32 lanes and relative subgroup shuffle")
    return "shuffle" if capable and request != "arithmetic" else "arithmetic"


def select_raster(mode, arch, caps=None, workload=None, *, with_depth=True):
    if mode not in ("auto", "pixel", "warp32", "subgroup", "subgroup_vote"):
        raise ValueError("GSWARP_FORGE_RASTER must be auto, pixel, warp32, subgroup or subgroup_vote")
    if mode == "pixel":
        return "pixel"
    if mode == "warp32":
        if arch != ti.cuda:
            raise ValueError("warp32 raster requires CUDA")
        return "warp32"
    if mode == "subgroup_vote" and arch != ti.vulkan:
        raise ValueError("subgroup_vote raster requires Vulkan")
    if arch == ti.cuda:
        if mode == "subgroup":
            return "warp32_subgroup"
        if _is_5090(arch, caps):
            key = _workload_key(workload)
            if key in _grouped_5090 or (not with_depth and key in _grouped_no_depth_cuda_5090):
                return "warp32_subgroup"
        return "warp32"
    capable = (arch == ti.vulkan and caps is not None and caps["subgroup_basic"]
               and caps["subgroup_arithmetic"] and caps["workgroup_limit"] >= 256)
    if mode in ("subgroup", "subgroup_vote"):
        if not capable:
            raise ValueError("subgroup raster requires Vulkan compute subgroup arithmetic and 256 threads per block")
        if mode == "subgroup_vote" and not caps["native_f32_atomic_add"]:
            raise ValueError("subgroup_vote raster requires native Vulkan FP32 atomic add")
        return mode
    if capable:
        key = _workload_key(workload)
        grouped = key in _grouped_5090 or (not with_depth and key in _dense_rgb_5090)
        if not caps["native_f32_atomic_add"] or (_is_5090(arch, caps) and grouped):
            return "subgroup"
    return "pixel"


def select_forward(request, mode, route, arch, caps, workload, *, with_depth=True):
    original = "warp32" if route.startswith("warp32") else "pixel"
    # The vote variant overrides backward writes only. Keep workload selection
    # for its forward pass unless the caller explicitly requests a forward.
    if request == "device" or (request == "auto" and mode not in ("auto", "subgroup_vote")):
        return original
    if request == "pixel":
        return "pixel"
    shared_ok = arch == ti.cuda or (arch == ti.vulkan and caps and caps["workgroup_limit"] >= 256)
    if request == "shared":
        if not shared_ok:
            raise ValueError("shared raster requires CUDA or Vulkan with 256 threads per workgroup")
        return "shared"
    if request != "auto":
        raise ValueError("GSWARP_FORGE_FORWARD must be auto, device, shared or pixel")
    if shared_ok and _is_5090(arch, caps):
        key = _workload_key(workload)
        if not with_depth and key in _dense_rgb_5090:
            return "shared"
        if key in (_shared_cuda_5090 if arch == ti.cuda else _shared_vulkan_5090):
            return "shared"
        if arch == ti.cuda and key == (4096, 4096, 8):
            return "pixel"
    return original


def _raster_selection(workload, *, backward_only=False, with_depth=True):
    global _last_selection, _last_forward
    arch = active_arch()
    mode = os.environ.get("GSWARP_FORGE_RASTER", "auto")
    generation = ti.lang.impl.runtime_generation()
    caps = None
    if arch == ti.vulkan:
        caps = _vulkan_raster_caps(generation)
    elif arch == ti.cuda and workload is not None:
        caps = _cuda_raster_caps(generation)
    route = select_raster(mode, arch, caps, workload, with_depth=with_depth)
    request = os.environ.get("GSWARP_FORGE_FORWARD", "auto")
    forward = select_forward(request, mode, route, arch, caps, workload, with_depth=with_depth)
    if workload is not None:
        source = "override" if mode != "auto" else "device_default"
        if mode == "auto" and route != select_raster(mode, arch, caps):
            source = "measured_workload"
        _last_selection = generation, mode, workload, route, source, with_depth
        if not backward_only:
            _last_forward = generation, workload, forward
    return forward, route


def raster_route(workload=None):
    return _raster_selection(workload)[1]


def last_raster_selection():
    if _last_selection is None or _last_selection[0] != ti.lang.impl.runtime_generation():
        return None
    generation, mode, workload, route, source, with_depth = _last_selection
    tiles, points, pairs = workload
    result = dict(mode=mode, tiles=tiles, gaussians=points, pairs=pairs, route=route, source=source,
                  workload_class=_workload_key(workload), with_depth=with_depth)
    if _last_forward is not None and _last_forward[0] == generation:
        _, inputs, forward = _last_forward
        result["forward"] = forward
        result["forward_workload"] = dict(tiles=inputs[0], gaussians=inputs[1], pairs=inputs[2])
    return result


def raster_kernels(workload=None, *, last_workload=False, backward_only=False, with_depth=None,
                   image_grads=(True, True, True)):
    generation = ti.lang.impl.runtime_generation()
    if (last_workload and _last_selection is not None and _last_forward is not None
            and _last_selection[0] == _last_forward[0] == generation):
        forward, route = _last_forward[2], _last_selection[3]
        if with_depth is None:
            with_depth = _last_selection[5]
    else:
        if with_depth is None:
            with_depth = True
        forward, route = _raster_selection(workload, backward_only=backward_only, with_depth=with_depth)
    primal, adjoint = render, pixel_adjoint(None, image_grads)
    if forward == "shared":
        from . import tiles_shared
        primal = tiles_shared.render
    elif forward == "warp32":
        from . import tiles_warp32
        primal = tiles_warp32.render
    if route in ("subgroup", "warp32_subgroup", "subgroup_vote"):
        from . import tiles_subgroup
        caps = _vulkan_raster_caps(generation) if active_arch() == ti.vulkan else {}
        shuffle = bool(caps) and select_subgroup_sum(
            os.environ.get("GSWARP_FORGE_SUBGROUP_SUM", "auto"), caps,
        ) == "shuffle"
        adjoint = tiles_subgroup.subgroup_adjoint(
            with_depth, image_grads, sparse_writes=route == "subgroup_vote", shuffle=shuffle,
        )
    elif route == "warp32":
        from . import tiles_warp32
        adjoint = tiles_warp32.warp32_adjoint(image_grads)
    return primal, adjoint
