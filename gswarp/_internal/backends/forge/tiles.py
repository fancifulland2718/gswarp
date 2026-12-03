"""Gaussian-to-tile expansion and per-pixel front-to-back compositing."""

from .coverage import band_interval, intersects, uses_bands
from .geometry import array, indices, pairs, points, scalars, vec2, vec3
from .runtime import ti

longs = array(ti.i64, ndim=1)
pixels = array(ti.f32, ndim=3)
image_indices = array(ti.i32, ndim=2)


@ti.kernel
def depth_payload(z: scalars, counts: indices, depths: indices, payload: longs):
    for i in counts:
        depths[i] = ti.bit_cast(z[i], ti.i32)
        payload[i] = (ti.cast(counts[i], ti.i64) << 32) | i


@ti.kernel
def unpack_payload(payload: longs, order: longs, points_out: indices, counts_out: indices):
    for i in order:
        value = payload[order[i]]
        points_out[i], counts_out[i] = ti.cast(value, ti.i32), ti.cast(value >> 32, ti.i32)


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


@ti.kernel
def emit(
    rect: array(ti.math.ivec4, ndim=1),
    ends: longs,
    z: scalars,
    xy: pairs,
    conic: points,
    opacity: scalars,
    mode: ti.i32,
    nx: ti.i32,
    order: indices,
    ordered: ti.template(),
    packed: ti.template(),
    keys: array(ndim=1),
    ids: indices,
):
    for j in range(rect.shape[0]):
        i = j
        if ti.static(ordered):
            i = order[j]
        r = rect[i]
        pos = ti.i64(0)
        if j > 0:
            pos = ends[j - 1]
        threshold = 2 * ti.log(ti.max(255 * opacity[i], 1.0))
        sx, sy = r.z - r.x, r.w - r.y
        area = sx * sy
        if uses_bands(area, mode):
            across = sy <= sx
            point = xy[i] if across else xy[i].yx
            q = conic[i] if across else conic[i].zyx
            u0, u1, v0, v1 = r.x, r.z, r.y, r.w
            if not across:
                u0, u1, v0, v1 = r.y, r.w, r.x, r.z
            for v in range(v0, v1):
                span = band_interval(point, q, threshold, v, u0, u1)
                for u in range(span.x, span.y):
                    tile = v * nx + u if across else u * nx + v
                    emit_pair(pos, i, tile, z[i], packed, keys, ids)
                    pos += 1
        else:
            for y in range(r.y, r.w):
                for x in range(r.x, r.z):
                    if (
                        area <= 1
                        or mode == 0
                        or intersects(xy[i], conic[i], threshold, ti.Vector([x, y]))
                    ):
                        emit_pair(pos, i, y * nx + x, z[i], packed, keys, ids)
                        pos += 1


@ti.kernel
def pack_keys(keys: longs, ids: indices, depths: scalars):
    for i in keys:
        keys[i] = pair_key(keys[i], depths[ids[i]])


@ti.func
def gather_ids(ids: ti.template(), order: ti.template(), index):
    return ids[order[index]]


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
        shift = ti.static(32 if packed else 0)
        tile = sorted_keys[k] >> shift
        if k == 0 or sorted_keys[ti.max(k - 1, 0)] >> shift != tile:
            ranges_out[tile][0] = k
        if (
            k + 1 == sorted_keys.shape[0]
            or sorted_keys[ti.min(k + 1, sorted_keys.shape[0] - 1)] >> shift != tile
        ):
            ranges_out[tile][1] = k + 1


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


@ti.kernel
def render(
    ranges_in: array(ti.math.ivec2, ndim=1),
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
    h, w = last.shape[0], last.shape[1]
    # Cap the lane launch size; even a single 8192² image has 2³¹ pixel lanes.
    stride = ti.min(h * w, 32768)
    ti.loop_config(block_dim=128)
    for thread in range(stride * 32):
        pixel, lane = thread // 32, thread % 32
        while pixel < h * w:
            y, x = pixel // w, pixel % w
            interval = ranges_in[(y // 16) * ((w + 15) // 16) + x // 16]
            trans, weight, depth_sum, rgb_sum = 1.0, 0.0, 0.0, vec3(0)
            success, end = 0, interval.x
            stopped = False
            for batch in range((interval.y - interval.x + 31) // 32):
                base = interval.x + 32 * batch
                k = base + lane
                i, a = 0, 0.0
                if k < interval.y:
                    i = ids[k]
                    _, a = sample(xy[i] - vec2(x, y), conic[i], opacity[i])
                mask = ti.u32(ti.simt.warp.ballot(ti.i32(a >= 1 / 255)))
                while mask != 0:
                    lowest = mask & (ti.u32(0) - mask)
                    # A one-hot uint32 is exactly representable as f32. Its exponent is the lane.
                    source = (ti.bit_cast(ti.cast(lowest, ti.f32), ti.i32) >> 23) - 127
                    alpha_i = ti.simt.warp.shfl_sync_f32(ti.u32(0xFFFFFFFF), a, source)
                    point = ti.simt.warp.shfl_sync_i32(ti.u32(0xFFFFFFFF), i, source)
                    next_trans = trans * (1 - alpha_i)
                    if next_trans < 1e-4:
                        stopped = True
                        break
                    contribution = alpha_i * trans
                    if lane == 0:
                        if ti.static(write_flow):
                            if success < top_k:
                                plane = h * w
                                slot = success * plane + pixel
                                contributors[slot], weights[slot] = point, contribution
                                offsets[slot] = xy[point].x - x
                                offsets[top_k * plane + slot] = xy[point].y - y
                            success += 1
                        rgb_sum += contribution * rgb[point]
                        weight += contribution
                        if depth_enabled:
                            depth_sum += contribution * z[point]
                        end = base + source + 1
                    trans = next_trans
                    mask ^= lowest
                if stopped:
                    break
            if lane == 0:
                for channel in ti.static(range(3)):
                    color[channel, y, x] = rgb_sum[channel] + trans * bg[channel]
                depth[0, y, x], alpha[0, y, x], last[y, x] = depth_sum, weight, end
                transmittance[0, y, x] = trans
            pixel += stride


@ti.kernel
def backward(
    ranges_in: array(ti.math.ivec2, ndim=1),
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
    # A warp scans a consecutive group of contributors for one pixel. Prefixes
    # compose the affine recurrence behind' = (1 - a) * behind + a * local.
    h, w = last.shape[0], last.shape[1]
    # Cap the lane launch size; even a single 8192² image has 2³¹ pixel lanes.
    stride = ti.min(h * w, 32768)
    ti.loop_config(block_dim=128)
    for thread in range(stride * 32):
        pixel, lane = thread // 32, thread % 32
        while pixel < h * w:
            y, x = pixel // w, pixel % w
            start = ranges_in[(y // 16) * ((w + 15) // 16) + x // 16].x
            end = last[y, x]
            trans = transmittance[0, y, x]
            grad_rgb = vec3(gc[0, y, x], gc[1, y, x], gc[2, y, x])
            grad_z = gz[0, y, x] if depth_enabled else 0.0
            behind = vec3(bg[0], bg[1], bg[2]).dot(grad_rgb)
            for chunk in range((end - start + 31) // 32):
                k = end - 1 - chunk * 32 - lane
                i, a, g, local = 0, 0.0, 0.0, 0.0
                delta, q = vec2(0), vec3(0)
                if k >= start:
                    i = ids[k]
                    delta = xy[i] - vec2(x, y)
                    q = conic[i]
                    g, a = sample(delta, q, opacity[i])
                    if a >= 1 / 255:
                        local = grad_rgb.dot(rgb[i]) + grad_z * z[i] + ga[0, y, x]
                    else:
                        a = 0.0
                product, bias = 1.0 - a, a * local
                for level in ti.static(range(5)):
                    offset = 1 << level
                    prev_p = ti.simt.warp.shfl_up_f32(ti.u32(0xFFFFFFFF), product, offset)
                    prev_b = ti.simt.warp.shfl_up_f32(ti.u32(0xFFFFFFFF), bias, offset)
                    if lane >= offset:
                        bias += product * prev_b
                        product *= prev_p
                suffix = product * behind + bias
                previous = ti.simt.warp.shfl_up_f32(ti.u32(0xFFFFFFFF), suffix, 1)
                if lane == 0:
                    previous = behind
                before = trans / product
                if a >= 1 / 255:
                    d_alpha = before * (local - previous)
                    g_rgb[i] += before * a * grad_rgb
                    g_z[i] += before * a * grad_z
                    g_opacity[i] += g * d_alpha
                    d_power = opacity[i] * g * d_alpha
                    dx, dy = delta
                    g_xy[i] += (
                        -0.5 * d_power * vec2(w * (q.x * dx + q.y * dy), h * (q.y * dx + q.z * dy))
                    )
                    g_conic[i] += -0.5 * d_power * vec3(dx * dx, dx * dy, dy * dy)
                trans = ti.simt.warp.shfl_sync_f32(ti.u32(0xFFFFFFFF), before, 31)
                behind = ti.simt.warp.shfl_sync_f32(ti.u32(0xFFFFFFFF), suffix, 31)
            pixel += stride
