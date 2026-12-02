"""Gaussian-to-tile expansion and per-pixel front-to-back compositing."""

from .coverage import accepts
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


@ti.kernel
def emit(rect: array(ti.math.ivec4, ndim=1), ends: longs, z: scalars, xy: pairs,
         conic: points, opacity: scalars, mode: ti.i32, nx: ti.i32, order: indices,
         ordered: ti.template(), packed: ti.template(), keys: longs, ids: indices):
    for j in range(rect.shape[0]):
        i = j
        if ti.static(ordered):
            i = order[j]
        r = rect[i]
        pos = ti.i64(0)
        if j > 0:
            pos = ends[j - 1]
        threshold = 2 * ti.log(ti.max(255 * opacity[i], 1.0))
        for y in range(r.y, r.w):
            for x in range(r.x, r.z):
                if accepts(xy[i], conic[i], threshold, r, x, y, mode):
                    tile = y * nx + x
                    if ti.static(packed):
                        keys[pos] = pair_key(tile, z[i])
                    else:
                        keys[pos] = tile
                    ids[pos] = i
                    pos += 1


@ti.kernel
def pack_keys(keys: longs, ids: indices, depths: scalars):
    for i in keys:
        keys[i] = pair_key(keys[i], depths[ids[i]])


@ti.kernel
def gather_ids(ids: indices, order: longs, out: indices):
    for i in order:
        out[i] = ids[order[i]]


@ti.kernel
def ranges(sorted_keys: longs, packed: ti.template(), ranges_out: array(ti.math.ivec2, ndim=1)):
    for k in range(sorted_keys.shape[0]):
        shift = ti.static(32 if packed else 0)
        tile = sorted_keys[k] >> shift
        if k == 0 or sorted_keys[ti.max(k - 1, 0)] >> shift != tile:
            ranges_out[tile][0] = k
        if k + 1 == sorted_keys.shape[0] or sorted_keys[ti.min(k + 1, sorted_keys.shape[0] - 1)] >> shift != tile:
            ranges_out[tile][1] = k + 1


@ti.func
def sample(delta, conic, opacity):
    dx, dy = delta
    a, b, c = conic
    power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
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
):
    for y, x in last:
        nx = (last.shape[1] + 15) // 16
        interval = ranges_in[(y // 16) * nx + x // 16]
        trans, weight, depth_sum, rgb_sum = 1.0, 0.0, 0.0, vec3(0)
        end = interval.x
        for k in range(interval.x, interval.y):
            i = ids[k]
            _, a = sample(xy[i] - vec2(x, y), conic[i], opacity[i])
            if a >= 1 / 255:
                next_trans = trans * (1 - a)
                if next_trans < 1e-4:
                    break
                rgb_sum += (a * trans) * rgb[i]
                weight += a * trans
                if depth_enabled:
                    depth_sum += (a * trans) * z[i]
                trans = next_trans
                end = k + 1
        for channel in ti.static(range(3)):
            color[channel, y, x] = rgb_sum[channel] + trans * bg[channel]
        depth[0, y, x], alpha[0, y, x], last[y, x] = depth_sum, weight, end
        transmittance[0, y, x] = trans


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
    for y, x in last:
        h, w = last.shape[0], last.shape[1]
        start = ranges_in[(y // 16) * ((w + 15) // 16) + x // 16].x
        end = last[y, x]
        trans = transmittance[0, y, x]
        grad_rgb = vec3(gc[0, y, x], gc[1, y, x], gc[2, y, x])
        grad_z = gz[0, y, x] if depth_enabled else 0.0
        # Accumulated loss sensitivity of the sub-composite behind this splat.
        behind = vec3(bg[0], bg[1], bg[2]).dot(grad_rgb)
        for j in range(end - start):
            i = ids[end - 1 - j]
            delta = xy[i] - vec2(x, y)
            g, a = sample(delta, conic[i], opacity[i])
            if a >= 1 / 255:
                trans /= 1 - a
                local = grad_rgb.dot(rgb[i]) + grad_z * z[i] + ga[0, y, x]
                d_alpha = trans * (local - behind)
                behind = a * local + (1 - a) * behind
                g_rgb[i] += trans * a * grad_rgb
                g_z[i] += trans * a * grad_z
                g_opacity[i] += g * d_alpha
                d_power = opacity[i] * g * d_alpha
                dx, dy = delta
                q = conic[i]
                g_xy[i] += (
                    -0.5 * d_power * vec2(w * (q.x * dx + q.y * dy), h * (q.y * dx + q.z * dy))
                )
                g_conic[i] += -0.5 * d_power * vec3(dx * dx, dx * dy, dy * dy)
