"""Cooperatively load one ordered candidate list for a 16 by 16 pixel tile."""

from .geometry import array, indices, pairs, points, scalars, vec2, vec3
from .runtime import ti
from .tiles import depth_feature, image_indices, pixels, record_flow, sample


@ti.kernel
def render(
    ranges_in: array(ti.math.ivec2, ndim=1), ids: indices, xy: pairs, conic: points,
    opacity: scalars, rgb: points, z: scalars, bg: scalars, depth_enabled: ti.i32,
    color: pixels, depth: pixels, alpha: pixels, last: image_indices, transmittance: pixels,
    top_k: ti.i32, write_flow: ti.template(), contributors: indices, weights: scalars, offsets: scalars,
):
    h, w = last.shape[0], last.shape[1]
    nx, ny = (w + 15) // 16, (h + 15) // 16
    groups = ti.min(nx * ny, 32768)
    ti.loop_config(block_dim=256)
    for thread in range(groups * 256):
        payload = ti.simt.block.SharedArray((10, 256), ti.f32)
        tile, lane = thread // 256, thread % 256
        while tile < nx * ny:
            x, y = 16 * (tile % nx) + lane % 16, 16 * (tile // nx) + lane // 16
            inside = x < w and y < h
            interval = ranges_in[tile]
            trans, weight, depth_sum, rgb_sum = 1.0, 0.0, 0.0, vec3(0)
            end, success, done = interval.x, 0, not inside
            length = interval.y - interval.x
            for batch in range(length // 256 + ti.cast(length % 256 != 0, ti.i32)):
                base = interval.x + batch * 256
                count = ti.min(256, interval.y - base)
                # Even finished and edge lanes take part in loading and both barriers.
                if lane < count:
                    i = ids[base + lane]
                    for axis in ti.static(range(2)):
                        payload[axis, lane] = xy[i][axis]
                    for axis in ti.static(range(3)):
                        payload[axis + 2, lane] = conic[i][axis]
                        payload[axis + 6, lane] = rgb[i][axis]
                    payload[5, lane] = opacity[i]
                    if depth_enabled:
                        payload[9, lane] = depth_feature(z[i], depth_enabled)
                ti.simt.block.sync()
                if not done:
                    for j in range(count):
                        delta = vec2(payload[0, j], payload[1, j]) - vec2(x, y)
                        shape = vec3(payload[2, j], payload[3, j], payload[4, j])
                        _, a = sample(delta, shape, payload[5, j])
                        if a >= 1 / 255:
                            next_trans = trans * (1 - a)
                            if next_trans < 1e-4:
                                done = True
                                break
                            contribution = a * trans
                            if ti.static(write_flow):
                                record_flow(success, top_k, h * w, y * w + x, ids[base + j],
                                            contribution, delta, contributors, weights, offsets)
                                success += 1
                            rgb_sum += contribution * vec3(payload[6, j], payload[7, j], payload[8, j])
                            if depth_enabled:
                                depth_sum += contribution * payload[9, j]
                            weight += contribution
                            trans, end = next_trans, base + j + 1
                ti.simt.block.sync()
            if inside:
                for channel in ti.static(range(3)):
                    color[channel, y, x] = rgb_sum[channel] + trans * bg[channel]
                depth[0, y, x], alpha[0, y, x], last[y, x] = depth_sum, weight, end
                transmittance[0, y, x] = trans
            tile += groups
