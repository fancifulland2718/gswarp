"""CUDA specialization of the ordered pixel traversal using 32-lane collectives."""

from functools import lru_cache

from .geometry import array, indices, pairs, points, scalars, vec2, vec3
from .runtime import ti
from .tiles import accumulate_adjoint, depth_feature, depth_feature_grad, image_adjoints, image_indices, pixels, record_flow, sample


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
                            record_flow(
                                success,
                                top_k,
                                h * w,
                                pixel,
                                point,
                                contribution,
                                xy[point] - vec2(x, y),
                                contributors,
                                weights,
                                offsets,
                            )
                            success += 1
                        rgb_sum += contribution * rgb[point]
                        weight += contribution
                        if depth_enabled:
                            depth_sum += contribution * depth_feature(z[point], depth_enabled)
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


@lru_cache(maxsize=8)
def warp32_adjoint(image_grads=(True, True, True)):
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
                grad_rgb, grad_z, grad_a = image_adjoints(gc, gz, ga, y, x, depth_enabled, image_grads)
                behind = vec3(bg[0], bg[1], bg[2]).dot(grad_rgb)
                for chunk in range((end - start + 31) // 32):
                    k = end - 1 - chunk * 32 - lane
                    i, a, g, local = 0, 0.0, 0.0, 0.0
                    value = 0.0
                    delta, q = vec2(0), vec3(0)
                    if k >= start:
                        i = ids[k]
                        delta = xy[i] - vec2(x, y)
                        q = conic[i]
                        g, a = sample(delta, q, opacity[i])
                        if a >= 1 / 255:
                            if ti.static(image_grads[1]):
                                value = depth_feature(z[i], depth_enabled)
                            local = grad_rgb.dot(rgb[i]) + grad_z * value + grad_a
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
                        accumulate_adjoint(
                            i,
                            a,
                            g,
                            before,
                            d_alpha,
                            grad_rgb,
                            depth_feature_grad(value, depth_enabled, grad_z),
                            delta,
                            q,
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
                    trans = ti.simt.warp.shfl_sync_f32(ti.u32(0xFFFFFFFF), before, 31)
                    behind = ti.simt.warp.shfl_sync_f32(ti.u32(0xFFFFFFFF), suffix, 31)
                pixel += stride

    return backward


backward = warp32_adjoint()
