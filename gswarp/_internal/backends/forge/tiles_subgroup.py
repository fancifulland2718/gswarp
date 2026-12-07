"""Group gradients for each Gaussian across neighboring pixels of the same tile."""

from functools import lru_cache

from .geometry import array, indices, pairs, points, scalars, vec2, vec3
from .runtime import ti
from .tiles import adjoint_terms, depth_feature, depth_feature_grad, image_adjoints, image_indices, pixels, sample


@ti.func
def group_max(value):
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        for level in ti.static(range(5)):
            other = ti.simt.warp.shfl_xor_i32(ti.u32(0xffffffff), value, 1 << level)
            value = ti.max(value, other)
    else:
        value = ti.simt.subgroup.reduce_max(value)
    return value


@ti.func
def group_sum(value, shuffle: ti.template()):
    # Only the elected lane consumes the sum.
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        for level in ti.static(range(5)):
            value += ti.simt.warp.shfl_down_f32(ti.u32(0xffffffff), value, 1 << level)
    elif ti.static(shuffle):
        lane = ti.simt.subgroup.invocation_id()
        for level in ti.static(range(5)):
            other = ti.simt.subgroup.shuffle_down(value, 1 << level)
            if lane + (1 << level) < 32:
                value += other
    else:
        value = ti.simt.subgroup.reduce_add(value)
    return value


@ti.func
def group_any(valid):
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        return ti.simt.warp.any_nonzero(ti.u32(0xffffffff), ti.cast(valid, ti.i32))
    else:
        return ti.simt.subgroup.reduce_max(ti.cast(valid, ti.i32))


@ti.func
def group_leader(slot):
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        return slot % 32 == 0
    else:
        return ti.simt.subgroup.elect()


@lru_cache(maxsize=32)
def subgroup_adjoint(with_depth, image_grads=(True, True, True), *, sparse_writes=False, shuffle=False):
    with_depth = with_depth and image_grads[1]

    @ti.kernel
    def backward(
        ranges_in: array(ti.math.ivec2, ndim=1), ids: indices, xy: pairs, conic: points,
        opacity: scalars, rgb: points, z: scalars, bg: scalars, depth_enabled: ti.i32,
        transmittance: pixels, last: image_indices, gc: pixels, gz: pixels, ga: pixels,
        g_xy: pairs, g_conic: points, g_opacity: scalars, g_rgb: points, g_z: scalars,
    ):
        h, w = last.shape[0], last.shape[1]
        nx, ny = (w + 15) // 16, (h + 15) // 16
        groups = ti.min(nx * ny, 32768)
        ti.loop_config(block_dim=256)
        for t in range(groups * 256):
            tile, slot = t // 256, t % 256
            while tile < nx * ny:
                # Compact pixel neighborhoods shorten the longest contributor
                # list within a group. This remains a bijection of the tile for
                # other subgroup widths; only reduction routing depends on caps.
                lane, patch = slot % 32, slot // 32
                x = 16 * (tile % nx) + (patch % 2) * 8 + lane % 8
                y = 16 * (tile // nx) + (patch // 2) * 4 + lane // 8
                start = ranges_in[tile][0]
                end, trans, behind = start, 1.0, 0.0
                grad_rgb, grad_z, grad_a = vec3(0), 0.0, 0.0
                if y < h and x < w:
                    end, trans = last[y, x], transmittance[0, y, x]
                    grad_rgb, grad_z, grad_a = image_adjoints(
                        gc, gz, ga, y, x, depth_enabled if ti.static(with_depth) else 0, image_grads
                    )
                    behind = vec3(bg[0], bg[1], bg[2]).dot(grad_rgb)
                group_end = group_max(end)
                for j in range(group_end - start):
                    k = group_end - 1 - j
                    i = ids[k]
                    delta, q = xy[i] - vec2(x, y), conic[i]
                    g, a = sample(delta, q, opacity[i])
                    valid = k < end and a >= 1 / 255
                    hits = 0
                    if ti.static(sparse_writes):
                        hits = ti.simt.subgroup.reduce_add(ti.cast(valid, ti.i32))
                    else:
                        hits = group_any(valid)
                    if hits:
                        center, dq, op, drgb, dz = vec2(0), vec3(0), 0.0, vec3(0), 0.0
                        if valid:
                            trans /= 1 - a
                            local = grad_rgb.dot(rgb[i])
                            point_grad_z = 0.0
                            if ti.static(with_depth):
                                value = depth_feature(z[i], depth_enabled)
                                local += grad_z * value
                                point_grad_z = depth_feature_grad(value, depth_enabled, grad_z)
                            local += grad_a
                            da = trans * (local - behind)
                            behind = a * local + (1 - a) * behind
                            center, dq, op, drgb, dz = adjoint_terms(
                                a, g, trans, da, grad_rgb, point_grad_z, delta, q, w, h, opacity[i]
                            )
                        write = valid
                        if ti.static(not sparse_writes) or hits > 4:
                            for axis in ti.static(range(2)):
                                center[axis] = group_sum(center[axis], shuffle)
                            for axis in ti.static(range(3)):
                                dq[axis] = group_sum(dq[axis], shuffle)
                                drgb[axis] = group_sum(drgb[axis], shuffle)
                            op = group_sum(op, shuffle)
                            if ti.static(with_depth):
                                dz = group_sum(dz, shuffle)
                            write = group_leader(slot)
                        if write:
                            g_xy[i] += center
                            g_conic[i] += dq
                            g_opacity[i] += op
                            g_rgb[i] += drgb
                            if ti.static(with_depth):
                                g_z[i] += dz
                tile += groups

    return backward


backward = subgroup_adjoint(True)
backward_no_depth = subgroup_adjoint(False)
