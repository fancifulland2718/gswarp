"""Group gradients for each Gaussian across neighboring pixels of the same tile."""

from .geometry import array, indices, pairs, points, scalars, vec2, vec3
from .runtime import ti
from .tiles import adjoint_terms, image_indices, pixels, sample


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
            x, y = 16 * (tile % nx) + slot % 16, 16 * (tile // nx) + slot // 16
            start = ranges_in[tile][0]
            end, trans, behind = start, 1.0, 0.0
            grad_rgb, grad_z, grad_a = vec3(0), 0.0, 0.0
            if y < h and x < w:
                end, trans = last[y, x], transmittance[0, y, x]
                grad_rgb = vec3(gc[0, y, x], gc[1, y, x], gc[2, y, x])
                grad_z = gz[0, y, x] if depth_enabled else 0.0
                grad_a = ga[0, y, x]
                behind = vec3(bg[0], bg[1], bg[2]).dot(grad_rgb)
            group_end = ti.simt.subgroup.reduce_max(end)
            for j in range(group_end - start):
                k = group_end - 1 - j
                i = ids[k]
                delta, q = xy[i] - vec2(x, y), conic[i]
                g, a = sample(delta, q, opacity[i])
                valid = k < end and a >= 1 / 255
                if ti.simt.subgroup.reduce_max(ti.cast(valid, ti.i32)):
                    center, dq, op, drgb, dz = vec2(0), vec3(0), 0.0, vec3(0), 0.0
                    if valid:
                        trans /= 1 - a
                        local = grad_rgb.dot(rgb[i]) + grad_z * z[i] + grad_a
                        da = trans * (local - behind)
                        behind = a * local + (1 - a) * behind
                        center, dq, op, drgb, dz = adjoint_terms(
                            a, g, trans, da, grad_rgb, grad_z, delta, q, w, h, opacity[i]
                        )
                    for axis in ti.static(range(2)):
                        center[axis] = ti.simt.subgroup.reduce_add(center[axis])
                    for axis in ti.static(range(3)):
                        dq[axis] = ti.simt.subgroup.reduce_add(dq[axis])
                        drgb[axis] = ti.simt.subgroup.reduce_add(drgb[axis])
                    op = ti.simt.subgroup.reduce_add(op)
                    dz = ti.simt.subgroup.reduce_add(dz)
                    if ti.simt.subgroup.elect():
                        g_xy[i] += center
                        g_conic[i] += dq
                        g_opacity[i] += op
                        g_rgb[i] += drgb
                        g_z[i] += dz
            tile += groups
