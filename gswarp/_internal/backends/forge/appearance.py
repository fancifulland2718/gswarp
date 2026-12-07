"""SH adjoints and shared-parameter bindings for standard rasterization."""

from functools import lru_cache

from .appearance_forward import (
    clamp_and_mask, coefficients, evaluate, evaluate_masked, evaluate_split,
    evaluate_split_masked, harmonic, rgb_masks,
)
from .geometry import points, scalars, vec3
from .runtime import ti


evaluate_split._split_sh_inputs = True
evaluate_split_masked._split_sh_inputs = True


@ti.func
def normalized_adjoint(vector, grad):
    squared = vector.dot(vector)
    return (squared * grad - vector * vector.dot(grad)) / ti.sqrt(ti.max(squared**3, 1e-20))


@ti.func
def sh_adjoint(means: ti.template(), camera: ti.template(), sh: ti.template(), count, raw: ti.template(),
               g_rgb: ti.template(), g_sh: ti.template(), g_dc: ti.template(), g_mean: ti.template(),
               packed: ti.template(), precleared: ti.template(), write_sh: ti.template(),
               write_position: ti.template(), split: ti.template()):
    for i in range(means.shape[0]):
        grad = vec3(0)
        if ti.static(packed):
            mask = ti.i32(raw[i])
            for channel in ti.static(range(3)):
                grad[channel] = ti.select((mask & (1 << channel)) != 0, g_rgb[i][channel], 0.0)
        else:
            grad = ti.select(raw[i] >= 0, g_rgb[i], 0.0)
        if ti.static(precleared):
            if not grad.any():
                continue
        d = means[i] - vec3(camera[0], camera[1], camera[2])
        inv_length = 1 / ti.sqrt(ti.max(d.dot(d), 1e-20))
        original = d
        d *= inv_length
        gd = vec3(0)
        if ti.static(split and write_sh):
            g_dc[i] = grad * 0.2820947918
        for k in range(ti.static(int(split)), count):
            h = harmonic(k, d)
            if ti.static(write_sh):
                g_sh[i, k - ti.static(int(split))] = grad * h[0]
            if ti.static(write_position):
                gd += h.yzw * grad.dot(sh[i, k - ti.static(int(split))])
        if ti.static(write_position):
            g_mean[i] += normalized_adjoint(original, gd)


@lru_cache(maxsize=16)
def backward_kernel(packed, precleared, write_sh=True, write_position=True):
    saved_rgb = rgb_masks if packed else points

    @ti.kernel
    def backward(
        means: points,
        camera: scalars,
        sh: coefficients,
        count: ti.i32,
        raw: saved_rgb,
        g_rgb: points,
        g_sh: coefficients,
        g_mean: points,
    ):
        sh_adjoint(means, camera, sh, count, raw, g_rgb, g_sh, g_mean, g_mean,
                   packed, precleared, write_sh, write_position, False)

    return backward


backward = backward_kernel(False, False)
backward_masked = backward_kernel(True, False)


@lru_cache(maxsize=16)
def split_backward_kernel(packed, precleared, write_sh, write_position):
    saved_rgb = rgb_masks if packed else points

    @ti.kernel
    def backward(means: points, camera: scalars, sh: coefficients, count: ti.i32, raw: saved_rgb,
                 g_rgb: points, g_dc: points, g_sh: coefficients, g_mean: points):
        sh_adjoint(means, camera, sh, count, raw, g_rgb, g_sh, g_dc, g_mean,
                   packed, precleared, write_sh, write_position, True)

    backward._split_sh_inputs = True
    return backward
