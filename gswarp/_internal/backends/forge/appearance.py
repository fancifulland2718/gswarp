"""Real SH through degree three; basis value followed by Cartesian derivatives."""

from functools import lru_cache

from .geometry import array, points, scalars, vec3, vec4
from .runtime import ti


@ti.func
def harmonic(k, d):
    x, y, z = d
    xx, yy, zz = x * x, y * y, z * z
    value = vec4(0.2820947918, 0, 0, 0)
    if k == 1:
        value = -0.4886025119 * vec4(y, 0, 1, 0)
    elif k == 2:
        value = 0.4886025119 * vec4(z, 0, 0, 1)
    elif k == 3:
        value = -0.4886025119 * vec4(x, 1, 0, 0)
    elif k == 4:
        value = 1.0925484306 * vec4(x * y, y, x, 0)
    elif k == 5:
        value = -1.0925484306 * vec4(y * z, 0, z, y)
    elif k == 6:
        value = 0.3153915653 * vec4(2 * zz - xx - yy, -2 * x, -2 * y, 4 * z)
    elif k == 7:
        value = -1.0925484306 * vec4(x * z, z, 0, x)
    elif k == 8:
        value = 0.5462742153 * vec4(xx - yy, 2 * x, -2 * y, 0)
    elif k == 9:
        value = -0.5900435899 * vec4(y * (3 * xx - yy), 6 * x * y, 3 * (xx - yy), 0)
    elif k == 10:
        value = 2.8906114426 * vec4(x * y * z, y * z, x * z, x * y)
    elif k == 11:
        value = -0.4570457995 * vec4(
            y * (4 * zz - xx - yy), -2 * x * y, 4 * zz - xx - 3 * yy, 8 * y * z
        )
    elif k == 12:
        value = 0.3731763326 * vec4(
            z * (2 * zz - 3 * xx - 3 * yy), -6 * x * z, -6 * y * z, 6 * zz - 3 * xx - 3 * yy
        )
    elif k == 13:
        value = -0.4570457995 * vec4(
            x * (4 * zz - xx - yy), 4 * zz - 3 * xx - yy, -2 * x * y, 8 * x * z
        )
    elif k == 14:
        value = 1.4453057213 * vec4(z * (xx - yy), 2 * x * z, -2 * y * z, xx - yy)
    elif k == 15:
        value = -0.5900435899 * vec4(x * (xx - 3 * yy), 3 * (xx - yy), -6 * x * y, 0)
    return value


coefficients = array(vec3, ndim=2)


@ti.func
def evaluate_color(i, position, camera: ti.template(), sh: ti.template(), count):
    d = position - vec3(camera[0], camera[1], camera[2])
    d /= ti.sqrt(ti.max(d.dot(d), 1e-20))
    rgb = vec3(0.5)
    for k in range(count):
        rgb += harmonic(k, d)[0] * sh[i, k]
    return rgb


@ti.kernel
def evaluate(means: points, camera: scalars, sh: coefficients, count: ti.i32, raw: points):
    for i in range(raw.shape[0]):
        raw[i] = evaluate_color(i, means[i], camera, sh, count)


rgb_masks = array(ti.u8, ndim=1)


@ti.func
def clamp_and_mask(rgb):
    mask = 0
    for channel in ti.static(range(3)):
        mask |= ti.i32(rgb[channel] >= 0.0) << channel
    # Torch CUDA clamp_min(0) maps negative numbers and -0 to +0 and preserves NaN bits.
    bits = ti.bit_cast(rgb, ti.u32)
    negative = (bits >= ti.u32(0x80000000)) & (bits <= ti.u32(0xff800000))
    return ti.bit_cast(ti.select(negative, ti.u32(0), bits), ti.f32), ti.u8(mask)


@ti.kernel
def evaluate_masked(means: points, camera: scalars, sh: coefficients, count: ti.i32,
                    features: points, masks: rgb_masks):
    for i in range(features.shape[0]):
        rgb = evaluate_color(i, means[i], camera, sh, count)
        features[i], masks[i] = clamp_and_mask(rgb)


@ti.func
def evaluate_split_color(i, position, camera: ti.template(), dc: ti.template(), rest: ti.template(), count):
    d = position - vec3(camera[0], camera[1], camera[2])
    d /= ti.sqrt(ti.max(d.dot(d), 1e-20))
    rgb = vec3(0.5) + 0.2820947918 * dc[i]
    for k in range(1, count):
        rgb += harmonic(k, d)[0] * rest[i, k - 1]
    return rgb


@ti.kernel
def evaluate_split(means: points, camera: scalars, dc: points, sh: coefficients, count: ti.i32, raw: points):
    for i in range(raw.shape[0]):
        raw[i] = evaluate_split_color(i, means[i], camera, dc, sh, count)


@ti.kernel
def evaluate_split_masked(means: points, camera: scalars, dc: points, sh: coefficients, count: ti.i32,
                          features: points, masks: rgb_masks):
    for i in range(features.shape[0]):
        rgb = evaluate_split_color(i, means[i], camera, dc, sh, count)
        features[i], masks[i] = clamp_and_mask(rgb)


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
