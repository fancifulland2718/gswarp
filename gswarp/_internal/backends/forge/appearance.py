"""Real SH through degree three; basis value followed by Cartesian derivatives."""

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


@ti.kernel
def evaluate(means: points, camera: scalars, sh: coefficients, count: ti.i32, raw: points):
    for i in range(raw.shape[0]):
        d = means[i] - vec3(camera[0], camera[1], camera[2])
        d /= ti.sqrt(ti.max(d.dot(d), 1e-20))
        rgb = vec3(0.5)
        for k in range(count):
            rgb += harmonic(k, d)[0] * sh[i, k]
        raw[i] = rgb


@ti.func
def normalized_adjoint(vector, grad):
    squared = vector.dot(vector)
    return (squared * grad - vector * vector.dot(grad)) / ti.sqrt(ti.max(squared**3, 1e-20))


@ti.kernel
def backward(
    means: points,
    camera: scalars,
    sh: coefficients,
    count: ti.i32,
    raw: points,
    g_rgb: points,
    g_sh: coefficients,
    g_mean: points,
):
    for i in range(means.shape[0]):
        d = means[i] - vec3(camera[0], camera[1], camera[2])
        inv_length = 1 / ti.sqrt(ti.max(d.dot(d), 1e-20))
        original = d
        d *= inv_length
        grad = ti.select(raw[i] >= 0, g_rgb[i], 0.0)
        gd = vec3(0)
        for k in range(count):
            h = harmonic(k, d)
            g_sh[i, k] = grad * h[0]
            gd += h.yzw * grad.dot(sh[i, k])
        g_mean[i] += normalized_adjoint(original, gd)
