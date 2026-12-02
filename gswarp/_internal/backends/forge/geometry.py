"""Perspective projection and the standard 3DGS covariance adjoint."""

from . import coverage
from .runtime import ti

vec2, vec3, vec4 = ti.math.vec2, ti.math.vec3, ti.math.vec4
vec6 = ti.types.vector(6, ti.f32)
array = ti.types.ndarray
points = array(vec3, ndim=1)
pairs = array(vec2, ndim=1)
quats = array(vec4, ndim=1)
covariances = array(vec6, ndim=1)
scalars = array(ti.f32, ndim=1)
indices = array(ti.i32, ndim=1)
matrix = array(ti.f32, ndim=2)


@ti.func
def rotation(q):
    w, x, y, z = q
    return ti.Matrix(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
            [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
            [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


@ti.kernel
def covariance(scales: points, rotations: quats, modifier: ti.f32, out: covariances):
    for i in range(out.shape[0]):
        r = rotation(rotations[i])
        for a, b in ti.static(ti.ndrange(3, 3)):
            r[a, b] *= modifier * scales[i][a]
        s = r.transpose() @ r
        out[i] = vec6(s[0, 0], s[0, 1], s[0, 2], s[1, 1], s[1, 2], s[2, 2])


@ti.func
def basis(m: ti.template()):
    return ti.Matrix([[m[a, b] for b in ti.static(range(3))] for a in ti.static(range(3))])


@ti.func
def transform(p, m: ti.template()):
    return ti.Vector(
        [p.x * m[0, j] + p.y * m[1, j] + p.z * m[2, j] + m[3, j] for j in ti.static(range(4))]
    )


@ti.kernel
def visibility(means: points, view: matrix, out: indices):
    for i in range(out.shape[0]):
        out[i] = transform(means[i], view).z > 0.2


@ti.func
def jacobian(v, fx, fy, tanx, tany):
    x = ti.math.clamp(v.x / v.z, -1.3 * tanx, 1.3 * tanx)
    y = ti.math.clamp(v.y / v.z, -1.3 * tany, 1.3 * tany)
    return ti.Matrix([[fx, 0.0], [0.0, fy], [-fx * x, -fy * y]]) / v.z


@ti.func
def unpack(s):
    return ti.Matrix([[s[0], s[1], s[2]], [s[1], s[3], s[4]], [s[2], s[4], s[5]]])


@ti.func
def tile_rect(xy, radius, grid):
    lo = ti.math.clamp(ti.cast((xy - radius) / 16, ti.i32), 0, grid)
    hi = ti.math.clamp(ti.cast((xy + radius + 15) / 16, ti.i32), 0, grid)
    return ti.math.ivec4(lo.x, lo.y, hi.x, hi.y)


@ti.kernel
def project(
    means: points,
    cov: covariances,
    opacity: scalars,
    view: matrix,
    proj: matrix,
    w: ti.i32,
    h: ti.i32,
    tanx: ti.f32,
    tany: ti.f32,
    mode: ti.i32,
    variance: ti.f32,
    xy: pairs,
    inverse: points,
    footprint: points,
    z: scalars,
    radii: indices,
    rect: array(ti.math.ivec4, ndim=1),
    counts: indices,
):
    for i in range(means.shape[0]):
        v = transform(means[i], view)
        xy[i], inverse[i], footprint[i] = vec2(0), vec3(0), vec3(0)
        z[i], radii[i], counts[i], rect[i] = 0.0, 0, 0, ti.math.ivec4(0)
        if v.z > 0.2:
            t = basis(view) @ jacobian(v, w / (2 * tanx), h / (2 * tany), tanx, tany)
            s = t.transpose() @ unpack(cov[i]) @ t
            a, b, c = s[0, 0] + 0.3, s[0, 1], s[1, 1] + 0.3
            det = a * c - b * b
            if ti.abs(det) > 1e-7:
                mid = (a + c) * 0.5
                radius = ti.ceil(3 * ti.sqrt(mid + ti.sqrt(ti.max(0.1, mid * mid - det))), ti.i32)
                p = transform(means[i], proj)
                center = ((p.xy / (p.w + 1e-7) + 1) * vec2(w, h) - 1) * 0.5
                grid = ti.math.ivec2((w + 15) // 16, (h + 15) // 16)
                bounds = tile_rect(center, vec2(radius), grid)
                if bounds.z > bounds.x and bounds.w > bounds.y:
                    if variance > 0:
                        a, c = a + variance, c + variance
                        det = a * c - b * b
                        if det <= 1e-12:
                            continue
                        eigen = (a + c) * 0.5 + ti.sqrt(0.25 * (a - c)**2 + b*b)
                        radius = ti.ceil(3 * ti.sqrt(ti.max(0.1, eigen)), ti.i32)
                        bounds = tile_rect(center, vec2(radius), grid)
                    xy[i], z[i], radii[i] = center, v.z, radius
                    footprint[i], inverse[i] = vec3(a, b, c), vec3(c, -b, a) / det
                    threshold = 2 * ti.log(ti.max(255 * opacity[i], 1.0))
                    if threshold > 0:
                        snug = tile_rect(
                            center, ti.ceil(ti.sqrt(ti.max(threshold * vec2(a, c), 0)) + 1), grid
                        )
                        lower = ti.max(bounds.xy, snug.xy)
                        upper = ti.max(lower, ti.min(bounds.zw, snug.zw))
                        rect[i] = ti.math.ivec4(lower.x, lower.y, upper.x, upper.y)
                        counts[i] = coverage.count(center, inverse[i], threshold, rect[i], mode)


@ti.kernel
def project_backward(
    means: points,
    cov: covariances,
    view: matrix,
    proj: matrix,
    tanx: ti.f32,
    tany: ti.f32,
    fx: ti.f32,
    fy: ti.f32,
    radii: indices,
    footprint: points,
    g_center: pairs,
    g_meta_xy: pairs,
    g_depth: scalars,
    g_conic: points,
    g_meta_conic: points,
    g_foot: points,
    g_mean: points,
    g_cov: covariances,
):
    for i in range(means.shape[0]):
        if radii[i] > 0:
            p = transform(means[i], proj)
            v = transform(means[i], view)
            # Both the proxy and the projected metadata use the baseline's NDC adjoint.
            g = (g_center[i] + g_meta_xy[i]) / (p.w + 1e-7)
            grad = vec3(0)
            for k in ti.static(range(3)):
                grad[k] = (
                    proj[k, 0] * g.x
                    + proj[k, 1] * g.y
                    - proj[k, 3] * p.xy.dot(g) / (p.w + 1e-7)
                    + (view[k, 2] - view[k, 3] * v.z) * g_depth[i]
                )

            a, b, c = footprint[i]
            # The off-diagonal conic gradient is stored per symmetric matrix entry.
            u, vv, w = g_conic[i] + g_meta_conic[i]
            inv = 1 / ((a * c - b * b) ** 2 + 1e-7)
            da = (-c * c * u + 2 * b * c * vv - b * b * w) * inv + g_foot[i].x
            db = 2 * (b * c * u - (a * c + b * b) * vv + a * b * w) * inv + g_foot[i].y
            dc = (-b * b * u + 2 * a * b * vv - a * a * w) * inv + g_foot[i].z
            ds = ti.Matrix([[da, db * 0.5], [db * 0.5, dc]])
            camera = basis(view)
            j = jacobian(v, fx, fy, tanx, tany)
            t = camera @ j
            grad_cov = t @ ds @ t.transpose()
            g_cov[i] = vec6(
                grad_cov[0, 0],
                2 * grad_cov[0, 1],
                2 * grad_cov[0, 2],
                grad_cov[1, 1],
                2 * grad_cov[1, 2],
                grad_cov[2, 2],
            )
            dj = 2 * camera.transpose() @ unpack(cov[i]) @ t @ ds
            dx = -j[0, 0] * dj[2, 0] if ti.abs(v.x / v.z) <= 1.3 * tanx else 0.0
            dy = -j[1, 1] * dj[2, 1] if ti.abs(v.y / v.z) <= 1.3 * tany else 0.0
            dz = -(
                j[0, 0] * dj[0, 0]
                + j[1, 1] * dj[1, 1]
                + 2 * (j[2, 0] * dj[2, 0] + j[2, 1] * dj[2, 1])
            )
            g_mean[i] = grad + camera @ (vec3(dx, dy, dz) / v.z)


@ti.kernel
def covariance_backward(
    scales: points, rotations: quats, modifier: ti.f32, g_cov: covariances, gs: points, gq: quats
):
    for i in range(scales.shape[0]):
        w, x, y, z = rotations[i]
        r = rotation(rotations[i])
        scale = scales[i] * modifier
        g = unpack(g_cov[i])
        for k in ti.static(range(3)):
            g[k, k] *= 2
        dr = r @ g
        for k in ti.static(range(3)):
            gs[i][k] = (
                modifier * scale[k] * (dr[k, 0] * r[k, 0] + dr[k, 1] * r[k, 1] + dr[k, 2] * r[k, 2])
            )
            for l in ti.static(range(3)):
                dr[k, l] *= scale[k] ** 2
        skew = vec3(dr[1, 2] - dr[2, 1], dr[2, 0] - dr[0, 2], dr[0, 1] - dr[1, 0])
        gq[i] = 2 * vec4(
            vec3(x, y, z).dot(skew),
            y * (dr[1, 0] + dr[0, 1])
            + z * (dr[2, 0] + dr[0, 2])
            + w * skew.x
            - 2 * x * (dr[2, 2] + dr[1, 1]),
            x * (dr[1, 0] + dr[0, 1])
            + w * skew.y
            + z * (dr[1, 2] + dr[2, 1])
            - 2 * y * (dr[2, 2] + dr[0, 0]),
            w * skew.z
            + x * (dr[2, 0] + dr[0, 2])
            + y * (dr[1, 2] + dr[2, 1])
            - 2 * z * (dr[1, 1] + dr[0, 0]),
        )
