"""Perspective projection and the standard 3DGS covariance adjoint."""

from functools import lru_cache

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


@ti.func
def scale_rotation_factor(scale, q, modifier):
    r = rotation(q)
    for a, b in ti.static(ti.ndrange(3, 3)):
        r[a, b] *= modifier * scale[a]
    return r


@ti.func
def pack_cov(s):
    return vec6(s[0, 0], s[0, 1], s[0, 2], s[1, 1], s[1, 2], s[2, 2])


@ti.func
def projected_gram(factor, transform_matrix):
    a = factor @ transform_matrix
    return a.transpose() @ a


@ti.kernel
def covariance(scales: points, rotations: quats, modifier: ti.f32, out: covariances):
    for i in range(out.shape[0]):
        factor = scale_rotation_factor(scales[i], rotations[i], modifier)
        out[i] = pack_cov(factor.transpose() @ factor)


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


@ti.func
def covariance_bound(packed):
    s = ti.abs(unpack(packed))
    return ti.max(
        s[0, 0] + s[0, 1] + s[0, 2], s[1, 0] + s[1, 1] + s[1, 2], s[2, 0] + s[2, 1] + s[2, 2]
    )


@ti.func
def radius_bound(bound, z, fov, size):
    focal = size / (2.0 * fov)
    norm2 = focal * focal * (1 + (1.3 * fov) ** 2) / (z * z)
    return ti.ceil(3 * ti.sqrt(ti.max(0, bound * norm2.sum() + 0.3)), ti.i32)


@ti.func
def ndc_to_pixel(ndc, size):
    return ((ndc + 1) * size - 1) * 0.5


@ti.func
def in_grid(center, radius, grid):
    rect = tile_rect(center, vec2(radius), grid)
    return rect.z > rect.x and rect.w > rect.y


@ti.kernel
def project_candidates(
    means: points,
    cov: covariances,
    scales: points,
    modifier: ti.f32,
    view: matrix,
    proj: matrix,
    w: ti.i32,
    h: ti.i32,
    tanx: ti.f32,
    tany: ti.f32,
    bound_kind: ti.template(),
    mask: indices,
    ndc: points,
    depth: scalars,
):
    """Projected coordinates, view depths and the optional conservative visibility mask."""
    for i in mask:
        p = transform(means[i], proj)
        projected = p.xyz / (p.w + 1e-7)
        z = transform(means[i], view).z
        accepted = z > 0.2
        if ti.static(bound_kind != "none"):  # noqa: SIM102 - compile out the optional ndarray reads
            if accepted:
                bound = 0.0
                if ti.static(bound_kind == "covariance"):
                    bound = covariance_bound(cov[i])
                else:
                    bound = (modifier * ti.abs(scales[i]).max()) ** 2
                size = vec2(w, h)
                radius = radius_bound(bound, z, vec2(tanx, tany), size)
                accepted = in_grid(
                    ndc_to_pixel(projected.xy, size),
                    radius,
                    ti.math.ivec2((w + 15) // 16, (h + 15) // 16),
                )
        depth[i], mask[i] = z, accepted
        ndc[i] = projected if accepted or ti.static(bound_kind == "none") else vec3(0)


@ti.func
def snug_rect(center, diagonal, threshold, bounds, grid):
    snug = tile_rect(center, ti.ceil(ti.sqrt(ti.max(threshold * diagonal, 0)) + 1), grid)
    lower = ti.max(bounds.xy, snug.xy)
    upper = ti.max(lower, ti.min(bounds.zw, snug.zw))
    return ti.math.ivec4(lower.x, lower.y, upper.x, upper.y)


@ti.kernel
def project(
    means: points,
    cov: covariances,
    scales: points,
    rotations: quats,
    modifier: ti.f32,
    from_scales: ti.template(),
    masked: ti.template(),
    candidate_mask: indices,
    candidate_ndc: points,
    candidate_depth: scalars,
    opacity: scalars,
    view: matrix,
    proj: matrix,
    w: ti.i32,
    h: ti.i32,
    tanx: ti.f32,
    tany: ti.f32,
    variance: ti.f32,
    xy: pairs,
    inverse: points,
    footprint: points,
    z: scalars,
    radii: indices,
    rect: array(ti.math.ivec4, ndim=1),
):
    for i in range(means.shape[0]):
        v = transform(means[i], view)
        xy[i], inverse[i], footprint[i] = vec2(0), vec3(0), vec3(0)
        z[i], radii[i], rect[i] = 0.0, 0, ti.math.ivec4(0)
        if ti.static(from_scales):
            cov[i] = vec6(0)
        visible = v.z > 0.2
        if ti.static(masked):
            visible = candidate_mask[i] != 0
        if visible:
            jacobian_point = v
            if ti.static(masked and from_scales):
                jacobian_point.z += 1e-7
            t = basis(view) @ jacobian(jacobian_point, w / (2 * tanx), h / (2 * tany), tanx, tany)
            center = vec2(0)
            depth = v.z
            if ti.static(masked):
                center = ndc_to_pixel(candidate_ndc[i].xy, vec2(w, h))
                depth = candidate_depth[i]
            else:
                p = transform(means[i], proj)
                center = ndc_to_pixel(p.xy / (p.w + 1e-7), vec2(w, h))
            grid = ti.math.ivec2((w + 15) // 16, (h + 15) // 16)
            s = ti.Matrix.zero(ti.f32, 2, 2)
            if ti.static(from_scales):
                factor = scale_rotation_factor(scales[i], rotations[i], modifier)
                cov[i] = pack_cov(factor.transpose() @ factor)
                s = projected_gram(factor, t)
            else:
                s = t.transpose() @ unpack(cov[i]) @ t
            a, b, c = s[0, 0] + 0.3, s[0, 1], s[1, 1] + 0.3
            det = a * c - b * b
            valid_det = ti.abs(det) >= 1e-7 if ti.static(masked) else ti.abs(det) > 1e-7
            if valid_det:
                mid = (a + c) * 0.5
                # For a symmetric 2x2 covariance, this discriminant avoids
                # subtracting two nearly equal products before the radius ceil.
                half_delta = (a - c) * 0.5
                discriminant = half_delta * half_delta + b * b
                radius = ti.ceil(3 * ti.sqrt(mid + ti.sqrt(ti.max(0.1, discriminant))), ti.i32)
                bounds = tile_rect(center, vec2(radius), grid)
                if bounds.z > bounds.x and bounds.w > bounds.y:
                    if variance > 0:
                        a, c = a + variance, c + variance
                        det = a * c - b * b
                        if det <= 1e-12:
                            continue
                        eigen = (a + c) * 0.5 + ti.sqrt(0.25 * (a - c) ** 2 + b * b)
                        radius = ti.ceil(3 * ti.sqrt(ti.max(0.1, eigen)), ti.i32)
                        bounds = tile_rect(center, vec2(radius), grid)
                    xy[i], z[i], radii[i] = center, depth, radius
                    footprint[i], inverse[i] = vec3(a, b, c), vec3(c, -b, a) / det
                    threshold = 2 * ti.log(ti.max(255 * opacity[i], 1.0))
                    if threshold > 0:
                        rect[i] = snug_rect(center, vec2(a, c), threshold, bounds, grid)


@ti.func
def inverse_determinant_squared(det):
    return 1 / (det * det + 1e-7)


@ti.func
def flow_gradients(meta_xy, meta_conic, center, conic):
    return meta_xy + center, meta_conic + conic


@ti.func
def projection_point_adjoint(
    i, means: ti.template(), cov: ti.template(), view: ti.template(), proj: ti.template(),
    tanx, tany, fx, fy, footprint: ti.template(), g_center: ti.template(),
    g_meta_xy: ti.template(), g_depth: ti.template(), g_conic: ti.template(),
    g_meta_conic: ti.template(), g_foot: ti.template(), flow_grad,
    has_xy: ti.template(), has_conic: ti.template(), has_foot: ti.template(),
    write_mean: ti.template(), write_cov: ti.template(), has_depth: ti.template(),
):
    """The visible-point projection chain shared by separate and fused kernels."""
    result_mean, result_cov = vec3(0), vec6(0)
    p = transform(means[i], proj)
    v = transform(means[i], view)
    # Both the proxy and the projected metadata use the baseline's NDC adjoint.
    # Flow's enabled mode accumulates render adjoints into the metadata
    # adjoints before the regular projection chain (including both paths).
    meta_xy, meta_conic, footprint_grad = vec2(0), vec3(0), vec3(0)
    if ti.static(has_xy):
        meta_xy = g_meta_xy[i]
    if ti.static(has_conic):
        meta_conic = g_meta_conic[i]
    if ti.static(has_foot):
        footprint_grad = g_foot[i]
    if flow_grad:
        meta_xy, meta_conic = flow_gradients(meta_xy, meta_conic, g_center[i], g_conic[i])
    g = (g_center[i] + meta_xy) / (p.w + 1e-7)
    grad = vec3(0)
    for k in ti.static(range(3)):
        grad[k] = (
            proj[k, 0] * g.x
            + proj[k, 1] * g.y
            - proj[k, 3] * p.xy.dot(g) / (p.w + 1e-7)
        )
        if ti.static(has_depth):
            grad[k] += (view[k, 2] - view[k, 3] * v.z) * g_depth[i]

    a, b, c = footprint[i]
    # The off-diagonal conic gradient is stored per symmetric matrix entry.
    u, vv, w = g_conic[i] + meta_conic
    inv = inverse_determinant_squared(a * c - b * b)
    da = (-c * c * u + 2 * b * c * vv - b * b * w) * inv + footprint_grad.x
    db = 2 * (b * c * u - (a * c + b * b) * vv + a * b * w) * inv + footprint_grad.y
    dc = (-b * b * u + 2 * a * b * vv - a * a * w) * inv + footprint_grad.z
    ds = ti.Matrix([[da, db * 0.5], [db * 0.5, dc]])
    camera = basis(view)
    j = jacobian(v, fx, fy, tanx, tany)
    t = camera @ j
    grad_cov = t @ ds @ t.transpose()
    if ti.static(write_cov):
        result_cov = vec6(
            grad_cov[0, 0],
            2 * grad_cov[0, 1],
            2 * grad_cov[0, 2],
            grad_cov[1, 1],
            2 * grad_cov[1, 2],
            grad_cov[2, 2],
        )
    if ti.static(write_mean):
        dj = 2 * camera.transpose() @ unpack(cov[i]) @ t @ ds
        dx = -j[0, 0] * dj[2, 0] if ti.abs(v.x / v.z) <= 1.3 * tanx else 0.0
        dy = -j[1, 1] * dj[2, 1] if ti.abs(v.y / v.z) <= 1.3 * tany else 0.0
        dz = -(
            j[0, 0] * dj[0, 0]
            + j[1, 1] * dj[1, 1]
            + 2 * (j[2, 0] * dj[2, 0] + j[2, 1] * dj[2, 1])
        )
        result_mean = grad + camera @ (vec3(dx, dy, dz) / v.z)
    return result_mean, result_cov


@lru_cache(maxsize=128)
def projection_adjoint(has_xy, has_conic, has_foot, write_proxy, write_mean, write_cov, has_depth=True):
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
        flow_grad: ti.i32,
        proxy: points,
        g_mean: points,
        g_cov: covariances,
    ):
        for i in range(means.shape[0]):
            if ti.static(write_proxy):
                proxy[i] = vec3(g_center[i].x, g_center[i].y, 0)
            if ti.static(not (write_mean or write_cov)):
                continue
            if radii[i] > 0:
                mean_grad, cov_grad = projection_point_adjoint(
                    i, means, cov, view, proj, tanx, tany, fx, fy, footprint, g_center,
                    g_meta_xy, g_depth, g_conic, g_meta_conic, g_foot, flow_grad,
                    has_xy, has_conic, has_foot, write_mean, write_cov, has_depth,
                )
                if ti.static(write_mean):
                    g_mean[i] = mean_grad
                if ti.static(write_cov):
                    g_cov[i] = cov_grad
            else:
                if ti.static(write_mean):
                    g_mean[i] = vec3(0)
                if ti.static(write_cov):
                    g_cov[i] = vec6(0)

    return project_backward


project_backward = projection_adjoint(True, True, True, True, True, True)


@ti.func
def covariance_point_adjoint(s, q, modifier, packed_gradient,
                             write_scale: ti.template(), write_rotation: ti.template()):
    """Consume the packed symmetric cotangent without requiring an array."""
    result_scale, result_rotation = vec3(0), vec4(0)
    w, x, y, z = q
    r = rotation(q)
    scale = s * modifier
    g = unpack(packed_gradient)
    for k in ti.static(range(3)):
        g[k, k] *= 2
    dr = r @ g
    for k in ti.static(range(3)):
        if ti.static(write_scale):
            result_scale[k] = (
                modifier * scale[k] * (dr[k, 0] * r[k, 0] + dr[k, 1] * r[k, 1] + dr[k, 2] * r[k, 2])
            )
        for l in ti.static(range(3)):
            dr[k, l] *= scale[k] ** 2
    if ti.static(write_rotation):
        skew = vec3(dr[1, 2] - dr[2, 1], dr[2, 0] - dr[0, 2], dr[0, 1] - dr[1, 0])
        result_rotation = 2 * vec4(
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
    return result_scale, result_rotation


@lru_cache(maxsize=4)
def covariance_adjoint(write_scale, write_rotation):
    @ti.kernel
    def covariance_backward(
        scales: points, rotations: quats, modifier: ti.f32, g_cov: covariances, gs: points, gq: quats
    ):
        for i in range(scales.shape[0]):
            scale_grad, rotation_grad = covariance_point_adjoint(
                scales[i], rotations[i], modifier, g_cov[i], write_scale, write_rotation,
            )
            if ti.static(write_scale):
                gs[i] = scale_grad
            if ti.static(write_rotation):
                gq[i] = rotation_grad

    return covariance_backward


covariance_backward = covariance_adjoint(True, True)


@lru_cache(maxsize=256)
def fused_projection_adjoint(has_xy, has_conic, has_foot, write_proxy, write_mean,
                             write_scale, write_rotation, has_depth=True):
    """Standard scale/rotation chain with no global covariance-gradient array."""
    @ti.kernel
    def fused_project_backward(
        means: points, cov: covariances, view: matrix, proj: matrix,
        tanx: ti.f32, tany: ti.f32, fx: ti.f32, fy: ti.f32,
        radii: indices, footprint: points, g_center: pairs, g_meta_xy: pairs,
        g_depth: scalars, g_conic: points, g_meta_conic: points, g_foot: points,
        flow_grad: ti.i32, scales: points, rotations: quats, modifier: ti.f32,
        proxy: points, g_mean: points, gs: points, gq: quats,
    ):
        for i in range(means.shape[0]):
            # Screen-space proxy gradients are independent of the visibility gate.
            if ti.static(write_proxy):
                proxy[i] = vec3(g_center[i].x, g_center[i].y, 0)
            mean_grad, scale_grad, rotation_grad = vec3(0), vec3(0), vec4(0)
            if radii[i] > 0:
                projected_mean, packed_cov = projection_point_adjoint(
                    i, means, cov, view, proj, tanx, tany, fx, fy, footprint, g_center,
                    g_meta_xy, g_depth, g_conic, g_meta_conic, g_foot, flow_grad,
                    has_xy, has_conic, has_foot, write_mean,
                    write_scale or write_rotation, has_depth,
                )
                mean_grad = projected_mean
                if ti.static(write_scale or write_rotation):
                    scale_grad, rotation_grad = covariance_point_adjoint(
                        scales[i], rotations[i], modifier, packed_cov, write_scale, write_rotation,
                    )
            if ti.static(write_mean):
                g_mean[i] = mean_grad
            if ti.static(write_scale):
                gs[i] = scale_grad
            if ti.static(write_rotation):
                gq[i] = rotation_grad

    return fused_project_backward
