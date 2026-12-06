"""Batched RGB parameter-gradient accumulation and fused buffer clears."""

from . import geometry
from .runtime import ti


@ti.kernel
def clear_model(m: geometry.points, c: geometry.points, o: geometry.scalars, s: geometry.points, q: geometry.quats):
    for i in m:
        m[i] = ti.math.vec3(0.0)
        c[i] = ti.math.vec3(0.0)
        o[i] = 0.0
        s[i] = ti.math.vec3(0.0)
        q[i] = ti.math.vec4(0.0)


@ti.kernel
def clear_view(x: geometry.pairs, c: geometry.points, z: geometry.scalars):
    for i in z:
        x[i] = ti.math.vec2(0.0)
        c[i] = ti.math.vec3(0.0)
        z[i] = 0.0


@ti.kernel
def clear_single(c: geometry.points, o: geometry.scalars, x: geometry.pairs, a: geometry.points, z: geometry.scalars):
    for i in z:
        c[i] = ti.math.vec3(0.0)
        o[i] = 0.0
        x[i] = ti.math.vec2(0.0)
        a[i] = ti.math.vec3(0.0)
        z[i] = 0.0


@ti.kernel
def add_shape_gradients(dm: geometry.points, ds: geometry.points, dq: geometry.quats,
                        means: geometry.points, scales: geometry.points, rotations: geometry.quats):
    for i in dm:
        means[i] += dm[i]
        scales[i] += ds[i]
        rotations[i] += dq[i]
