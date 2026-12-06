"""Morton-sorted exact three-neighbour search using per-box distance bounds."""

import torch

from .runtime import launch, ti

BOX_SIZE = 1024


@ti.func
def spread_bits(value):
    x = ti.cast(value, ti.u32)
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


@ti.func
def morton_code(point, lo, hi):
    q = ti.Vector.zero(ti.i32, 3)
    for axis in ti.static(range(3)):
        span = hi[axis] - lo[axis]
        if span < 1e-7:
            span = (lo[axis] + 1e-7) - lo[axis]
        if span > 0:
            q[axis] = ti.cast((point[axis] - lo[axis]) / span * 1023, ti.i32)
    return ti.cast(spread_bits(q.x) | (spread_bits(q.y) << 1) | (spread_bits(q.z) << 2), ti.i32)


@ti.kernel
def encode(
    points: ti.types.ndarray(ti.math.vec3, 1),
    lo: ti.types.ndarray(ti.f32, 1),
    hi: ti.types.ndarray(ti.f32, 1),
    codes: ti.types.ndarray(ti.i32, 1),
):
    for i in codes:
        codes[i] = morton_code(
            points[i], ti.Vector([lo[0], lo[1], lo[2]]), ti.Vector([hi[0], hi[1], hi[2]])
        )


@ti.kernel
def gather(
    points: ti.types.ndarray(ti.math.vec3, 1),
    order: ti.types.ndarray(ti.i64, 1),
    sorted_points: ti.types.ndarray(ti.math.vec3, 1),
):
    for i in order:
        sorted_points[i] = points[order[i]]


@ti.kernel
def box_bounds(
    points: ti.types.ndarray(ti.math.vec3, 1),
    lower: ti.types.ndarray(ti.f32, 2),
    upper: ti.types.ndarray(ti.f32, 2),
    box_size: ti.i32,
):
    for i in points:
        for d in ti.static(range(3)):
            ti.atomic_min(lower[i // box_size, d], points[i][d])
            ti.atomic_max(upper[i // box_size, d], points[i][d])


@ti.func
def box_distance(point, lo, hi):
    delta = ti.max(0.0, ti.max(lo - point, point - hi))
    return delta.dot(delta)


@ti.func
def insert_distance(best, distance):
    return ti.Vector(
        [
            ti.min(best.x, distance),
            ti.min(best.y, ti.max(best.x, distance)),
            ti.min(best.z, ti.max(best.y, distance)),
        ]
    )


@ti.kernel
def search(
    points: ti.types.ndarray(ti.math.vec3, 1),
    order: ti.types.ndarray(ti.i64, 1),
    lower: ti.types.ndarray(ti.math.vec3, 1),
    upper: ti.types.ndarray(ti.math.vec3, 1),
    box_size: ti.i32,
    result: ti.types.ndarray(ti.f32, 1),
):
    for i in order:
        point = points[i]
        best = ti.Vector([3.402823466e38] * 3)
        for j in range(ti.max(0, i - 3), ti.min(order.shape[0], i + 4)):
            if i != j:
                delta = points[j] - point
                best = insert_distance(best, delta.dot(delta))
        seed = best.z
        best = ti.Vector([3.402823466e38] * 3)
        for b in range(lower.shape[0]):
            if box_distance(point, lower[b], upper[b]) <= ti.min(seed, best.z):
                for j in range(b * box_size, ti.min((b + 1) * box_size, order.shape[0])):
                    if j != i:
                        delta = points[j] - point
                        best = insert_distance(best, delta.dot(delta))
        result[order[i]] = best.sum() / 3.0


def distances(points):
    n = len(points)
    codes = points.new_empty(n, dtype=torch.int32)
    launch(encode, points.contiguous(), points.amin(0), points.amax(0), codes, outputs=("codes",))
    order = codes.argsort(stable=True)
    sorted_points = points.new_empty((n, 3))
    launch(gather, points.contiguous(), order, sorted_points, outputs=("sorted_points",))
    shape = ((n + BOX_SIZE - 1) // BOX_SIZE, 3)
    lower = points.new_full(shape, float("inf"))
    upper = points.new_full(shape, -float("inf"))
    launch(box_bounds, sorted_points, lower, upper, BOX_SIZE, outputs=("lower", "upper"), preserve=("lower", "upper"))
    result = points.new_empty(n)
    launch(search, sorted_points, order, lower, upper, BOX_SIZE, result, outputs=("result",))
    return result
