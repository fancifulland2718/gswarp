"""Screen-conic tile predicates shared by counting and pair emission."""

from .runtime import ti


@ti.func
def quadratic(d, conic):
    return conic.x * d.x**2 + 2 * conic.y * d.x * d.y + conic.z * d.y**2


@ti.func
def intersects(point, conic, threshold, tile):
    lo = 16.0 * tile - point
    hi = lo + 15
    a, b, c = conic
    accepted = True
    if a > 0 and c > 0 and a * c - b * b > 1e-7 and not ((lo <= 0).all() and (hi >= 0).all()):
        minimum = 3.402823466e38
        for side in ti.static(range(2)):
            edge = lo if side == 0 else hi
            y = ti.math.clamp(-b * edge.x / c, lo.y, hi.y)
            x = ti.math.clamp(-b * edge.y / a, lo.x, hi.x)
            minimum = ti.min(
                minimum,
                quadratic(ti.Vector([edge.x, y]), conic),
                quadratic(ti.Vector([x, edge.y]), conic),
            )
        accepted = minimum <= threshold + 1e-4
    return accepted


@ti.func
def band_interval(point, conic, threshold, row, begin, end):
    a, b, c = conic
    det = a * c - b * b
    interval = ti.Vector([begin, end])
    if a > 0 and c > 0 and det > 1e-7:
        low, high = 3.402823466e38, -3.402823466e38
        v0 = 16 * row - point.y
        limit = threshold + 1e-4
        for side in ti.static(range(2)):
            v = v0 + 15 * side
            disc = a * limit - det * v * v
            if disc >= -1e-4:
                half = ti.sqrt(ti.max(0, disc)) / a
                center = -b * v / a
                low, high = ti.min(low, center - half), ti.max(high, center + half)
            extent = (2 * side - 1) * ti.sqrt(ti.max(0, limit * c / det))
            v_extreme = -b * extent / c
            if v0 - 1e-4 <= v_extreme <= v0 + 15 + 1e-4:
                low, high = ti.min(low, extent), ti.max(high, extent)
        interval = ti.Vector([begin, begin])
        if low <= high:
            interval = ti.math.clamp(
                ti.floor((point.x + ti.Vector([low, high])) / 16, ti.i32) + ti.Vector([0, 1]),
                begin,
                end,
            )
    return interval


@ti.func
def uses_bands(area, mode):
    return area > 1 and (mode == 1 or (mode == 2 and area > 64))


@ti.func
def count(point, conic, threshold, rect, mode):
    sx, sy = rect.z - rect.x, rect.w - rect.y
    area = sx * sy
    n = area
    if uses_bands(area, mode):
        n = 0
        if sy <= sx:
            for row in range(rect.y, rect.w):
                span = band_interval(point, conic, threshold, row, rect.x, rect.z)
                n += ti.max(0, span.y - span.x)
        else:
            for col in range(rect.x, rect.z):
                span = band_interval(point.yx, conic.zyx, threshold, col, rect.y, rect.w)
                n += ti.max(0, span.y - span.x)
    elif area > 1 and mode == 2:
        n = 0
        for row in range(rect.y, rect.w):
            for col in range(rect.x, rect.z):
                n += ti.cast(intersects(point, conic, threshold, ti.Vector([col, row])), ti.i32)
    return n
