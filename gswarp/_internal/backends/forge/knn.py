"""Exact 3-nearest distances using an x-sorted sweep with a distance bound."""

from .runtime import execution_context, launch, ti


@ti.kernel
def _search(
    points: ti.types.ndarray(ti.math.vec3, ndim=1),
    order: ti.types.ndarray(ti.i64, ndim=1),
    result: ti.types.ndarray(ti.f32, ndim=1),
):
    for i in range(order.shape[0]):
        point = points[i]
        first, second, third = 3.402823466e38, 3.402823466e38, 3.402823466e38
        left, right = i - 1, i + 1
        while left >= 0 or right < order.shape[0]:
            use_left = right >= order.shape[0]
            if left >= 0 and right < order.shape[0]:
                use_left = point.x - points[left].x <= points[right].x - point.x
            neighbor = right
            if use_left:
                neighbor = left
                left -= 1
            else:
                right += 1
            delta = points[neighbor] - point
            if delta.x * delta.x > third:
                break
            distance = delta.dot(delta)
            if distance < first:
                third, second, first = second, first, distance
            elif distance < second:
                third, second = second, distance
            elif distance < third:
                third = distance
        result[order[i]] = (first + second + third) / 3.0


def distances(points):
    import os

    method = os.environ.get("GSWARP_FORGE_KNN", "sweep")
    if method == "morton":
        from .morton import distances as morton_distances

        return morton_distances(points)
    if method != "sweep":
        raise ValueError("GSWARP_FORGE_KNN must be 'sweep' or 'morton'")
    with execution_context(points.device):
        order = points[:, 0].argsort(stable=True)
        result = points.new_empty(points.shape[0])
        launch(_search, points[order], order, result)
        return result
