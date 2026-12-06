"""Exact 3-nearest distances using a sorted coordinate sweep with a distance bound."""

import os

import torch

from . import morton
from ..dsl import requested_arch
from .runtime import eager_storage_device, execution_context, launch, ti


@ti.kernel
def _search(
    points: ti.types.ndarray(ti.math.vec3, ndim=1),
    order: ti.types.ndarray(ti.i64, ndim=1),
    coordinates: ti.types.ndarray(ti.f32, ndim=1),
    result: ti.types.ndarray(ti.f32, ndim=1),
):
    for i in range(order.shape[0]):
        point = points[i]
        center = coordinates[i]
        best = ti.Vector([3.402823466e38] * 3)
        for direction in ti.static((-1, 1)):
            j = i + direction
            while 0 <= j < order.shape[0]:
                gap = coordinates[j] - center
                if gap * gap > best.z:
                    break
                delta = points[j] - point
                best = morton.insert_distance(best, delta.dot(delta))
                j += direction
        result[order[i]] = best.sum() / 3.0


def distances(points):
    method = os.environ.get("GSWARP_FORGE_KNN", "sweep")
    if method == "ray":
        if requested_arch("forge") not in (None, "vulkan"):
            raise ValueError("GSWARP_FORGE_KNN=ray requires the Vulkan backend")
        from . import ray_knn
        return ray_knn.distances(points)
    if method not in ("sweep", "morton"):
        raise ValueError("GSWARP_FORGE_KNN must be 'sweep', 'morton' or 'ray'")
    source = points.device
    target = eager_storage_device(source)
    if source != target:
        points = points.to(target)
    result = morton.distances(points) if method == "morton" else _sweep(points)
    return result if target == source else result.to(source)


def _sweep(points):
    with execution_context(points.device):
        # The widest coordinate bounds Euclidean distance and avoids scanning
        # an entire sheet of points when its narrow axis happens to be x.
        lo, hi = torch.aminmax(points, dim=0)
        axis = (hi - lo).argmax().reshape(1)
        coordinates, order = points.index_select(1, axis).flatten().sort(stable=True)
        result = points.new_empty(points.shape[0])
        launch(_search, points.index_select(0, order), order, coordinates, result)
        return result
