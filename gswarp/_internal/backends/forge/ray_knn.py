"""Vulkan procedural ray queries for eager Torch point clouds."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.resources import files
import json

import torch

from .morton import insert_distance
from .runtime import ti, execution_context


@lru_cache(maxsize=1)
def _spirv():
    return files(__package__).joinpath("shaders", "knn_candidates.spv").read_bytes()


@ti.kernel
def make_bounds(p: ti.types.ndarray(ti.f32, ndim=2), radius: ti.types.ndarray(ti.f32, ndim=1),
                bounds: ti.types.ndarray(ti.f32, ndim=2)):
    for i in range(p.shape[0]):
        for axis in ti.static(range(3)):
            center = p[i, axis] if radius[0] > 0 else 0.0
            bounds[i, axis] = center - 1.01 * radius[0]
            bounds[i, axis + 3] = center + 1.01 * radius[0]


@ti.kernel
def finish_sparse(p: ti.types.ndarray(ti.f32, ndim=2), flags: ti.types.ndarray(ti.u32, ndim=2),
                  result: ti.types.ndarray(ti.f32, ndim=1), lanes: ti.template()):
    ti.loop_config(block_dim=128)
    for task in range(p.shape[0] * lanes):
        row, lane = task // lanes, task % lanes
        if flags[row, 1] != 0:
            best = ti.math.vec3(float("inf"))
            j = lane
            while j < p.shape[0]:
                if j != row:
                    distance = 0.0
                    for axis in ti.static(range(3)):
                        delta = p[row, axis] - p[j, axis]
                        distance += delta * delta
                    best = insert_distance(best, distance)
                j += lanes
            for power in ti.static(range(lanes.bit_length() - 1)):
                offset = lanes >> (power + 1)
                others = ti.math.vec3(ti.simt.subgroup.shuffle_xor(best.x, offset),
                                      ti.simt.subgroup.shuffle_xor(best.y, offset),
                                      ti.simt.subgroup.shuffle_xor(best.z, offset))
                for k in ti.static(range(3)):
                    best = insert_distance(best, others[k])
            if lane == 0:
                result[row] = (best.x + best.y + best.z) / 3.0


def _occupancy_radius(extents, k):
    spans = extents.sort(descending=True).values
    s = spans[0].clamp_min(torch.finfo(spans.dtype).tiny)
    ratios = spans / s
    fraction = torch.maximum((ratios.prod() * k).pow(1 / 3), (ratios[1] * k).sqrt()).clamp_min(k)
    return s * fraction


def radius_for(points, occupancy, sampled):
    lo, hi = torch.aminmax(points, dim=0)
    k = occupancy / len(points)
    candidate = _occupancy_radius(hi - lo, k)
    if sampled and len(points) >= 1024:
        # A few far-away cameras' points can make almost every box overlap.
        # Use central extents only for this case. The strict distance check and
        # exhaustive completion keep both radius choices exact.
        stride = (len(points) + 511) // 512
        ordered = points[::stride].sort(dim=0).values
        quartile = len(ordered) // 4
        central = _occupancy_radius(ordered[-1 - quartile] - ordered[quartile], k)
        candidate = torch.where((central > 0) & (candidate > 4 * central), central, candidate)
    magnitude = torch.maximum(lo.abs(), hi.abs()).amax()
    rounding = magnitude.clamp_min(torch.finfo(points.dtype).tiny) * (32 * torch.finfo(points.dtype).eps)
    candidate = torch.maximum(candidate, rounding)
    # An extreme range can overflow squared distances, proxy bounds or ray
    # extents. Use the exhaustive stage, keeping the driver's geometry finite.
    return torch.where((magnitude < 1e18) & (candidate >= 1e-18), candidate, 0.0)


class _RaySearch:
    def __init__(self, points, owners, *, occupancy=5, shader_code=None, serial=False, lanes=32, sampled=True):
        n = len(points)
        self.occupancy = occupancy
        self.sampled = sampled
        self.serial = serial
        self.lanes = lanes
        buffer = ti.interop.TorchVulkanBuffer
        self.points = owners.enter_context(buffer(ti.f32, (n, 3), device=points.device))
        self.radius = owners.enter_context(buffer(ti.f32, 1, device=points.device))
        self.result = owners.enter_context(buffer(ti.f32, n, device=points.device))
        self.stats = ti.ndarray(ti.u32, (n, 2))
        self.upload(points)
        ray = ti.hardware.ray
        self.geometry = self.create_geometry(n)
        self.proxies()
        self.blas = owners.enter_context(self.create_blas(ray))
        self.scene = owners.enter_context(ray.InstanceTLAS([ray.RayInstance(self.blas)]))
        shader = ray.SpirvShader(shader_code if shader_code is not None else _spirv(), "raygen")
        pipeline = ray.VulkanRayTracingPipeline(raygen={"knn": shader})
        owners.callback(pipeline.close)
        names = ("scene", "points", "radius", "result", "stats")
        bindings = {key: ray.VulkanRayBinding(0, i, "scene" if i == 0 else "storage_buffer",
                                               "write" if i >= 3 else "read") for i, key in enumerate(names)}
        rec = pipeline.record(n, raygen="knn", bindings=bindings)
        self.launch = rec.prepare(dict(scene=self.scene, points=self.points.ndarray, radius=self.radius.ndarray,
                                       result=self.result.ndarray, stats=self.stats))
        owners.callback(self.launch.close)
        self.launch.initialize()

    def upload(self, points):
        with ti.interop.torch_access((self.points, self.radius)) as (p, radius):
            points.record_stream(torch.cuda.current_stream(points.device))
            p.copy_(points)
            radius.copy_(radius_for(points, self.occupancy, self.sampled))

    def create_geometry(self, count):
        return (ti.ndarray(ti.f32, (count, 6)),)

    def create_blas(self, ray):
        return ray.AabbBLAS(*self.geometry)

    def proxies(self):
        make_bounds(self.points.ndarray, self.radius.ndarray, self.geometry[0])

    def update(self, refit):
        self.proxies()
        if refit:
            self.blas.refit(self.geometry[0])
            self.scene.refit()
        else:
            self.blas.build(*self.geometry)
            self.scene.build()

    def fetch(self):
        with self.result.torch_access() as value:
            return value.clone()

    def query(self):
        self.launch.run()
        if not self.serial:
            finish_sparse(self.points.ndarray, self.stats, self.result.ndarray, self.lanes)

    def distances(self, points, refit):
        self.upload(points)
        self.update(refit)
        self.query()
        return self.fetch()


_workspace = ContextVar("gswarp_ray_knn_workspace", default=None)


@contextmanager
def ray_knn_workspace():
    """Reuse Vulkan storage and pipeline for consecutive fixed-size distCUDA2 calls."""
    with ExitStack() as owners:
        state = {}
        token = _workspace.set((state, owners))
        try:
            yield
        finally:
            _workspace.reset(token)


def distances(points):
    device = points.device if points.is_cuda else torch.device("cuda", torch.cuda.current_device())
    with execution_context(torch.device("cpu"), execution_arch="vulkan"), torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Vulkan ray KNN requires eager Torch CUDA execution")
        runtime = ti.lang.impl
        key = (len(points), device, runtime.runtime_generation())
        p = points.detach().to(device)
        with ExitStack() as local:
            scope = _workspace.get()
            state, owners = scope if scope is not None else ({}, local)
            if state.get("key") != key:
                if not hasattr(ti.hardware.ray, "AabbBLAS") or not hasattr(runtime.get_runtime().prog, "_vulkan_aabb_blas_build"):
                    raise RuntimeError("Vulkan ray KNN requires Forge AabbBLAS support")
                if not ti.hardware.ray.is_available() or not ti.hardware.ray.is_program_available():
                    raise RuntimeError("Vulkan ray KNN requires ray queries and ray tracing pipelines")
                diag = json.loads(runtime.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
                lanes = 32 if diag["subgroup_size"] == 32 and ti.simt.subgroup.is_shuffle_supported("shuffle_xor") else 1
                with ExitStack() as replacement:
                    plan = _RaySearch(p, replacement, lanes=lanes)
                    state.clear()
                    owners.close()
                    owners.enter_context(replacement.pop_all())
                state.update(key=key, plan=plan)
                plan.query()
                result = plan.fetch()
            else:
                result = state["plan"].distances(p, refit=False)
            return result.to(points.device)
