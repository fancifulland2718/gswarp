"""Measure exact three-neighbour search on an RTX GPU using Vulkan ray queries."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid

import torch
import taichi_forge as ti

from gswarp._internal.backends.forge import ray_knn


@ti.kernel
def make_proxies(p: ti.types.ndarray(ti.f32, ndim=2), radius: ti.types.ndarray(ti.f32, ndim=1),
                 vertices: ti.types.ndarray(ti.f32, ndim=2), indices: ti.types.ndarray(ti.i32, ndim=2)):
    for i in range(p.shape[0]):
        r = radius[0]
        for j in ti.static(range(3)):
            row = 3 * i + j
            indices[i, j] = row
            vertices[row, 0] = p[i, 0] + (j - 1) * 2.25 * r
            vertices[row, 1] = p[i, 1] + (2.6 if j == 1 else -1.3) * r
            vertices[row, 2] = p[i, 2]


def shader(procedural, serial):
    path = Path(ray_knn.__file__).with_name("shaders") / "knn_candidates.rgen"
    with tempfile.TemporaryDirectory() as directory:
        spv = Path(directory) / "knn.spv"
        defines = ["-DPROCEDURAL_BOUNDS=1"] if procedural else []
        if serial:
            defines.append("-DSERIAL_FALLBACK=1")
        subprocess.run([shutil.which("glslangValidator") or "glslangValidator", "-V", *defines, "--target-env", "vulkan1.2",
                        "-o", str(spv), str(path)], check=True)
        return spv.read_bytes()


class TriangleSearch(ray_knn._RaySearch):
    def create_geometry(self, count):
        return ti.ndarray(ti.f32, (3 * count, 3)), ti.ndarray(ti.i32, (count, 3))

    def create_blas(self, ray):
        return ray.TriangleBLAS(*self.geometry, opaque=False)

    def proxies(self):
        make_proxies(self.points.ndarray, self.radius.ndarray, *self.geometry)


def make_points(n, kind):
    generator = torch.Generator().manual_seed(714)
    p = torch.rand((n, 3), generator=generator)
    if kind == "sheet":
        p[:, 2] = 0
    elif kind == "line":
        p[:, 1:] = 0
    elif kind == "cluster":
        p[1:] = 0.15 * p[1:]
    elif kind == "ties":
        p = (8 * p).round()
        p[:min(5, n)] = p[0].clone()
    elif kind == "translated":
        p += torch.tensor([12345, -8192, 100000])
    return p


def check(points, actual):
    rows = torch.randperm(len(points), generator=torch.Generator().manual_seed(973))[:512]
    p = points.cpu().double()
    expected = []
    for batch in rows.split(32):
        d2 = (p[batch, None] - p[None, :]).square().sum(dim=-1)
        d2[torch.arange(len(batch)), batch] = torch.inf
        expected.append(d2.topk(3, largest=False).values.mean(dim=-1))
    ref = torch.cat(expected)
    got = actual.detach().cpu().double()[rows]
    torch.testing.assert_close(got, ref, rtol=3e-6, atol=1e-12)
    return (got - ref).abs().max().item()


def measure(cases, repeats, sync, seed):
    samples = {k: [] for k in cases}
    rng = random.Random(seed)
    for i in range(repeats + 4):
        order = list(cases)
        rng.shuffle(order)
        for name in order:
            sync()
            start = time.perf_counter_ns()
            cases[name]()
            sync()
            if i >= 4:
                samples[name].append((time.perf_counter_ns() - start) / 1e6)
    return {k: {"median_ms": statistics.median(v), "samples_ms": v} for k, v in samples.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--route", choices=("rt", "public-ray", "forge-cuda", "forge-vulkan", "warp-cuda", "simple-knn"), default="rt")
    ap.add_argument("--endpoint", choices=("cuda", "cpu"), default="cuda", help="Torch endpoint for the public ray route")
    ap.add_argument("--geometry", choices=("aabb", "triangle"), default="aabb")
    ap.add_argument("--occupancy", type=float, default=5)
    ap.add_argument("--global-radius", action="store_true", help="Internal RT control using only the full scene bounds")
    ap.add_argument("--serial-fallback", action="store_true")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--ply", type=Path, help="Draw a fixed sample without replacement from a PLY vertex cloud")
    ap.add_argument("--distribution", choices=("uniform", "sheet", "line", "ties", "cluster", "translated"), default="uniform")
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--order-seed", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.n < 4 or args.repeats < 1 or not 0 < args.occupancy < float("inf"):
        ap.error("requires at least four points and positive repeats")
    torch.set_num_threads(4)
    if args.ply:
        import numpy as np
        from plyfile import PlyData

        vertices = PlyData.read(args.ply)["vertex"]
        if args.n > len(vertices.data):
            ap.error("--n exceeds the PLY vertex count")
        rows = torch.randperm(len(vertices.data), generator=torch.Generator().manual_seed(714))[:args.n].numpy()
        points = torch.from_numpy(np.stack([vertices[axis][rows] for axis in "xyz"], axis=1).astype(np.float32))
    else:
        points = make_points(args.n, args.distribution)
    props = torch.cuda.get_device_properties(0)
    report = {"n": args.n, "distribution": args.distribution, "route": args.route, "device": props.name,
              "uuid": uuid.UUID(str(props.uuid)).hex, "order_seed": args.order_seed}
    if args.ply:
        report.update(distribution="ply", input=args.ply.name, source_vertices=len(vertices.data), sample_seed=714)
    if args.route == "rt":
        ti.init(arch=ti.vulkan, enable_fallback=False)
        device = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
        if device["device_uuid"] != report["uuid"]:
            raise RuntimeError("Vulkan and Torch CUDA require the same device UUID")
        def sync():
            ti.sync()
            torch.cuda.synchronize()
        with ExitStack() as owners:
            p = points.cuda()
            report["geometry"] = args.geometry
            report.update(occupancy=args.occupancy, serial_fallback=args.serial_fallback,
                          radius_policy="global" if args.global_radius else "sampled")
            if not args.serial_fallback and (device["subgroup_size"] != 32 or not ti.simt.subgroup.is_shuffle_supported("shuffle_xor")):
                raise RuntimeError("Parallel completion requires the qualified 32-lane shuffle path")
            cls = ray_knn._RaySearch if args.geometry == "aabb" else TriangleSearch
            code = shader(args.geometry == "aabb", args.serial_fallback)
            rt = cls(p, owners, occupancy=args.occupancy, serial=args.serial_fallback,
                     shader_code=code, sampled=not args.global_radius)
            rt.query()
            report["static_max_error"] = check(points, rt.fetch())
            moved = p.roll(1, dims=0) + torch.tensor([0.125, -0.25, 0.5], device=p.device)
            report["refit_max_error"] = check(moved, rt.distances(moved, True))
            report["build_max_error"] = check(p, rt.distances(p, False))
            counts = rt.stats.to_numpy()
            report["fallback_queries"] = int(counts[:, 1].sum())
            report["mean_candidates"] = float(counts[:, 0].mean())
            cases = {"resident_query": rt.query, "geometry_and_build": lambda: rt.update(False),
                     "geometry_and_refit": lambda: rt.update(True), "full_build": lambda: rt.distances(p, False),
                     "full_refit": lambda: rt.distances(p, True)}
            report["time"] = measure(cases, args.repeats, sync, args.order_seed)
    elif args.route == "public-ray":
        os.environ.update(GSWARP_DSL="forge", GSWARP_FORGE_ARCH="vulkan", GSWARP_FORGE_KNN="ray")
        from gswarp import distCUDA2
        from gswarp.forge import ray_knn_workspace
        report["endpoint"] = args.endpoint
        p = points.to(args.endpoint)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        cold = distCUDA2(p)
        torch.cuda.synchronize()
        report["first_call_ms"] = (time.perf_counter_ns() - start) / 1e6
        report["first_error"] = check(points, cold)
        report["time"] = measure({"ordinary": lambda: distCUDA2(p)}, args.repeats, torch.cuda.synchronize, args.order_seed)
        with ray_knn_workspace():
            report["workspace_error"] = check(points, distCUDA2(p))
            moved = (p * 0.75 + 0.125).roll(1, dims=0)
            report["updated_error"] = check(moved, distCUDA2(moved))
            report["time"].update(measure({"workspace_rebuild": lambda: distCUDA2(p)}, args.repeats,
                                          torch.cuda.synchronize, args.order_seed))
    elif args.route == "simple-knn":
        from simple_knn._C import distCUDA2

        p = points.cuda()
        report["cuda_max_error"] = check(points, distCUDA2(p))
        report["time"] = measure({"native": lambda: distCUDA2(p)}, args.repeats, torch.cuda.synchronize, args.order_seed)
    else:
        os.environ["GSWARP_DSL"], os.environ["GSWARP_FORGE_ARCH"] = args.route.split("-")
        from gswarp import distCUDA2
        p = points if args.route == "forge-vulkan" else points.cuda()
        def sync():
            if args.route.startswith("forge"):
                ti.sync()
            torch.cuda.synchronize()
        cases = {}
        for method in (("sweep", "morton") if args.route.startswith("forge") else ("morton",)):
            def run(method=method):
                os.environ["GSWARP_FORGE_KNN"] = method
                return distCUDA2(p)
            report[method + "_max_error"] = check(points, run())
            if args.route == "forge-vulkan":
                device = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
                if device["device_uuid"] != report["uuid"]:
                    raise RuntimeError("Vulkan baseline must use the same physical GPU as Torch CUDA")
            cases[method] = run
        report["time"] = measure(cases, args.repeats, sync, args.order_seed)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["median_ms"] for k, v in report["time"].items()})


if __name__ == "__main__":
    main()
