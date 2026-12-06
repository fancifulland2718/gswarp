"""Check matching public operators across independent DSL/device processes."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ("warp-cuda", "forge-cuda", "forge-cpu", "forge-vulkan", "warp-cpu")
SCHEDULES = ("forge-cuda-pixel", "forge-cuda-global", "forge-vulkan-global")


def operations(device, raster_sort=None):
    from gswarp import (
        GaussianRasterizationSettings,
        distCUDA2,
        fused_ssim,
        rasterize_gaussians,
    )
    from gswarp import rasterizer_flow as flow
    from gswarp.methods import generated_3dgs, mip_3dgs, twodgs

    torch.manual_seed(77)
    n = 83

    def leaf(t):
        return t.to(device).requires_grad_()

    means = torch.randn(n, 3) * 0.24
    means[:, 2] += 2
    means[2:7, 2] = 2.0  # Exact depth ties exercise stable emission order.
    means[::9, 2] = -1
    empty = torch.empty(0, device=device)
    inputs = {
        "means3D": leaf(means),
        "means2D": leaf(torch.zeros(n, 3)),
        "colors_precomp": leaf(torch.rand(n, 3)),
        "opacities": leaf(torch.rand(n, 1) * 0.67),
        "scales": leaf(torch.rand(n, 3) * 0.09 + 0.04),
        "rotations": leaf(torch.nn.functional.normalize(torch.randn(n, 4))),
        "cov3Ds_precomp": empty,
        "sh": empty,
    }
    common = {
        "image_height": 35,
        "image_width": 49,
        "tanfovx": 1.0,
        "tanfovy": 1.0,
        "bg": torch.tensor([0.17, 0.38, 0.2], device=device),
        "scale_modifier": 1.0,
        "viewmatrix": torch.eye(4, device=device),
        "projmatrix": torch.eye(4, device=device),
        "sh_degree": 0,
        "campos": torch.zeros(3, device=device),
        "prefiltered": False,
        "auto_tune": False,
        "binning_sort_mode": raster_sort or "warp_depth_stable_tile",
    }
    geom = ("color", "radii", "depth", "alpha", "projection", "conic", "footprint")

    def raster(fn, cfg, args, names=geom):
        result = fn(**args, raster_settings=cfg)
        if len(result) == 3:
            result = (result[0], result[1], *result[2])
        out = dict(zip(names, result, strict=True))
        loss = sum(v.mean() for v in result[:7] if v.requires_grad)
        params = {k: v for k, v in args.items() if v.requires_grad}
        grads = torch.autograd.grad(loss, tuple(params.values()))
        out.update(zip(("grad_" + k for k in params), grads, strict=True))
        return out

    config = GaussianRasterizationSettings(**common)
    yield "standard", lambda: raster(rasterize_gaussians, config, inputs)
    # Cropped from the dual-GPU binning fixture. Before ceil, the float64
    # reference radius is 14.00000635; losing its fractional part drops a tile row.
    boundary = {k: v[:1].detach() for k, v in inputs.items()}
    boundary.update(
        means3D=torch.tensor([[0.0611166358, -0.3168080151, 2.6775312424]], device=device),
        scales=torch.tensor([[0.0619158633, 0.0637159869, 0.0909184888]], device=device),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device),
        opacities=torch.tensor([[0.67810476]], device=device),
    )
    boundary_settings = config._replace(image_height=384, image_width=384)

    def radius_boundary():
        color, radii, _ = rasterize_gaussians(**boundary, raster_settings=boundary_settings)
        return {"color": color, "radii": radii}

    yield "radius_boundary", radius_boundary
    cov = torch.tensor([0.019, 0.001, -0.001, 0.016, 0.002, 0.01]).repeat(n, 1)
    sh_cov = inputs | {
        "scales": empty,
        "rotations": empty,
        "cov3Ds_precomp": leaf(cov),
        "colors_precomp": empty,
        "sh": leaf(torch.randn(n, 16, 3)),
    }
    for sort in ("torch", "warp_radix"):
        cfg = config._replace(binning_sort_mode=raster_sort or sort, sh_degree=3)
        yield "standard_sh_cov_" + sort, lambda cfg=cfg: raster(rasterize_gaussians, cfg, sh_cov)
    yield "generated", lambda: raster(generated_3dgs.rasterize_gaussians, config, inputs)
    cfg_mip = mip_3dgs.MipGaussianRasterizationSettings(**common, filter_variance=1.25)
    yield "mip", lambda: raster(mip_3dgs.rasterize_gaussians, cfg_mip, inputs)
    cfg_flow = flow.GaussianRasterizationSettings(
        **common, enable_flow_grad=True, compute_flow_aux=True
    )
    yield (
        "flow",
        lambda: raster(
            flow.rasterize_gaussians, cfg_flow, inputs, (*geom, "ids", "weights", "offsets")
        ),
    )

    surfels = {
        k: (v[:4].detach().requires_grad_(v.requires_grad) if v.numel() else v)
        for k, v in inputs.items()
        if k != "cov3Ds_precomp"
    }
    surfels["scales"] = surfels["scales"][:, :2].detach().requires_grad_()
    cfg_2d = twodgs.TwoDGaussianRasterizationSettings(
        **(common | {"image_height": 16, "image_width": 16})
    )
    names = (*geom[:4], "normal", "distortion", "median_depth", *geom[4:])
    yield "surfel", lambda: raster(twodgs.rasterize_surfels, cfg_2d, surfels, names)

    x = leaf(torch.rand(1, 3, 33, 29).transpose(2, 3))
    y = torch.rand(1, 3, 29, 33).to(device)

    def ssim(padding):
        loss = fused_ssim(x, y, padding)
        return {"value": loss, "gradient": torch.autograd.grad(loss, x)[0]}

    for padding in ("same", "valid"):
        yield "ssim_" + padding, lambda padding=padding: ssim(padding)

    points = torch.rand(1029, 6)[:, ::2]
    points[:, 0] = 0
    points[1:5] = points[0].clone()
    points = points.to(device)
    for method in ("sweep", "morton"):
        os.environ["GSWARP_FORGE_KNN"] = method
        yield (
            ("knn_default" if method == "sweep" else "knn_morton"),
            lambda: {"distance": distCUDA2(points)},
        )


def run_case(target, repeats, directory, storage=None):
    sys.path.insert(0, str(ROOT))
    dsl, arch, *schedule = target.split("-")
    os.environ.update(
        GSWARP_DSL=dsl,
        GSWARP_ARCH=arch,
        GSWARP_WARP_BACKEND="stable",
        GSWARP_COMPUTE_DEPTH="1",
        GSWARP_FLOW_TOPK="20",
    )
    os.environ["GSWARP_FORGE_RASTER"] = "pixel" if schedule else "auto"
    raster_sort = "global_depth" if schedule == ["global"] else None
    torch.set_num_threads(4)
    device = storage or ("cuda" if arch == "cuda" else "cpu")
    results, times = {}, {}
    for name, call in operations(device, raster_sort):
        out = call()
        if any(t.device.type != device for t in out.values()):
            raise AssertionError(f"{target}/{name} returned a value or gradient outside caller storage {device}")
        if name == "radius_boundary" and out["radii"].item() != 15:
            raise AssertionError("The float64 boundary radius rounds up to 15")
        results[name] = {k: t.detach().cpu().clone() for k, t in out.items()}
        for _ in range(3):
            call()
        if device == "cuda":
            torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            call()
            if device == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) / 1e6)
        times[name] = statistics.median(samples)
    details = {}
    if dsl == "forge":
        import taichi_forge as ti

        from gswarp._internal.backends.forge.runtime import last_transport, resolve_target

        torch_execution = resolve_target(torch.device(device)).device.type
        details["tensor_transport"] = last_transport()
        actual = ti.lang.impl.get_runtime().prog.config().arch
        if actual != getattr(ti, arch):
            raise RuntimeError(f"Requested {arch}, Forge ran on {actual.name}")
        active = actual.name
        if arch == "vulkan":
            from unittest.mock import patch

            diagnostics = ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()
            details["physical_device"] = json.loads(diagnostics["device_json"])
            # Exercise native sort on the same fixture, including equal depth
            # keys, even though auto dispatch uses host sort at this size.
            details["native_sort_available"] = (
                ti.lang.impl.get_runtime().prog.vulkan_radix_sort_available()
            )
            if details["native_sort_available"] and raster_sort is None:
                with patch.dict(os.environ, GSWARP_FORGE_VULKAN_SORT="native"):
                    for name, call in operations(device):
                        if name.startswith("standard") or name == "flow":
                            compare({name: call()}, {name: results[name]})
    else:
        import warp as wp

        active = str(wp.get_device(arch))
        torch_execution = arch
    # The shared surfel stages use Torch on the eager binding device.
    # Other entries identify the main compute provider and may also use Torch helpers.
    details["torch_input_device"] = device
    details["operator_execution"] = {
        name: {"provider": "torch", "device": torch_execution}
        if name == "surfel" else {"provider": dsl, "device": arch}
        for name in times
    }
    torch.save(results, directory / (target + ".pt"))
    (directory / (target + ".json")).write_text(
        json.dumps({"active_device": active, "median_ms": times, **details})
    )


def compare(actual, expected):
    result = {}
    for case, ref in expected.items():
        errors = {}
        for field, b in ref.items():
            a = actual[case][field].detach().to(b.device)
            torch.testing.assert_close(
                a,
                b,
                atol=2e-5 if b.is_floating_point() else 0,
                rtol=3e-5 if b.is_floating_point() else 0,
                msg=lambda msg, label=f"{case}/{field}": f"{label}: {msg}",
            )
            if b.is_floating_point():
                a, b = a.double(), b.double()
                delta = a - b
                errors[field] = {
                    "max_abs": float(delta.abs().max()),
                    "relative_l2": float(delta.norm() / b.norm()) if b.abs().max() > 1e-7 else None,
                }
            else:
                errors[field] = {"mismatches": int((a != b).sum())}
        result[case] = errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices", choices=(*DEVICES, *SCHEDULES), nargs="+", default=DEVICES
    )
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--storage", choices=("cpu", "cuda"), help="Torch caller device for every target")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=(*DEVICES, *SCHEDULES), help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.worker:
        run_case(args.worker, args.repeats, args.directory, args.storage)
        return
    if args.output is None:
        parser.error("--output is required")
    reference = args.devices[0]
    report = {
        "reference": reference,
        "repeats": args.repeats,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "devices": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for target in args.devices:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    target,
                    "--directory",
                    tmp,
                    "--repeats",
                    str(args.repeats),
                    *(["--storage", args.storage] if args.storage else []),
                ],
                check=True,
            )
            data = torch.load(directory / (target + ".pt"), weights_only=True)
            if target == reference:
                expected = data
            row = json.loads((directory / (target + ".json")).read_text())
            row["errors"] = compare(data, expected)
            report["devices"][target] = row
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
