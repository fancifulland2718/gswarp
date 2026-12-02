"""Export forward and adjoint errors for the small source-checkout CUDA fixtures."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

# Run from a source checkout. Reuse the actual regression cases and loss weights.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_classic_variant_methods_cuda import (
    _settings,
    _twod_inputs,
    _twod_settings,
)
from test_forge_cuda import dsl, scene, settings

from gswarp import distCUDA2, fused_ssim, rasterize_gaussians, rasterizer_flow
from gswarp.methods.generated_3dgs import rasterize_gaussians as generated
from gswarp.methods.mip_3dgs import rasterize_gaussians as mip
from gswarp.methods.twodgs import rasterize_surfels


def error(actual, reference):
    if not actual.is_floating_point():
        return {"mismatches": int((actual != reference).sum())}
    a, b = actual.detach().flatten().double(), reference.detach().flatten().double()
    if not a.numel():
        return {"numel": 0}
    delta = a - b
    norm = float(b.norm())
    resolved = float(b.abs().max()) > 1e-7
    return {
        "max_abs": float(delta.abs().max()),
        "ref_max_abs": float(b.abs().max()),
        "relative_l2": float(delta.norm()) / norm if resolved else None,
        "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        if resolved and float(a.norm()) > 1e-12
        else None,
    }


def measure(render, data, config, flat=False):
    result = render(**data, raster_settings=config)
    if not flat:
        result = (result[0], result[1], *result[2])
    loss = sum(
        (x * torch.cos(torch.arange(x.numel(), device=x.device)).reshape_as(x)).sum()
        for x in result
        if x.requires_grad
    )
    params = {k: v for k, v in data.items() if v.requires_grad}
    gradients = dict(zip(params, torch.autograd.grad(loss, tuple(params.values())), strict=True))
    return [x.detach().clone() for x in result], gradients


def raster_pair(render, data, config, names, flat=False):
    with dsl("warp"):
        expected, grad_expected = measure(render, data, config, flat)
    with dsl("forge"):
        outputs, grads = measure(render, data, config, flat)
    return {
        "outputs": {k: error(a, b) for k, a, b in zip(names, outputs, expected, strict=True)},
        "gradients": {k: error(a, grad_expected[k]) for k, a in grads.items()},
    }


def native_raster(data, config):
    from diff_gaussian_rasterization import rasterize_gaussians as native

    params = {k: v for k, v in data.items() if v.requires_grad}
    with dsl("forge"):
        a, r, _ = rasterize_gaussians(**data, raster_settings=config)
    b, ref_r, _ = native(**data, raster_settings=config)
    weights = torch.cos(torch.arange(a.numel(), device=a.device)).reshape_as(a)
    ga, gb = (torch.autograd.grad(x, tuple(params.values()), weights) for x in (a, b))
    return {
        "color": error(a, b),
        "radii": error(r, ref_r),
        "gradients": {k: error(x, y) for k, x, y in zip(params, ga, gb, strict=True)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    standard = ("color", "radii", "depth", "alpha", "proj", "conic", "footprint")
    cases = {}
    config = settings()._replace(scale_modifier=1.2)
    config.viewmatrix[:2, :2] = torch.tensor([[0.8, 0.6], [-0.6, 0.8]], device="cuda")
    config.projmatrix[2, 3] = 0.4
    for sh in (False, True):
        for cov in (False, True):
            data = scene(sh, cov)
            name = f"standard_sh{int(sh)}_cov{int(cov)}"
            cases[name] = raster_pair(rasterize_gaussians, data, config, standard)
            if not cov and importlib.util.find_spec("diff_gaussian_rasterization"):
                cases[name]["native_at_modifier_1"] = native_raster(
                    data, config._replace(scale_modifier=1.0)
                )
    cases["generated"] = raster_pair(generated, scene(count=31), _settings(), standard)
    cases["mip"] = raster_pair(mip, scene(count=31), _settings(mip_filter=1.25), standard)
    cases["surfel"] = raster_pair(
        rasterize_surfels,
        _twod_inputs(),
        _twod_settings(),
        (*standard[:4], "normal", "distortion", "median_depth", *standard[4:]),
        True,
    )
    flow = rasterizer_flow
    config = flow.GaussianRasterizationSettings(**settings()._asdict())
    old_k = flow.get_flow_topk()
    try:
        flow.set_flow_topk(3)
        for grad in (True, False):
            for aux in (True, False):
                cases[f"flow_grad{int(grad)}_aux{int(aux)}"] = raster_pair(
                    flow.rasterize_gaussians,
                    scene(sh=True, cov=aux),
                    config._replace(enable_flow_grad=grad, compute_flow_aux=aux),
                    (*standard, "ids", "weights", "offsets"),
                    True,
                )
    finally:
        flow.set_flow_topk(old_k)
    torch.manual_seed(304)
    x = torch.rand(2, 3, 32, 25, device="cuda", requires_grad=True)
    y = torch.rand_like(x)
    for pad in ("same", "valid"):
        with dsl("forge"):
            a = fused_ssim(x, y, pad)
        with dsl("warp"):
            b = fused_ssim(x, y, pad)
        ga, gb = (torch.autograd.grad(item, x)[0] for item in (a, b))
        entry = cases[f"ssim_{pad}"] = {"value": error(a, b), "gradient": error(ga, gb)}
        if importlib.util.find_spec("fused_ssim"):
            from fused_ssim import fused_ssim as native

            c = native(x, y, pad)
            entry["native_value"], entry["native_gradient"] = (
                error(a, c),
                error(ga, torch.autograd.grad(c, x)[0]),
            )
    pts = torch.randn(1029, 3, device="cuda")
    with dsl("warp"):
        b = distCUDA2(pts)
    for method in ("morton", "sweep"):
        with dsl("forge"), patch.dict("os.environ", GSWARP_FORGE_KNN=method):
            a = distCUDA2(pts)
        entry = cases["knn_" + method] = {"warp": error(a, b)}
        if importlib.util.find_spec("simple_knn"):
            from simple_knn._C import distCUDA2 as native_knn

            entry["native"] = error(a, native_knn(pts))
    args.output.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
