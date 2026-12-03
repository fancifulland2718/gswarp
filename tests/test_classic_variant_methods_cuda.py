"""Focused CUDA contracts for classic 3DGS method providers."""

from __future__ import annotations

import math
import unittest

import torch

from gswarp.methods.generated_3dgs import rasterize_gaussians as rasterize_generated
from gswarp.methods.mip_3dgs import (
    MipGaussianRasterizationSettings,
    rasterize_gaussians as rasterize_mip,
)
from gswarp.methods.twodgs import (
    TwoDGaussianRasterizationSettings,
    rasterize_surfels,
)
from gswarp.rasterizer import (
    GaussianRasterizationSettings, get_compute_depth, rasterize_gaussians, set_compute_depth,
)


CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda:0")


def _settings(*, mip_filter: float | None = None):
    common = dict(
        image_height=16,
        image_width=16,
        tanfovx=1.0,
        tanfovy=1.0,
        bg=torch.tensor((0.05, 0.15, 0.25), dtype=torch.float32, device=DEVICE),
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, dtype=torch.float32, device=DEVICE),
        projmatrix=torch.eye(4, dtype=torch.float32, device=DEVICE),
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device=DEVICE),
        prefiltered=False,
        auto_tune=False,
        auto_tune_verbose=False,
        binning_sort_mode="warp_depth_stable_tile",
    )
    if mip_filter is None:
        return GaussianRasterizationSettings(**common)
    return MipGaussianRasterizationSettings(**common, filter_variance=mip_filter)


def _twod_settings() -> TwoDGaussianRasterizationSettings:
    return TwoDGaussianRasterizationSettings(
        image_height=16,
        image_width=16,
        tanfovx=1.0,
        tanfovy=1.0,
        bg=torch.tensor((0.05, 0.15, 0.25), dtype=torch.float32, device=DEVICE),
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, dtype=torch.float32, device=DEVICE),
        projmatrix=torch.eye(4, dtype=torch.float32, device=DEVICE),
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device=DEVICE),
        prefiltered=False,
        auto_tune=False,
        auto_tune_verbose=False,
        binning_sort_mode="warp_depth_stable_tile",
        filter_radius=1.0,
        near_plane=0.2,
        far_plane=100.0,
    )


def _inputs(count: int = 4):
    means3d = torch.tensor(
        ((-0.20, -0.10, 2.0), (0.15, -0.05, 2.2), (-0.05, 0.20, 2.4), (0.22, 0.18, 2.7)),
        dtype=torch.float32,
        device=DEVICE,
    )[:count].clone().requires_grad_(True)
    means2d = torch.zeros((count, 3), dtype=torch.float32, device=DEVICE, requires_grad=True)
    colors = torch.tensor(
        ((0.8, 0.1, 0.2), (0.2, 0.7, 0.1), (0.1, 0.3, 0.9), (0.8, 0.7, 0.2)),
        dtype=torch.float32,
        device=DEVICE,
    )[:count].clone().requires_grad_(True)
    opacity = torch.full((count, 1), 0.55, dtype=torch.float32, device=DEVICE, requires_grad=True)
    scales = torch.full((count, 3), 0.08, dtype=torch.float32, device=DEVICE, requires_grad=True)
    rotations = torch.zeros((count, 4), dtype=torch.float32, device=DEVICE)
    rotations[:, 0] = 1.0
    rotations.requires_grad_(True)
    empty = torch.empty((0,), dtype=torch.float32, device=DEVICE)
    return dict(
        means3D=means3d,
        means2D=means2d,
        sh=empty,
        colors_precomp=colors,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3Ds_precomp=empty,
    )


def _twod_inputs(count: int = 2):
    inputs = _inputs(count)
    return {
        "means3D": inputs["means3D"],
        "means2D": inputs["means2D"],
        "sh": inputs["sh"],
        "colors_precomp": inputs["colors_precomp"],
        "opacities": inputs["opacities"],
        "scales": inputs["scales"][:, :2].detach().clone().requires_grad_(True),
        "rotations": inputs["rotations"],
    }


def _perspective_layers(opacities):
    data = _twod_inputs(len(opacities))
    settings = _twod_settings()
    with torch.no_grad():
        z = torch.arange(2, 2 + len(opacities), device=DEVICE)
        data["means3D"][:, 2] = z
        data["means3D"][:, :2] = z[:, None] / 16  # all centers project to (8, 8)
        data["opacities"][:, 0] = torch.tensor(opacities, device=DEVICE)
        settings.projmatrix[3, 3] = 0
        settings.projmatrix[2, 3] = 1  # clip w = view z
    return data, settings


def _loss(outputs):
    color, _radii, meta = outputs
    return color.square().mean() + meta.alpha.mean() + 0.01 * meta.depth.mean()


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA is required")
class ClassicMethodCudaTests(unittest.TestCase):
    def test_retained_mip_graph_replays_original_filter_and_options(self):
        self.addCleanup(set_compute_depth, get_compute_depth())
        set_compute_depth(True)
        inputs = _inputs()
        leaves = tuple(value for value in inputs.values() if value.requires_grad)
        settings = _settings(mip_filter=1.0)
        output = rasterize_mip(**inputs, raster_settings=settings)
        loss = _loss(output)
        first = torch.autograd.grad(loss, leaves, retain_graph=True)
        # Exercise a different filter and workspace before reusing the first graph.
        set_compute_depth(False)
        other = _loss(rasterize_mip(**inputs, raster_settings=_settings(mip_filter=0.0)))
        torch.autograd.grad(other, leaves)
        second = torch.autograd.grad(loss, leaves)
        for actual, expected in zip(second, first):
            torch.testing.assert_close(actual, expected, atol=5e-7, rtol=3e-5)

    def test_generated_adapter_preserves_upstream_gradient(self) -> None:
        inputs = _inputs()
        displacement = torch.nn.Parameter(torch.full_like(inputs["means3D"], 0.01))
        outputs = rasterize_generated(
            **(inputs | {"means3D": inputs["means3D"] + displacement}),
            raster_settings=_settings(),
        )
        _loss(outputs).backward()
        self.assertIsNotNone(displacement.grad)
        self.assertTrue(torch.isfinite(displacement.grad).all())
        self.assertGreater(float(displacement.grad.abs().sum()), 0.0)

    def test_generated_adapter_matches_baseline_outputs_and_gradients(self) -> None:
        baseline_inputs = _inputs()
        baseline = rasterize_gaussians(**baseline_inputs, raster_settings=_settings())
        _loss(baseline).backward()
        generated_inputs = _inputs()
        generated = rasterize_generated(**generated_inputs, raster_settings=_settings())
        _loss(generated).backward()
        torch.testing.assert_close(generated[0], baseline[0], rtol=2.0e-5, atol=2.0e-5)
        torch.testing.assert_close(generated[2].alpha, baseline[2].alpha, rtol=2.0e-5, atol=2.0e-5)
        torch.testing.assert_close(generated[2].depth, baseline[2].depth, rtol=2.0e-5, atol=2.0e-5)
        for name in ("means3D", "means2D", "colors_precomp", "opacities", "scales", "rotations"):
            torch.testing.assert_close(generated_inputs[name].grad, baseline_inputs[name].grad, rtol=3.0e-4, atol=3.0e-5)

    def test_mip_zero_filter_matches_baseline_and_filtered_gradients_are_finite(self) -> None:
        baseline_inputs = _inputs()
        baseline = rasterize_gaussians(**baseline_inputs, raster_settings=_settings())
        baseline_loss = _loss(baseline)
        baseline_loss.backward()

        mip_inputs = _inputs()
        mip_zero = rasterize_mip(**mip_inputs, raster_settings=_settings(mip_filter=0.0))
        torch.testing.assert_close(mip_zero[0], baseline[0], rtol=2.0e-5, atol=2.0e-5)
        torch.testing.assert_close(mip_zero[2].alpha, baseline[2].alpha, rtol=2.0e-5, atol=2.0e-5)
        _loss(mip_zero).backward()
        torch.testing.assert_close(mip_inputs["means3D"].grad, baseline_inputs["means3D"].grad, rtol=3.0e-4, atol=3.0e-5)

        filtered_inputs = _inputs()
        filtered = rasterize_mip(**filtered_inputs, raster_settings=_settings(mip_filter=0.25))
        _loss(filtered).backward()
        for name in ("means3D", "means2D", "colors_precomp", "opacities", "scales", "rotations"):
            self.assertTrue(torch.isfinite(filtered_inputs[name].grad).all(), name)

    def test_twodgs_raysplat_outputs_and_gradients_are_finite(self) -> None:
        inputs = _twod_inputs()
        result = rasterize_surfels(**inputs, raster_settings=_twod_settings())
        self.assertEqual(tuple(result.color.shape), (3, 16, 16))
        self.assertEqual(tuple(result.normal.shape), (3, 16, 16))
        self.assertEqual(tuple(result.distortion.shape), (1, 16, 16))
        self.assertEqual(tuple(result.median_depth.shape), (1, 16, 16))
        self.assertTrue(torch.isfinite(result.color).all())
        self.assertTrue(torch.isfinite(result.alpha).all())

        loss = (
            result.color.square().mean()
            + result.alpha.mean()
            + 0.01 * result.depth.mean()
            + 0.001 * result.normal.square().mean()
            + 0.001 * result.distortion.mean()
        )
        loss.backward()
        for name in ("means3D", "means2D", "colors_precomp", "opacities", "scales", "rotations"):
            self.assertIsNotNone(inputs[name].grad, name)
            self.assertTrue(torch.isfinite(inputs[name].grad).all(), name)

    def test_surfel_off_center_ray_intersects_tilted_plane(self):
        data, settings = _perspective_layers([0.4])
        angle = 0.55
        with torch.no_grad():
            data["rotations"][0] = torch.tensor(
                [math.cos(angle / 2), 0, math.sin(angle / 2), 0], device=DEVICE
            )
        result = rasterize_surfels(**data, raster_settings=settings)
        normal = torch.tensor([math.sin(angle), 0, math.cos(angle)], device=DEVICE)
        ray = torch.tensor([1.5 / 8, 0.5 / 8, 1.0], device=DEVICE)
        expected = normal.dot(data["means3D"][0]) / normal.dot(ray)
        depth = result.median_depth[0, 8, 9]
        self.assertGreater(result.alpha[0, 8, 9].item(), 0)
        torch.testing.assert_close(depth, expected)
        gradient, = torch.autograd.grad(depth, data["means3D"])
        torch.testing.assert_close(gradient[0], normal / normal.dot(ray), rtol=2e-5, atol=2e-5)

    def test_surfel_median_and_termination_only_use_accepted_layers(self):
        for opacities, weights, median in (
            ([0.0], [0.0], 0.0),
            ([0.15, 0.0], [0.15, 0.0], 2.0),
            ([0.9, 0.99, 0.99, 0.1], [0.9, 0.099, 0.0, 0.0], 2.0),
        ):
            with self.subTest(opacities=opacities):
                data, settings = _perspective_layers(opacities)
                result = rasterize_surfels(**data, raster_settings=settings)
                self.assertAlmostEqual(result.alpha[0, 8, 8].item(), sum(weights), places=6)
                self.assertEqual(result.median_depth[0, 8, 8].item(), median)
                self.assertTrue((result.median_depth[result.alpha == 0] == 0).all())
                color_grad, = torch.autograd.grad(result.color[0, 8, 8], data["colors_precomp"])
                torch.testing.assert_close(color_grad[:, 0], torch.tensor(weights, device=DEVICE))

    def test_surfel_singular_footprint_has_finite_zero_gradient(self):
        data, settings = _perspective_layers([0.5])
        with torch.no_grad():
            data["scales"][0, 0] = 0
        result = rasterize_surfels(**data, raster_settings=settings)
        self.assertEqual(result.radii.item(), 0)
        grads = torch.autograd.grad(
            result.conic_2D.sum() + result.color.sum(), (data["means3D"], data["scales"])
        )
        for g in grads:
            torch.testing.assert_close(g, torch.zeros_like(g))

    def test_surfel_sh3_matches_standard_single_particle_radiance_and_gradient(self):
        data, settings = _perspective_layers([0.4])
        settings = settings._replace(sh_degree=3, bg=torch.zeros_like(settings.bg))
        data["sh"] = torch.linspace(-0.04, 0.07, 48, device=DEVICE).view(1, 16, 3).requires_grad_()
        data["colors_precomp"] = torch.empty(0, device=DEVICE)
        surfel = rasterize_surfels(**data, raster_settings=settings)
        base = _inputs(1)
        base.update({k: data[k] for k in ("means3D", "sh", "colors_precomp", "opacities")})
        standard_settings = _settings()._replace(sh_degree=3, bg=settings.bg, projmatrix=settings.projmatrix)
        color, _, meta = rasterize_gaussians(**base, raster_settings=standard_settings)
        # With one particle and black background, RGB / alpha equals emitted radiance.
        actual = surfel.color[:, 8, 8] / surfel.alpha[0, 8, 8]
        expected = color[:, 8, 8] / meta.alpha[0, 8, 8]
        torch.testing.assert_close(actual, expected)
        actual_grad, = torch.autograd.grad(actual.sum(), data["sh"])
        expected_grad, = torch.autograd.grad(expected.sum(), data["sh"])
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
