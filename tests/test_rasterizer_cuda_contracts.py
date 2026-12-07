"""CUDA regression tests for rasterizer public contracts and output gradients."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import math
import os
from threading import Barrier
import unittest
import weakref
from unittest.mock import patch

import torch
import warp as wp

import gswarp._stream as stream_interop
from gswarp._internal.backends.dsl import selected_dsl
from gswarp._rasterizer import (
    rasterize_gaussians as rasterize_standard_raw,
    rasterize_gaussians_backward as rasterize_standard_backward_raw,
)
from gswarp.rasterizer import (
    GaussianRasterizer as StandardRasterizer,
    GaussianRasterizationSettings as StandardSettings,
    clear_warp_caches as clear_standard_caches,
    get_compute_depth,
    get_warp_cache_report as get_standard_cache_report,
    get_tile_coverage_mode,
    rasterize_gaussians as rasterize_standard,
    set_compute_depth,
    set_tile_coverage_mode,
)
from gswarp.rasterizer_flow import (
    GaussianRasterizationSettings as FlowSettings,
    clear_warp_caches as clear_flow_caches,
    rasterize_gaussians as rasterize_flow,
)
from gswarp.methods.mip_3dgs import MipGaussianRasterizationSettings, rasterize_gaussians as rasterize_mip
from gswarp._internal.backends.warp.backward_kernels import _count_rgb_hits
from gswarp._internal.backends.warp.capabilities import detect_warp_features
from gswarp._internal.backends.warp.memory import (
    _C4_LAUNCH_CACHE_BWD_FUSED_PREPROCESS,
    _C4_LAUNCH_CACHE_RENDER_BWD,
    _C4_LAUNCH_CACHE_SH_V3,
)
from gswarp._internal.backends.warp.binning_kernels import (
    _duplicate_with_keys_warp_kernel,
    _duplicate_with_packed_keys_warp_kernel,
)
from gswarp._internal.backends.warp.constants import TILE_COVERAGE_ACCUTILE_SWEEP
from gswarp._internal.backends.warp.math_kernels import _count_covered_tiles_wp
from gswarp._internal.backends.warp.preprocess_ops import preprocess_gaussians


CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda:0")


@wp.kernel(enable_backward=False)
def _rgb_hit_counts(hits: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32)):
    lane = wp.tid()
    counts[lane] = _count_rgb_hits(hits[lane])


@wp.kernel
def _count_accutile_tiles_test_kernel(
    points_xy_image: wp.array(dtype=wp.vec2),
    radii: wp.array(dtype=wp.int32),
    conic_opacity: wp.array(dtype=wp.vec4),
    cov2d: wp.array(dtype=wp.vec3),
    grid_x: wp.int32,
    grid_y: wp.int32,
    counts_out: wp.array(dtype=wp.int32),
):
    idx = wp.tid()
    point = points_xy_image[idx]
    conic = conic_opacity[idx]
    cov = cov2d[idx]
    counts_out[idx] = _count_covered_tiles_wp(
        point[0],
        point[1],
        cov[0],
        cov[2],
        conic[0],
        conic[1],
        conic[2],
        conic[3],
        radii[idx],
        grid_x,
        grid_y,
        TILE_COVERAGE_ACCUTILE_SWEEP,
    )


def _empty() -> torch.Tensor:
    return torch.empty((0,), dtype=torch.float32, device=DEVICE)


def _settings(
    background: torch.Tensor, *, flow: bool = False, image_size: int = 16
):
    common = dict(
        image_height=image_size,
        image_width=image_size,
        tanfovx=1.0,
        tanfovy=1.0,
        bg=background,
        scale_modifier=1.0,
        viewmatrix=torch.eye(4, dtype=torch.float32, device=DEVICE),
        projmatrix=torch.eye(4, dtype=torch.float32, device=DEVICE),
        sh_degree=0,
        campos=torch.zeros(3, dtype=torch.float32, device=DEVICE),
        prefiltered=False,
        auto_tune=False,
        auto_tune_verbose=False,
    )
    return FlowSettings(**common, enable_flow_grad=False, compute_flow_aux=False) if flow else StandardSettings(**common)


def _inputs(means3d: torch.Tensor, *, scales: torch.Tensor | None = None, covariances: torch.Tensor | None = None):
    count = means3d.shape[0]
    if scales is None:
        scales = torch.full((count, 3), 0.5, dtype=torch.float32, device=DEVICE)
    if covariances is None:
        covariances = _empty()
    return dict(
        means3D=means3d,
        means2D=torch.zeros((count, 3), dtype=torch.float32, device=DEVICE, requires_grad=True),
        sh=_empty(),
        colors_precomp=torch.full((count, 3), 0.2, dtype=torch.float32, device=DEVICE),
        opacities=torch.full((count, 1), 0.8, dtype=torch.float32, device=DEVICE),
        scales=scales,
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=DEVICE).expand(count, -1).clone()
        if covariances.numel() == 0
        else _empty(),
        cov3Ds_precomp=covariances,
    )


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA is required for Warp rasterizer tests")
class RasterizerCUDAContractTests(unittest.TestCase):
    def test_rgb_write_threshold_counts_every_lane(self):
        # Include lane 31 and the exact boundary between direct and reduced writes.
        masks = [0, 1 << 31, 0x80010009, 0xC0010009, 0xFFFFFFFE, 0xFFFFFFFF]
        hits = torch.tensor([[int(mask >> i & 1) for i in range(32)] for mask in masks],
                            dtype=torch.int32, device=DEVICE)
        counts = torch.empty_like(hits)
        wp.launch(_rgb_hit_counts, dim=hits.numel(), block_dim=32,
                  inputs=[wp.from_torch(hits.flatten())], outputs=[wp.from_torch(counts.flatten())],
                  stream=wp.stream_from_torch(torch.cuda.current_stream(DEVICE)))
        expected = hits.sum(dim=1, keepdim=True, dtype=hits.dtype).expand_as(counts)
        torch.testing.assert_close(counts, expected, atol=0, rtol=0)

    def test_packed_rgb_candidate_uses_forward_options_and_caller_stream(self):
        from gswarp._internal.backends.warp import rgb_schedule
        from gswarp.rasterizer import get_runtime_tuning_report

        settings = _settings(torch.tensor([0.05, 0.1, 0.3], device=DEVICE), image_size=31)
        settings = settings._replace(image_height=19, auto_tune=True, auto_tune_verbose=False)
        data = _inputs(torch.tensor([[0.0, 0.0, 2.0]], device=DEVICE))
        leaves = [data[k].requires_grad_() for k in ("means3D", "colors_precomp", "opacities")]
        clear_standard_caches()
        self.addCleanup(clear_standard_caches)
        stream = torch.cuda.Stream(device=DEVICE)
        stream.wait_stream(torch.cuda.current_stream(DEVICE))
        with (
            torch.cuda.stream(stream),
            patch.object(rgb_schedule, "_has_measured_profile", return_value=True),
            patch.object(rgb_schedule, "_TRIAL_CLASSES", {(4, 1, 1)}),
        ):
            rgb = rasterize_standard(**data, raster_settings=settings)[0]
            fixed = rasterize_standard(**data, raster_settings=settings._replace(auto_tune=False))[0]
            weights = torch.arange(rgb.numel(), device=DEVICE).reshape_as(rgb) / rgb.numel()
            loss = (rgb * weights).sum()
            reference = torch.autograd.grad((fixed * weights).sum(), leaves)
            for block in (32, 128, 32):
                result = torch.autograd.grad(loss, leaves, retain_graph=True)
                report = get_runtime_tuning_report(DEVICE)["last_rgb_adjoint"]
                self.assertEqual(report["block_dim"], block, report)
                for actual, expected in zip(result, reference):
                    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        torch.cuda.current_stream(DEVICE).wait_stream(stream)

    def test_rgb_and_auxiliary_adjoints_on_one_live_graph(self):
        self.addCleanup(set_compute_depth, get_compute_depth())
        set_compute_depth(True)
        settings = _settings(torch.tensor([0.05, 0.1, 0.3], device=DEVICE), image_size=31)._replace(image_height=19)
        data = _inputs(torch.tensor([[0.0, 0.0, 2.0]], device=DEVICE))
        color = data["colors_precomp"].requires_grad_()
        opacity = data["opacities"].requires_grad_()
        # An odd rectangular frame exercises partial tiles. Vary the cotangent
        # across pixels so exchanging or omitting lanes changes the derivatives.
        generator = torch.Generator(device=DEVICE).manual_seed(617)
        weights = torch.rand((19, 31), device=DEVICE, generator=generator)
        rgb, _, aux = rasterize_standard(**data, raster_settings=settings)
        mass = (weights * aux.alpha.detach()).sum()
        color_loss = (rgb[0] * weights).sum()
        for include_aux in (False, True, False):
            loss = color_loss
            opacity_factor = color[0, 0].detach() - settings.bg[0]
            if include_aux:
                loss = loss + ((aux.depth + aux.alpha) * weights).sum()
                opacity_factor = opacity_factor + data["means3D"][0, 2] + 1.0
            dc, da = torch.autograd.grad(loss, (color, opacity), retain_graph=True)
            expected_color = torch.zeros_like(color)
            expected_color[0, 0] = mass
            torch.testing.assert_close(dc, expected_color, atol=2e-5, rtol=3e-5)
            torch.testing.assert_close(da, mass * opacity_factor / opacity.detach(), atol=2e-5, rtol=3e-5)

    def test_mixed_termination_across_cooperative_batches(self):
        count = 600
        background = torch.tensor([0.31, 0.07, 0.19], device=DEVICE)
        settings = _settings(background, image_size=15)._replace(image_height=13)
        means = torch.tensor([[0., 0., 2.]], device=DEVICE).expand(count, -1).contiguous()
        scales = torch.tensor([[0.66, 0.78, 0.5]], device=DEVICE).expand(count, -1).contiguous()
        inputs = _inputs(means, scales=scales)
        inputs["opacities"].fill_(0.5)
        colors = inputs["colors_precomp"].requires_grad_()
        self.addCleanup(set_compute_depth, get_compute_depth())
        set_compute_depth(True)
        rgb, _, meta = rasterize_standard(**inputs, raster_settings=settings)
        state = rgb.grad_fn.forward_state
        self.assertEqual(state.binning.num_rendered, count)

        # Each pixel sees a constant alpha along its sorted list of 600 identical
        # footprints. Its closed-form stop index is independent of GPU batching.
        center = state.preprocess.points_xy_image[0].detach().cpu().double()
        conic = state.preprocess.conic_opacity[0].detach().cpu().double()
        y, x = torch.meshgrid(torch.arange(13), torch.arange(15), indexing="ij")
        dx, dy = center[0] - x.double(), center[1] - y.double()
        power = -0.5 * (conic[0] * dx.square() + conic[2] * dy.square()) - conic[1] * dx * dy
        alpha = conic[3] * power.exp()
        last = (math.log(1e-4) / torch.log1p(-alpha)).floor().clamp(max=count).int()
        last[alpha < 1 / 255] = 0
        for active in (last == 0, (last > 0) & (last < 256), (last > 256) & (last < 512), last == count):
            self.assertTrue(active.any())
        self.assertTrue(torch.equal(state.n_contrib.cpu().reshape_as(last), last))
        transmittance = (1 - alpha).pow(last)
        expected_rgb = 0.2 * (1 - transmittance) + background.cpu()[:, None, None] * transmittance
        torch.testing.assert_close(rgb.detach().cpu(), expected_rgb.float(), atol=4e-6, rtol=4e-6)
        torch.testing.assert_close(meta.depth.detach().cpu()[0], (2 * (1 - transmittance)).float(), atol=5e-6, rtol=5e-6)
        torch.testing.assert_close(meta.alpha.detach().cpu()[0], (1 - transmittance).float(), atol=4e-6, rtol=4e-6)
        grad, = torch.autograd.grad(rgb[0, 6, 7], colors)
        # The centre accepts exactly 13 half-opacity contributions.
        expected = torch.zeros_like(grad)
        expected[:13, 0] = 0.5 ** torch.arange(1, 14, device=DEVICE)
        torch.testing.assert_close(grad, expected, atol=1e-6, rtol=1e-6)

    def test_retained_graphs_keep_their_own_input_gradient_masks(self):
        from gswarp._internal.backends.warp import backward_ops

        settings = _settings(torch.tensor([0.1, 0.2, 0.3], device=DEVICE), image_size=19)._replace(sh_degree=3)
        data = _inputs(torch.tensor([[0.2, -0.1, 2.0], [-0.1, 0.3, 2.4]], device=DEVICE))
        data["colors_precomp"] = _empty()
        data["sh"] = torch.linspace(-0.3, 0.5, 96, device=DEVICE).reshape(2, 16, 3)

        def graph(name):
            inputs = {k: v.detach().requires_grad_(k == name) for k, v in data.items()}
            rgb = rasterize_standard(**inputs, raster_settings=settings)[0]
            return rgb[1].sum(), inputs[name]

        with patch.object(backward_ops.rasterize_gaussians_backward_typed, "accepts_input_grad_mask", False):
            expected = [torch.autograd.grad(*graph(name))[0] for name in ("means3D", "sh")]
        with torch.autograd.graph.save_on_cpu():
            position = graph("means3D")
            appearance = graph("sh")
        for retain in (True, False):
            for pair, reference in ((appearance, expected[1]), (position, expected[0])):
                value, = torch.autograd.grad(*pair, retain_graph=retain)
                torch.testing.assert_close(value, reference, rtol=2e-5, atol=3e-5)

    def test_frozen_inputs_match_full_adjoint_on_side_stream(self):
        from gswarp._internal.backends.warp import backward_ops

        stream = torch.cuda.Stream(device=DEVICE)
        with torch.cuda.stream(stream):
            base = _settings(torch.tensor([0.1, 0.3, 0.2], device=DEVICE), image_size=19)
            methods = [(rasterize_standard, base, "stable"),
                       (rasterize_mip, MipGaussianRasterizationSettings(**base._asdict(), filter_variance=0.25), "stable")]
            if "bounded_radix" in detect_warp_features().capabilities:
                methods.append((rasterize_standard, base._replace(backward_mode="deterministic"), "advanced"))
            cases = [
                (3, ("sh",), "rgb"), (3, ("means3D",), "rgb"), (1, ("means3D",), "rgb"),
                (0, ("means3D",), "rgb"), (1, ("sh",), "rgb"), (3, ("opacities",), "rgb"),
                (3, ("means2D", "sh"), "rgb"), (3, ("scales", "rotations"), "rgb"),
                (3, ("means3D", "scales", "rotations"), "depth"), (3, ("sh",), "depth"),
                (3, ("opacities", "means2D"), "metadata"), (3, ("sh",), "metadata"),
                (3, ("sh", "scales"), "mixed"), (0, ("colors_precomp",), "mixed"),
                (0, ("cov3Ds_precomp",), "mixed"),
                (0, ("means3D", "cov3Ds_precomp"), "mixed"),
            ]
            for render, settings, backend in methods:
                for degree, active, loss_name in cases:
                    with self.subTest(backend=backend, method=render.__module__, active=active, loss=loss_name, degree=degree), patch.dict(os.environ, GSWARP_WARP_BACKEND=backend):
                        points = torch.tensor([[0.3, 0.2, 2.1], [-0.2, 0.1, 2.4], [0.1, 0.2, -1.]], device=DEVICE)
                        data = _inputs(points)
                        if "cov3Ds_precomp" in active:
                            data["scales"] = data["rotations"] = _empty()
                            data["cov3Ds_precomp"] = torch.tensor([[.2, .02, .01, .15, 0, .1]], device=DEVICE).repeat(3, 1)
                        elif "colors_precomp" not in active:
                            data["colors_precomp"] = _empty()
                            data["sh"] = torch.linspace(-0.35, 0.6, 3 * 16 * 6, device=DEVICE).view(3, 16, 6)[:, :, ::2]
                        data = {k: v.detach().requires_grad_(k in active) for k, v in data.items()}
                        leaves = tuple(data[k] for k in active)

                        def evaluate():
                            rgb, _, meta = render(**data, raster_settings=settings._replace(sh_degree=degree))
                            sums = {"rgb": lambda: rgb[1].sum(), "depth": lambda: meta.depth.sum(),
                                    "metadata": lambda: meta.proj_2D.sum() + meta.conic_2D_inv.sum(),
                                    "mixed": lambda: rgb.sum() + meta.depth.sum() + meta.alpha.sum() + meta.conic_2D.sum()}
                            return torch.autograd.grad(sums[loss_name](), leaves)

                        with patch.object(backward_ops.rasterize_gaussians_backward_typed, "accepts_input_grad_mask", False):
                            reference = evaluate()
                        for actual, expected in zip(evaluate(), reference):
                            self.assertTrue(torch.isfinite(actual).all())
                            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-5)
        stream.synchronize()

    def test_missing_output_gradients_match_explicit_zeros(self):
        self.addCleanup(set_compute_depth, get_compute_depth())
        set_compute_depth(True)
        bg = torch.tensor([0.1, 0.3, 0.2], device=DEVICE)
        base = _settings(bg, image_size=19)
        mip = MipGaussianRasterizationSettings(**base._asdict(), filter_variance=0.25)
        methods = [(rasterize_standard, base, "stable"), (rasterize_mip, mip, "stable")]
        if "bounded_radix" in detect_warp_features().capabilities:
            methods.append((rasterize_standard, base._replace(backward_mode="deterministic"), "advanced"))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for render, settings, backend in methods:
                with patch.dict(os.environ, GSWARP_WARP_BACKEND=backend):
                    data = _inputs(torch.tensor([[0.1, 0.2, 2.0], [-0.2, 0.1, 2.4]], device=DEVICE))
                    leaves = tuple(v.requires_grad_() for v in data.values() if v.numel())
                    for active in ((0,), (1,), (2,), (3,), (4,), (5,), (1, 2, 3)):
                        with self.subTest(method=render.__module__, backend=backend, active=active):
                            def gradients(explicit):
                                rgb, _, meta = render(**data, raster_settings=settings)
                                outputs = (rgb, *meta)
                                ids = range(len(outputs)) if explicit else active
                                selected = tuple(outputs[i] for i in ids)
                                upstream = tuple(
                                    torch.full_like(outputs[i], (i + 1) / 10 if i in active else 0)
                                    for i in ids
                                )
                                return torch.autograd.grad(selected, leaves, upstream)

                            for actual, expected in zip(gradients(False), gradients(True)):
                                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        stream.synchronize()

    def test_saved_tensor_offload_restores_raster_inputs_and_outputs(self):
        bg = torch.tensor([0.2, 0.1, 0.3], device=DEVICE)
        standard = _settings(bg)
        methods = (
            (rasterize_standard, standard), (rasterize_flow, _settings(bg, flow=True)),
            (rasterize_mip, MipGaussianRasterizationSettings(**standard._asdict(), filter_variance=0.25)),
        )
        for render, base in methods:
            for use_covariance in (False, True):
                with self.subTest(method=render.__module__, covariance=use_covariance):
                    points = torch.tensor([[0.2, -0.1, 2.0], [-0.1, 0.2, 2.4]], device=DEVICE)
                    data = _inputs(points)
                    if use_covariance:
                        data["scales"] = data["rotations"] = _empty()
                        data["cov3Ds_precomp"] = torch.tensor(
                            [[0.03, 0.001, 0.003, 0.012, 0.001, 0.045]], device=DEVICE
                        ).repeat(2, 1)
                    else:
                        data["colors_precomp"] = _empty()
                        data["sh"] = torch.arange(2 * 16 * 3, device=DEVICE).view(2, 16, 3) * 0.0003
                    settings = base._replace(sh_degree=0 if use_covariance else 3)
                    leaves = tuple(v.requires_grad_() for v in data.values() if v.numel())

                    def make_loss():
                        out = render(**data, raster_settings=settings)
                        alpha = out[3] if render is rasterize_flow else out[2].alpha
                        return out[0][0].sum() + alpha.sum() * 0.08, out[1], alpha

                    expected = torch.autograd.grad(make_loss()[0], leaves)
                    with torch.autograd.graph.save_on_cpu():
                        loss, radii, alpha = make_loss()
                    with torch.no_grad():
                        points[:, 0].add_(0.3)
                        data["scales"].mul_(2)
                        data["rotations"].mul_(0.6)
                        data["colors_precomp"].add_(0.4)
                        data["cov3Ds_precomp"].mul_(2)
                        radii.zero_()
                        alpha.fill_(0.8)
                    for actual, reference in zip(torch.autograd.grad(loss, leaves), expected):
                        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)

    def test_strided_high_order_sh_gradients_match_directional_derivative(self):
        gen = torch.Generator(device=DEVICE).manual_seed(71)
        points = torch.tensor([[0.25, -0.1, 2.], [0.1, 0.3, -1.], [-0.3, 0.2, 2.4]], device=DEVICE)
        data = _inputs(points)
        data["colors_precomp"] = _empty()
        # Keep 20 coefficients even when training a lower degree.
        storage = torch.randn(3, 20, 6, device=DEVICE, generator=gen) * 0.04
        sh = storage[:, :, ::2].requires_grad_()
        direction = torch.randn(sh.shape, device=DEVICE, generator=gen)
        weight = torch.randn(3, 33, 33, device=DEVICE, generator=gen)
        for flow, render in ((False, rasterize_standard), (True, rasterize_flow)):
            for degree in (2, 3):
                with self.subTest(flow=flow, degree=degree):
                    settings = _settings(torch.zeros(3, device=DEVICE), flow=flow, image_size=33)
                    settings = settings._replace(sh_degree=degree)

                    def loss(coeffs):
                        color = render(**{**data, "sh": coeffs}, raster_settings=settings)[0]
                        return (color * weight).double().mean()

                    gradient, = torch.autograd.grad(loss(sh), sh)
                    self.assertEqual(gradient[1].count_nonzero().item(), 0)
                    self.assertEqual(gradient[:, (degree + 1) ** 2:].count_nonzero().item(), 0)
                    self.assertGreater(gradient[0, 8].abs().max().item(), 0)
                    with torch.no_grad():
                        step = 0.002
                        difference = (loss(sh + step * direction) - loss(sh - step * direction)) / (2 * step)
                    torch.testing.assert_close((gradient * direction).double().sum(), difference,
                                               atol=1e-6, rtol=1e-3)

    def test_deterministic_requires_standard_advanced_backend(self):
        inputs = _inputs(torch.tensor([[0., 0., 2.]], device=DEVICE))
        for flow in (False, True):
            settings = _settings(torch.zeros(3, device=DEVICE), flow=flow)
            providers = ["stable"]
            if flow and "bounded_radix" in detect_warp_features().capabilities:
                providers.append("advanced")
            for provider in providers:
                with self.subTest(flow=flow, provider=provider), patch.dict(
                    os.environ, GSWARP_WARP_BACKEND=provider
                ), self.assertRaisesRegex(ValueError, "standard 3DGS"):
                    rasterize = rasterize_flow if flow else rasterize_standard
                    rasterize(**inputs, raster_settings=settings._replace(backward_mode="deterministic"))

    @unittest.skipUnless("bounded_radix" in detect_warp_features().capabilities, "requires bounded radix")
    def test_deterministic_backward_on_retained_and_interleaved_graphs(self):
        generator = torch.Generator(device=DEVICE).manual_seed(362)
        bg = torch.rand(3, device=DEVICE, generator=generator)
        settings = _settings(bg, image_size=33)
        stream = torch.cuda.Stream(device=DEVICE)
        stream.wait_stream(torch.cuda.current_stream(DEVICE))
        self.addCleanup(set_compute_depth, get_compute_depth())
        with patch.dict(os.environ, GSWARP_WARP_BACKEND="advanced"), torch.cuda.stream(stream):
            for count, depth in ((0, True), (1, True), (127, True), (127, False)):
                set_compute_depth(depth)
                points = torch.rand(count, 3, device=DEVICE, generator=generator)
                points[:, :2] -= 0.5
                points[:, 2] += 1.5
                data = _inputs(points)
                data["scales"] = torch.rand(count, 3, device=DEVICE, generator=generator) * 0.3 + 0.1
                data["colors_precomp"] = torch.rand(count, 3, device=DEVICE, generator=generator)
                data["opacities"].mul_(0.25)
                leaves = tuple(data[key].requires_grad_() for key in (
                    "means3D", "means2D", "colors_precomp", "opacities", "scales", "rotations"
                ))
                seed = torch.randn(3, 33, 33, device=DEVICE, generator=generator)

                def loss(mode):
                    color, _, aux = rasterize_standard(
                        **data, raster_settings=settings._replace(backward_mode=mode)
                    )
                    return (color * seed).mean() + aux.alpha.mean() + aux.depth.mean()

                first = loss("deterministic")
                manual = loss("manual")
                second = loss("deterministic")
                set_compute_depth(not depth)  # Replay must use the saved forward options.
                expected = torch.autograd.grad(second, leaves)
                reference = torch.autograd.grad(manual, leaves)
                for retain in (True, False):
                    actual = torch.autograd.grad(first, leaves, retain_graph=retain)
                    for index, (a, b, c) in enumerate(zip(actual, expected, reference)):
                        torch.testing.assert_close(
                            a.view(torch.int32), b.view(torch.int32), atol=0, rtol=0,
                            msg=lambda message: f"{count=} {depth=} {retain=} gradient {index}: {message}",
                        )
                        torch.testing.assert_close(a, c, atol=2e-6, rtol=2e-4)
        stream.synchronize()

    def test_discarded_forward_releases_autograd_node_with_warm_launch_caches(self):
        background = torch.zeros(3, device=DEVICE)
        inputs = _inputs(torch.tensor([[0., 0., 2.]], device=DEVICE))
        for flow, rasterize in ((False, rasterize_standard), (True, rasterize_flow)):
            settings = _settings(background, flow=flow)
            for _ in range(2):
                outputs = rasterize(**inputs, raster_settings=settings)
                node = weakref.ref(outputs[0].grad_fn)
                del outputs
                gc.collect()
                self.assertIsNone(node())

    @unittest.skipUnless("bounded_radix" in detect_warp_features().capabilities, "requires bounded radix")
    def test_bounded_radix_preserves_ties_on_single_and_partial_tile_grids(self):
        bg = torch.zeros(3, device=DEVICE)
        positions = torch.tensor([[-0.1, 0.0, 2.0], [0.1, 0.0, 2.0]], device=DEVICE)
        inputs = _inputs(positions)
        inputs["colors_precomp"] = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=DEVICE)
        for size in (16, 33):
            for mode in ("warp_radix", "warp_depth_stable_tile"):
                for flow in (False, True):
                    with self.subTest(size=size, mode=mode, flow=flow):
                        settings = _settings(bg, image_size=size, flow=flow)._replace(binning_sort_mode=mode)
                        rasterize = rasterize_flow if flow else rasterize_standard
                        with patch.dict(os.environ, GSWARP_WARP_BACKEND="stable"):
                            ref = rasterize(**inputs, raster_settings=settings)[0]
                        with patch.dict(os.environ, GSWARP_WARP_BACKEND="advanced"):
                            actual = rasterize(**inputs, raster_settings=settings)[0]
                        self.assertGreater(ref.max().item(), 0.0)
                        torch.testing.assert_close(actual, ref, atol=0, rtol=0)
                        a, = torch.autograd.grad(actual[0].sum(), inputs["means2D"])
                        b, = torch.autograd.grad(ref[0].sum(), inputs["means2D"])
                        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-5)

    def test_depth_disable_preserves_color_and_returns_zero_depth(self) -> None:
        background = torch.tensor(
            [0.1, 0.2, 0.3], dtype=torch.float32, device=DEVICE
        )
        inputs = _inputs(
            torch.tensor(
                [[-0.2, 0.1, 2.0], [0.25, -0.15, 2.5]],
                dtype=torch.float32,
                device=DEVICE,
            )
        )
        settings = _settings(background, image_size=64)
        original = get_compute_depth()
        try:
            set_compute_depth(True)
            with_depth = rasterize_standard(
                **inputs, raster_settings=settings
            )
            flow_with_depth = rasterize_flow(
                **inputs, raster_settings=_settings(background, image_size=64, flow=True)
            )
            set_compute_depth(False)
            without_depth = rasterize_standard(
                **inputs, raster_settings=settings
            )
            flow_without_depth = rasterize_flow(
                **inputs, raster_settings=_settings(background, image_size=64, flow=True)
            )
            torch.cuda.synchronize(DEVICE)
        finally:
            set_compute_depth(original)

        torch.testing.assert_close(without_depth[0], with_depth[0])
        torch.testing.assert_close(without_depth[1], with_depth[1])
        torch.testing.assert_close(without_depth[2].alpha, with_depth[2].alpha)
        torch.testing.assert_close(
            without_depth[2].depth,
            torch.zeros_like(without_depth[2].depth),
        )
        torch.testing.assert_close(flow_without_depth[0], flow_with_depth[0])
        torch.testing.assert_close(flow_without_depth[1], flow_with_depth[1])
        torch.testing.assert_close(flow_without_depth[3], flow_with_depth[3])
        torch.testing.assert_close(
            flow_without_depth[2],
            torch.zeros_like(flow_without_depth[2]),
        )

    def test_accutile_count_and_emit_match_at_numeric_boundaries(self) -> None:
        # Torch fills and scans the same buffers between these raw launches.
        stream = wp.stream_from_torch(torch.cuda.current_stream(DEVICE))
        below_16 = torch.nextafter(
            torch.tensor(16.0, dtype=torch.float32),
            torch.tensor(float("-inf"), dtype=torch.float32),
        ).item()
        above_16 = torch.nextafter(
            torch.tensor(16.0, dtype=torch.float32),
            torch.tensor(float("inf"), dtype=torch.float32),
        ).item()
        cutoff = torch.tensor(1.0 / 255.0, dtype=torch.float32)
        below_cutoff = torch.nextafter(
            cutoff, torch.tensor(float("-inf"), dtype=torch.float32)
        ).item()
        above_cutoff = torch.nextafter(
            cutoff, torch.tensor(float("inf"), dtype=torch.float32)
        ).item()

        points = torch.tensor(
            [
                [below_16, below_16],
                [16.0, 16.0],
                [above_16, above_16],
                [31.999, 48.001],
                [64.0, 63.999],
                [1.0, 126.0],
            ],
            dtype=torch.float32,
            device=DEVICE,
        )
        covariances = torch.tensor(
            [
                [20.0, 8.0, 12.0],
                [20.0, -8.0, 12.0],
                [0.5, 0.49, 0.5],
                [80.0, 0.0, 0.4],
                [0.4, -0.15, 30.0],
                [4.0, 1.5, 4.0],
            ],
            dtype=torch.float32,
            device=DEVICE,
        )
        det = (
            covariances[:, 0] * covariances[:, 2]
            - covariances[:, 1].square()
        )
        conics = torch.stack(
            (
                covariances[:, 2] / det,
                -covariances[:, 1] / det,
                covariances[:, 0] / det,
            ),
            dim=1,
        )
        opacities = torch.tensor(
            [0.8, 0.8, 0.3, 0.5, above_cutoff, below_cutoff],
            dtype=torch.float32,
            device=DEVICE,
        )
        conic_opacity = torch.cat((conics, opacities[:, None]), dim=1)
        trace = covariances[:, 0] + covariances[:, 2]
        discriminant = torch.clamp(
            0.25 * trace.square() - det, min=0.0
        )
        lambda_max = 0.5 * trace + torch.sqrt(discriminant)
        radii = torch.ceil(3.0 * torch.sqrt(lambda_max)).to(torch.int32)
        counts = torch.empty(
            (points.shape[0],), dtype=torch.int32, device=DEVICE
        )
        grid_x = 8
        grid_y = 8

        wp.launch(
            _count_accutile_tiles_test_kernel,
            dim=points.shape[0],
            inputs=[
                wp.from_torch(points, dtype=wp.vec2),
                wp.from_torch(radii, dtype=wp.int32),
                wp.from_torch(conic_opacity, dtype=wp.vec4),
                wp.from_torch(covariances, dtype=wp.vec3),
                grid_x,
                grid_y,
            ],
            outputs=[wp.from_torch(counts, dtype=wp.int32)],
            device=str(DEVICE),
            stream=stream,
        )
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        total = int(offsets[-1].item())
        self.assertGreater(total, 0)
        self.assertEqual(int(counts[-1].item()), 0)

        tile_ids = torch.full(
            (total,), -1, dtype=torch.int32, device=DEVICE
        )
        point_list = torch.full(
            (total,), -1, dtype=torch.int32, device=DEVICE
        )
        masks = torch.zeros((1,), dtype=torch.int64, device=DEVICE)
        wp.launch(
            _duplicate_with_keys_warp_kernel,
            dim=points.shape[0],
            inputs=[
                wp.from_torch(points, dtype=wp.vec2),
                wp.from_torch(offsets, dtype=wp.int32),
                wp.from_torch(radii, dtype=wp.int32),
                wp.from_torch(conic_opacity, dtype=wp.vec4),
                wp.from_torch(covariances, dtype=wp.vec3),
                grid_x,
                grid_y,
                TILE_COVERAGE_ACCUTILE_SWEEP,
                wp.from_torch(masks, dtype=wp.int64),
            ],
            outputs=[
                wp.from_torch(tile_ids, dtype=wp.int32),
                wp.from_torch(point_list, dtype=wp.int32),
            ],
            device=str(DEVICE),
            stream=stream,
        )

        packed = torch.full(
            (total,), -1, dtype=torch.int64, device=DEVICE
        )
        packed_points = torch.full(
            (total,), -1, dtype=torch.int32, device=DEVICE
        )
        depths = torch.arange(
            1, points.shape[0] + 1, dtype=torch.float32, device=DEVICE
        )
        wp.launch(
            _duplicate_with_packed_keys_warp_kernel,
            dim=points.shape[0],
            inputs=[
                wp.from_torch(points, dtype=wp.vec2),
                wp.from_torch(offsets, dtype=wp.int32),
                wp.from_torch(radii, dtype=wp.int32),
                wp.from_torch(conic_opacity, dtype=wp.vec4),
                wp.from_torch(covariances, dtype=wp.vec3),
                wp.from_torch(depths.view(torch.int32), dtype=wp.int32),
                grid_x,
                grid_y,
                TILE_COVERAGE_ACCUTILE_SWEEP,
                wp.from_torch(masks, dtype=wp.int64),
            ],
            outputs=[
                wp.from_torch(packed, dtype=wp.int64),
                wp.from_torch(packed_points, dtype=wp.int32),
            ],
            device=str(DEVICE),
            stream=stream,
        )

        self.assertTrue(torch.all(tile_ids >= 0).item())
        self.assertTrue(torch.all(tile_ids < grid_x * grid_y).item())
        torch.testing.assert_close(packed_points, point_list)
        torch.testing.assert_close((packed >> 32).to(torch.int32), tile_ids)
        torch.testing.assert_close(
            (packed & 0xFFFFFFFF).to(torch.int32),
            depths.view(torch.int32)[point_list.long()],
        )
        starts = torch.cat(
            (torch.zeros(1, dtype=torch.int32, device=DEVICE), offsets[:-1])
        )
        for point_id, (start, end) in enumerate(zip(starts.tolist(), offsets.tolist())):
            self.assertTrue(
                torch.all(point_list[start:end] == point_id).item()
            )

    def setUp(self) -> None:
        clear_standard_caches()
        clear_flow_caches()

    def test_empty_inputs_return_the_configured_background_for_both_backends(self) -> None:
        background = torch.tensor([0.1, 0.4, 0.8], dtype=torch.float32, device=DEVICE)
        inputs = _inputs(torch.empty((0, 3), dtype=torch.float32, device=DEVICE))
        expected = background[:, None, None].expand(3, 16, 16)

        color, radii, _ = rasterize_standard(**inputs, raster_settings=_settings(background))
        flow_outputs = rasterize_flow(**inputs, raster_settings=_settings(background, flow=True))

        torch.testing.assert_close(color, expected)
        torch.testing.assert_close(flow_outputs[0], expected)
        self.assertEqual(radii.numel(), 0)
        self.assertEqual(flow_outputs[1].numel(), 0)

    def test_all_culled_inputs_return_the_configured_background_for_both_backends(self) -> None:
        background = torch.tensor([0.2, 0.6, 0.3], dtype=torch.float32, device=DEVICE)
        inputs = _inputs(torch.tensor([[0.0, 0.0, -2.0]], dtype=torch.float32, device=DEVICE))
        expected = background[:, None, None].expand(3, 16, 16)

        color, radii, _ = rasterize_standard(**inputs, raster_settings=_settings(background))
        flow_outputs = rasterize_flow(**inputs, raster_settings=_settings(background, flow=True))

        torch.testing.assert_close(color, expected)
        torch.testing.assert_close(flow_outputs[0], expected)
        torch.testing.assert_close(radii, torch.zeros_like(radii))
        torch.testing.assert_close(flow_outputs[1], torch.zeros_like(flow_outputs[1]))

    def test_precomputed_covariance_preprocess_avoids_host_scalar_readback(self) -> None:
        means3d = torch.tensor(
            [[0.0, 0.0, -2.0]], dtype=torch.float32, device=DEVICE
        )
        covariances = torch.tensor(
            [[0.25, 0.0, 0.0, 0.25, 0.0, 0.25]],
            dtype=torch.float32,
            device=DEVICE,
        )
        settings = _settings(torch.zeros(3, device=DEVICE))
        with stream_interop.execution_context(DEVICE):
            with patch.object(torch.Tensor, 'item', side_effect=AssertionError):
                outputs = preprocess_gaussians(
                    means3d,
                    settings.viewmatrix,
                    settings.projmatrix,
                    settings.image_height,
                    settings.image_width,
                    settings.tanfovx,
                    settings.tanfovy,
                    cov3D_precomp=covariances,
                )
        torch.cuda.synchronize(DEVICE)
        torch.testing.assert_close(outputs.visible, torch.zeros_like(outputs.visible))
        torch.testing.assert_close(outputs.radii, torch.zeros_like(outputs.radii))
        torch.testing.assert_close(
            outputs.conic_opacity, torch.zeros_like(outputs.conic_opacity)
        )

    def test_all_culled_precomputed_covariance_has_zero_gradients(self) -> None:
        background = torch.tensor([0.2, 0.6, 0.3], device=DEVICE)
        means3d = torch.tensor(
            [[0.0, 0.0, -2.0]], device=DEVICE, requires_grad=True
        )
        covariances = torch.tensor(
            [[0.25, 0.0, 0.0, 0.25, 0.0, 0.25]],
            device=DEVICE,
            requires_grad=True,
        )
        colors = torch.full(
            (1, 3), 0.2, device=DEVICE, requires_grad=True
        )
        opacities = torch.full(
            (1, 1), 0.8, device=DEVICE, requires_grad=True
        )
        inputs = _inputs(means3d, scales=_empty(), covariances=covariances)
        inputs['colors_precomp'] = colors
        inputs['opacities'] = opacities
        color, radii, meta = rasterize_standard(
            **inputs, raster_settings=_settings(background)
        )
        color.sum().backward()
        expected = background[:, None, None].expand(3, 16, 16)
        torch.testing.assert_close(color, expected)
        torch.testing.assert_close(radii, torch.zeros_like(radii))
        torch.testing.assert_close(meta.proj_2D, torch.zeros_like(meta.proj_2D))
        torch.testing.assert_close(meta.conic_2D, torch.zeros_like(meta.conic_2D))
        torch.testing.assert_close(means3d.grad, torch.zeros_like(means3d.grad))
        torch.testing.assert_close(
            covariances.grad, torch.zeros_like(covariances.grad)
        )
        torch.testing.assert_close(colors.grad, torch.zeros_like(colors.grad))
        torch.testing.assert_close(opacities.grad, torch.zeros_like(opacities.grad))

    def test_subthreshold_opacity_preserves_cuda_geometric_visibility(self) -> None:
        background = torch.tensor(
            [0.2, 0.6, 0.3], dtype=torch.float32, device=DEVICE
        )
        inputs = _inputs(
            torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE)
        )
        inputs["opacities"] = torch.full(
            (1, 1), 1.0e-4, dtype=torch.float32, device=DEVICE
        )

        color, radii, _ = rasterize_standard(
            **inputs, raster_settings=_settings(background)
        )

        expected = background[:, None, None].expand(3, 16, 16)
        torch.testing.assert_close(color, expected)
        self.assertGreater(radii.item(), 0)

    def test_rotated_conic_matches_per_pixel_compositing_oracle(self) -> None:
        image_size = 64
        background = torch.tensor(
            [0.1, 0.2, 0.3], dtype=torch.float32, device=DEVICE
        )
        opacity = 0.2
        color_value = torch.tensor(
            [[0.7, 0.4, 0.2]], dtype=torch.float32, device=DEVICE
        )
        covariances = torch.tensor(
            [[0.04, 0.038, 0.0, 0.04, 0.0, 0.02]],
            dtype=torch.float32,
            device=DEVICE,
        )
        inputs = _inputs(
            torch.tensor(
                [[-0.5, -0.5, 2.0]], dtype=torch.float32, device=DEVICE
            ),
            scales=_empty(),
            covariances=covariances,
        )
        inputs["colors_precomp"] = color_value
        inputs["opacities"] = torch.full(
            (1, 1), opacity, dtype=torch.float32, device=DEVICE
        )

        rendered, _, meta = rasterize_standard(
            **inputs,
            raster_settings=_settings(background, image_size=image_size),
        )

        point = meta.proj_2D[0]
        conic = meta.conic_2D[0]
        pixels = torch.arange(
            image_size, dtype=torch.float32, device=DEVICE
        )
        pixel_y, pixel_x = torch.meshgrid(pixels, pixels, indexing="ij")
        dx = point[0] - pixel_x
        dy = point[1] - pixel_y
        power = (
            -0.5 * (conic[0] * dx.square() + conic[2] * dy.square())
            - conic[1] * dx * dy
        )
        alpha = torch.minimum(
            torch.tensor(0.99, device=DEVICE), opacity * torch.exp(power)
        )
        alpha = torch.where(alpha >= (1.0 / 255.0), alpha, 0.0)
        expected = (
            color_value[0, :, None, None] * alpha[None]
            + background[:, None, None] * (1.0 - alpha[None])
        )

        torch.testing.assert_close(
            rendered, expected, atol=2.0e-5, rtol=2.0e-4
        )

    def test_tile_coverage_modes_match_snugbox_for_large_rotated_conic(self) -> None:
        image_size = 128
        background = torch.tensor(
            [0.1, 0.2, 0.3], dtype=torch.float32, device=DEVICE
        )
        covariances = torch.tensor(
            [[0.20, 0.18, 0.0, 0.20, 0.0, 0.02]],
            dtype=torch.float32,
            device=DEVICE,
        )
        inputs = _inputs(
            torch.tensor([[-0.15, 0.1, 2.0]], dtype=torch.float32, device=DEVICE),
            scales=_empty(),
            covariances=covariances,
        )
        inputs["opacities"] = torch.full(
            (1, 1), 0.35, dtype=torch.float32, device=DEVICE
        )

        original_mode = get_tile_coverage_mode()
        outputs = {}
        try:
            for mode in ("snugbox", "accutile_sweep", "conic_rect", "auto"):
                set_tile_coverage_mode(mode)
                outputs[mode] = rasterize_standard(
                    **inputs,
                    raster_settings=_settings(background, image_size=image_size),
                )
                torch.cuda.synchronize(DEVICE)
        finally:
            set_tile_coverage_mode(original_mode)

        reference = outputs["snugbox"]
        for mode in ("accutile_sweep", "conic_rect", "auto"):
            torch.testing.assert_close(outputs[mode][0], reference[0], atol=2.0e-5, rtol=2.0e-4)
            torch.testing.assert_close(outputs[mode][1], reference[1])
            for actual, expected in zip(outputs[mode][2], reference[2]):
                torch.testing.assert_close(actual, expected, atol=2.0e-5, rtol=2.0e-4)

    def test_depth_sort_payload_fallback_matches_packed_path(self) -> None:
        background = torch.tensor(
            [0.1, 0.2, 0.3], dtype=torch.float32, device=DEVICE
        )
        inputs = _inputs(
            torch.tensor(
                [[-0.2, 0.1, 2.0], [0.25, -0.15, 2.5]],
                dtype=torch.float32,
                device=DEVICE,
            )
        )
        settings = _settings(background, image_size=64)
        packed = rasterize_standard(**inputs, raster_settings=settings)
        with patch(
            "gswarp._internal.backends.warp.binning_ops._depth_sort_payload_layout",
            return_value=None,
        ):
            fallback = rasterize_standard(**inputs, raster_settings=settings)

        torch.testing.assert_close(fallback[0], packed[0])
        torch.testing.assert_close(fallback[1], packed[1])
        for actual, expected in zip(fallback[2], packed[2]):
            torch.testing.assert_close(actual, expected)

    def test_mark_visible_returns_owned_bool_tensor(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        rasterizer = StandardRasterizer(_settings(background))
        first = rasterizer.markVisible(
            torch.tensor([[0.0, 0.0, 2.0], [0.2, 0.0, 2.0]], device=DEVICE)
        )
        torch.cuda.synchronize(DEVICE)
        expected = first.clone()
        second = rasterizer.markVisible(
            torch.tensor([[0.0, 0.0, -2.0], [0.2, 0.0, -2.0]], device=DEVICE)
        )
        torch.cuda.synchronize(DEVICE)

        self.assertEqual(first.dtype, torch.bool)
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        torch.testing.assert_close(first, expected)
        torch.testing.assert_close(second, torch.zeros_like(second))

    def test_conic_inverse_gradient_matches_finite_difference_in_fused_path(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        means3d = torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE)

        def loss_for(scale_value: float, requires_grad: bool):
            scales = torch.full((1, 3), scale_value, dtype=torch.float32, device=DEVICE, requires_grad=requires_grad)
            color, radii, meta = rasterize_standard(
                **_inputs(means3d, scales=scales), raster_settings=_settings(background)
            )
            del color, radii
            return meta.conic_2D_inv.sum(), scales

        loss, scales = loss_for(0.5, True)
        loss.backward()
        analytic = scales.grad.sum().item()
        epsilon = 1.0e-3
        numerical = (loss_for(0.5 + epsilon, False)[0].item() - loss_for(0.5 - epsilon, False)[0].item()) / (2.0 * epsilon)

        self.assertNotEqual(analytic, 0.0)
        self.assertAlmostEqual(analytic, numerical, delta=max(1.0e-2, abs(numerical) * 5.0e-2))

    def test_conic_inverse_gradient_reaches_precomputed_covariance_path(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        covariances = torch.tensor([[0.25, 0.0, 0.0, 0.25, 0.0, 0.25]], dtype=torch.float32, device=DEVICE, requires_grad=True)
        _, _, meta = rasterize_standard(
            **_inputs(
                torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE),
                scales=_empty(),
                covariances=covariances,
            ),
            raster_settings=_settings(background),
        )
        meta.conic_2D_inv.sum().backward()

        self.assertTrue(torch.isfinite(covariances.grad).all())
        self.assertGreater(covariances.grad.abs().sum().item(), 0.0)

    def test_flow_conic_inverse_gradient_reaches_scale_rotation_path(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        scales = torch.full((1, 3), 0.5, dtype=torch.float32, device=DEVICE, requires_grad=True)
        outputs = rasterize_flow(
            **_inputs(
                torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE),
                scales=scales,
            ),
            raster_settings=_settings(background, flow=True),
        )
        outputs[6].sum().backward()

        self.assertTrue(torch.isfinite(scales.grad).all())
        self.assertGreater(scales.grad.abs().sum().item(), 0.0)

    def test_flow_cached_launches_refresh_forward_and_backward_parameters(self) -> None:
        background = torch.tensor(
            [0.1, 0.2, 0.3], dtype=torch.float32, device=DEVICE
        )
        points = torch.tensor(
            [[-0.15, 0.05, 2.0], [0.2, -0.1, 2.4]],
            dtype=torch.float32,
            device=DEVICE,
        )

        warm_scales = torch.full(
            (2, 3), 0.45, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        warm = rasterize_flow(
            **_inputs(points, scales=warm_scales),
            raster_settings=_settings(background, flow=True),
        )
        warm[6].sum().backward()

        cached_scales = torch.full(
            (2, 3), 0.65, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        cached = rasterize_flow(
            **_inputs(points, scales=cached_scales),
            raster_settings=_settings(background, flow=True),
        )
        cached[6].sum().backward()
        cached_grad = cached_scales.grad.detach().clone()

        clear_flow_caches()
        reference_scales = torch.full(
            (2, 3), 0.65, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        reference = rasterize_flow(
            **_inputs(points, scales=reference_scales),
            raster_settings=_settings(background, flow=True),
        )
        reference[6].sum().backward()

        torch.testing.assert_close(cached[0], reference[0])
        torch.testing.assert_close(cached[6], reference[6])
        torch.testing.assert_close(cached_grad, reference_scales.grad)

    def test_pending_forward_owns_its_binning_state(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        first_points = torch.tensor(
            [[-0.25, 0.0, 2.0], [0.25, 0.0, 2.0]], dtype=torch.float32, device=DEVICE
        )

        reference_scales = torch.full(
            (2, 3), 0.5, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        reference_color, _, _ = rasterize_standard(
            **_inputs(first_points, scales=reference_scales),
            raster_settings=_settings(background),
        )
        reference_color.sum().backward()
        reference_grad = reference_scales.grad.detach().clone()

        clear_standard_caches()
        pending_scales = torch.full(
            (2, 3), 0.5, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        pending_color, _, _ = rasterize_standard(
            **_inputs(first_points, scales=pending_scales),
            raster_settings=_settings(background),
        )
        rasterize_standard(
            **_inputs(
                torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE),
            ),
            raster_settings=_settings(background),
        )
        pending_color.sum().backward()

        torch.testing.assert_close(pending_scales.grad, reference_grad)

    def test_retain_graph_repeats_standard_backward(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        scales = torch.full(
            (8, 3),
            0.5,
            dtype=torch.float32,
            device=DEVICE,
            requires_grad=True,
        )
        inputs = _inputs(
            torch.tensor(
                [[-0.2, 0.0, 2.0], [0.2, 0.0, 2.0]] * 4,
                dtype=torch.float32,
                device=DEVICE,
            ),
            scales=scales,
        )
        inputs["colors_precomp"] = _empty()
        inputs["sh"] = torch.randn(
            (8, 16, 3),
            dtype=torch.float32,
            device=DEVICE,
            requires_grad=True,
        )
        color, _, _ = rasterize_standard(
            **inputs,
            raster_settings=_settings(background),
        )
        loss = color.square().mean()

        loss.backward(retain_graph=True)
        first_scale_grad = scales.grad.clone()
        first_sh_grad = inputs["sh"].grad.clone()
        scales.grad = None
        inputs["sh"].grad = None

        loss.backward()

        torch.testing.assert_close(scales.grad, first_scale_grad)
        torch.testing.assert_close(inputs["sh"].grad, first_sh_grad)

    @patch.dict("os.environ", GSWARP_DSL="warp")
    def test_standard_backward_does_not_attach_warp_autograd(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        scales = torch.full(
            (1, 3),
            0.5,
            dtype=torch.float32,
            device=DEVICE,
            requires_grad=True,
        )
        inputs = _inputs(
            torch.tensor(
                [[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE
            ),
            scales=scales,
        )
        inputs["colors_precomp"] = _empty()
        inputs["sh"] = torch.randn(
            (1, 16, 3),
            dtype=torch.float32,
            device=DEVICE,
            requires_grad=True,
        )
        color, _, _ = rasterize_standard(
            **inputs,
            raster_settings=_settings(background),
        )
        original = stream_interop.wp.from_torch

        with patch.object(
            stream_interop.wp, "from_torch", wraps=original
        ) as wrapped:
            color.sum().backward()

        self.assertGreater(len(wrapped.call_args_list), 0)
        self.assertLessEqual(len(wrapped.call_args_list), 23)
        for call in wrapped.call_args_list:
            self.assertIs(call.kwargs["requires_grad"], False)
            self.assertIs(call.kwargs["return_ctype"], True)

        for cache in (
            _C4_LAUNCH_CACHE_RENDER_BWD,
            _C4_LAUNCH_CACHE_SH_V3,
            _C4_LAUNCH_CACHE_BWD_FUSED_PREPROCESS,
        ):
            for command in cache.values():
                for value in command.params:
                    self.assertFalse(hasattr(value, "_ref"))

    def test_raw_forward_backward_compatibility_round_trip(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        settings = _settings(background)
        means3d = torch.tensor(
            [[0.0, 0.0, 2.0]], dtype=torch.float32, device=DEVICE
        )
        inputs = _inputs(means3d)
        forward = rasterize_standard_raw(
            background,
            means3d,
            inputs["colors_precomp"],
            inputs["opacities"],
            inputs["scales"],
            inputs["rotations"],
            settings.scale_modifier,
            inputs["cov3Ds_precomp"],
            settings.viewmatrix,
            settings.projmatrix,
            settings.tanfovx,
            settings.tanfovy,
            settings.image_height,
            settings.image_width,
            inputs["sh"],
            settings.sh_degree,
            settings.campos,
            settings.prefiltered,
        )
        (
            num_rendered,
            color,
            depth,
            alpha,
            radii,
            geom_buffer,
            binning_buffer,
            img_buffer,
            proj_2d,
            conic_2d,
            conic_2d_inv,
        ) = forward
        grads = rasterize_standard_backward_raw(
            background,
            means3d,
            radii,
            inputs["colors_precomp"],
            inputs["opacities"],
            inputs["scales"],
            inputs["rotations"],
            settings.scale_modifier,
            inputs["cov3Ds_precomp"],
            settings.viewmatrix,
            settings.projmatrix,
            settings.tanfovx,
            settings.tanfovy,
            torch.ones_like(color),
            torch.zeros_like(depth),
            torch.zeros_like(alpha),
            torch.zeros_like(proj_2d),
            torch.zeros_like(conic_2d),
            torch.zeros_like(conic_2d_inv),
            inputs["sh"],
            settings.sh_degree,
            settings.campos,
            geom_buffer,
            num_rendered,
            binning_buffer,
            img_buffer,
            alpha,
        )

        self.assertEqual(len(grads), 8)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertGreater(grads[6].abs().sum().item(), 0.0)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_binning_with_another_device_current(self) -> None:
        device = torch.device("cuda:1")
        background = torch.zeros(3, device=DEVICE)
        settings = _settings(background, image_size=64)
        settings = settings._replace(**{
            name: value.to(device) for name, value in settings._asdict().items()
            if isinstance(value, torch.Tensor)
        })
        points = torch.tensor([[-0.1, 0.0, 2.0], [0.1, 0.0, 2.2]], device=DEVICE)
        inputs = {k: v.to(device).detach().requires_grad_(v.requires_grad)
                  for k, v in _inputs(points).items()}
        def render(mode):
            color, radii, _ = rasterize_standard(
                **inputs, raster_settings=settings._replace(binning_sort_mode=mode)
            )
            grad, = torch.autograd.grad(color.square().sum(), inputs["means2D"])
            return color.detach(), radii, grad

        with torch.cuda.device(device):
            expected = render("torch")
        torch.cuda.synchronize(device)
        with torch.cuda.device(0), wp.ScopedDevice("cuda:0"):
            for mode in ("warp_radix", "warp_depth_stable_tile"):
                actual = render(mode)
                torch.cuda.synchronize(device)
                for value, reference in zip(actual, expected):
                    torch.testing.assert_close(value, reference)

    def test_side_stream_binning_grows_scratch_with_live_graphs(self) -> None:
        # Also suitable as a standalone Compute Sanitizer memcheck target.
        settings = _settings(torch.zeros(3, device=DEVICE), image_size=96)
        gen = torch.Generator(device=DEVICE).manual_seed(2094)
        cases = []
        for n in (4096, 65536):
            points = torch.rand(n, 3, device=DEVICE, generator=gen)
            points[:, :2] = points[:, :2] * 1.5 - 0.75
            points[:, 2] += 2
            data = _inputs(points, scales=torch.full_like(points, 0.02))
            data["colors_precomp"] = torch.rand(n, 3, device=DEVICE, generator=gen)
            cases.append(data)

        def forward(data, mode):
            return rasterize_standard(**data, raster_settings=settings._replace(binning_sort_mode=mode))

        def results(data, output):
            color, radii, _ = output
            grad, = torch.autograd.grad(color.square().mean(), data["means2D"])
            return color.detach(), radii, grad

        references = [results(data, forward(data, "torch")) for data in cases]
        stream = torch.cuda.Stream(device=DEVICE)
        stream.wait_stream(torch.cuda.current_stream(DEVICE))
        with torch.cuda.stream(stream):
            pending = [forward(data, mode) for data, mode in
                       zip(cases, ("warp_radix", "warp_depth_stable_tile"))]
            for data, output, expected in reversed(list(zip(cases, pending, references))):
                for value, reference in zip(results(data, output), expected):
                    torch.testing.assert_close(value, reference, rtol=2e-4, atol=2e-6)
        stream.synchronize()

    def test_strided_projection_inputs_survive_command_reuse(self):
        from gswarp._internal.backends.warp import preprocess_ops

        settings = _settings(torch.zeros(3, device=DEVICE), image_size=23)
        streams = [torch.cuda.Stream(device=DEVICE) for _ in range(2)]
        position_copies = []
        prepare = preprocess_ops._prep
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())

        def graph(i, *, strided):
            def layout(t):
                return torch.stack((t, -t), dim=-1)[..., 0] if strided else t

            points = layout(torch.tensor([[0.2, -0.1, 2.2], [-0.15, 0.2, 2.5]], device=DEVICE) + i * 0.06)
            data = _inputs(points.requires_grad_())
            scales = torch.tensor([[0.18, 0.23, 0.31], [0.25, 0.17, 0.24]], device=DEVICE)
            data["scales"] = layout(scales).requires_grad_()
            data["rotations"] = layout(data["rotations"]).requires_grad_()
            if i:
                data["colors_precomp"] = _empty()
                data["sh"] = torch.full((2, 4, 3), 0.04, device=DEVICE)
            camera = settings.viewmatrix.clone()
            camera[3, 0] = 0.25 * i
            view = settings._replace(viewmatrix=layout(camera), projmatrix=layout(camera.clone()), sh_degree=i)
            def observe_copy(t):
                prepared = prepare(t)
                if not t.is_contiguous() and t.data_ptr() == points.data_ptr():
                    position_copies.append(weakref.ref(prepared))
                return prepared

            with patch.object(preprocess_ops, "_prep", observe_copy):
                rgb, _, meta = rasterize_standard(**data, raster_settings=view)
            loss = rgb.square().mean() + 0.002 * meta.proj_2D.sum()
            return loss, (points, data["scales"], data["rotations"])

        expected = [torch.autograd.grad(*graph(i, strided=False)) for i in range(2)]
        graphs = []
        for i, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                graphs.append(graph(i, strided=True))
                # Reuse recently freed small allocations on this stream before backward.
                for shape in ((4, 4), (2, 3), (2, 4)):
                    torch.empty(shape, device=DEVICE).fill_(float("nan"))
        for i in (1, 0):
            with torch.cuda.stream(streams[i]):
                actual = torch.autograd.grad(*graphs[i])
            torch.cuda.current_stream().wait_stream(streams[i])
            for value, ref in zip(actual, expected[i]):
                torch.testing.assert_close(value, ref, rtol=2e-5, atol=2e-6)
        del graphs
        gc.collect()
        # SH can consume the projection's contiguous copy. The cached commands
        # must not keep either graph's temporary tensor after that graph dies.
        self.assertLessEqual(len(position_copies), 2)
        self.assertTrue(all(ref() is None for ref in position_copies))

    def test_two_stream_forward_backward_matches_isolated_references(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        settings = _settings(background)
        points_a = torch.tensor(
            [[-0.25, 0.0, 2.0], [0.25, 0.0, 2.0]], device=DEVICE
        )
        points_b = torch.tensor([[0.0, 0.0, 2.0]], device=DEVICE)

        def isolated(points):
            scales = torch.full(
                (points.shape[0], 3),
                0.5,
                dtype=torch.float32,
                device=DEVICE,
                requires_grad=True,
            )
            color, _, _ = rasterize_standard(
                **_inputs(points, scales=scales), raster_settings=settings
            )
            color.square().mean().backward()
            torch.cuda.synchronize(DEVICE)
            return color.detach().clone(), scales.grad.detach().clone()

        expected_a = isolated(points_a)
        expected_b = isolated(points_b)
        clear_standard_caches()

        scales_a = torch.full(
            (2, 3), 0.5, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        scales_b = torch.full(
            (1, 3), 0.5, dtype=torch.float32, device=DEVICE, requires_grad=True
        )
        stream_a = torch.cuda.Stream(device=DEVICE)
        stream_b = torch.cuda.Stream(device=DEVICE)
        with torch.cuda.stream(stream_a):
            color_a, _, _ = rasterize_standard(
                **_inputs(points_a, scales=scales_a), raster_settings=settings
            )
            loss_a = color_a.square().mean()
        with torch.cuda.stream(stream_b):
            color_b, _, _ = rasterize_standard(
                **_inputs(points_b, scales=scales_b), raster_settings=settings
            )
            loss_b = color_b.square().mean()
        with torch.cuda.stream(stream_a):
            loss_a.backward()
        with torch.cuda.stream(stream_b):
            loss_b.backward()
        stream_a.synchronize()
        stream_b.synchronize()

        torch.testing.assert_close(color_a, expected_a[0])
        torch.testing.assert_close(scales_a.grad, expected_a[1])
        torch.testing.assert_close(color_b, expected_b[0])
        torch.testing.assert_close(scales_b.grad, expected_b[1])
        report = get_standard_cache_report()
        self.assertEqual(report["workspace_entries"], 2 if selected_dsl() == "warp" else 0)

    def test_two_threads_submit_on_independent_streams(self) -> None:
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        settings = _settings(background)
        points = (
            torch.tensor(
                [[-0.2, 0.0, 2.0], [0.2, 0.0, 2.0]], device=DEVICE
            ),
            torch.tensor([[0.0, 0.0, 2.0]], device=DEVICE),
        )
        inputs = tuple(_inputs(value) for value in points)
        with torch.no_grad():
            expected = tuple(
                rasterize_standard(**value, raster_settings=settings)[0].clone()
                for value in inputs
            )
        torch.cuda.synchronize(DEVICE)
        clear_standard_caches()

        streams = (
            torch.cuda.Stream(device=DEVICE),
            torch.cuda.Stream(device=DEVICE),
        )
        barrier = Barrier(2)

        def submit(index):
            with torch.cuda.stream(streams[index]), torch.no_grad():
                barrier.wait()
                color, _, _ = rasterize_standard(
                    **inputs[index], raster_settings=settings
                )
            streams[index].synchronize()
            return color

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(submit, index) for index in range(2)]
            actual = tuple(future.result() for future in futures)

        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])

    @patch.dict("os.environ", GSWARP_DSL="warp")
    def test_workspace_stream_slots_are_bounded_and_evict_safely(self) -> None:
        from gswarp._internal.backends.warp import memory

        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        rasterizer = StandardRasterizer(_settings(background))
        points = torch.tensor([[0.0, 0.0, 2.0]], device=DEVICE)
        streams = [
            torch.cuda.Stream(device=DEVICE)
            for _ in range(memory._MAX_WORKSPACE_CACHE_STREAMS + 1)
        ]
        before = memory.get_warp_cache_report()["workspace_evictions"]
        outputs = []
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream(DEVICE))
            with torch.cuda.stream(stream):
                outputs.append(rasterizer.markVisible(points))
        for stream in streams:
            stream.synchronize()

        report = memory.get_warp_cache_report()
        self.assertEqual(
            report["workspace_entries"], memory._MAX_WORKSPACE_CACHE_STREAMS
        )
        self.assertGreaterEqual(report["workspace_evictions"], before + 1)
        for output in outputs:
            torch.testing.assert_close(output, torch.ones_like(output))

    def test_mark_visible_across_streams(self) -> None:
        self._check_mark_visible_stream(clear_workspace=False)

    @patch.dict(os.environ, GSWARP_DSL="warp", GSWARP_ARCH="cuda")
    def test_cache_clear_waits_for_inflight_workspace_stream(self) -> None:
        self._check_mark_visible_stream(clear_workspace=True)

    def _check_mark_visible_stream(self, *, clear_workspace):
        background = torch.zeros(3, dtype=torch.float32, device=DEVICE)
        rasterizer = StandardRasterizer(_settings(background))
        points = torch.zeros((4096, 3), dtype=torch.float32, device=DEVICE)
        points[:, 2] = 2.0
        stream = torch.cuda.Stream(device=DEVICE)
        producer = torch.cuda.current_stream(DEVICE)
        stream.wait_stream(producer)
        with torch.cuda.stream(stream):
            visible = rasterizer.markVisible(points)

        if clear_workspace:
            finished = torch.cuda.Event()
            finished.record(stream)
            self.assertGreater(get_standard_cache_report()["workspace_entries"], 0)
            clear_standard_caches()
            self.assertTrue(finished.query())
            self.assertEqual(get_standard_cache_report()["workspace_entries"], 0)
        producer.wait_stream(stream)
        torch.testing.assert_close(visible, torch.ones_like(visible))


if __name__ == "__main__":
    unittest.main()
