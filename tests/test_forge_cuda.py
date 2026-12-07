"""Small public-API comparisons. The native CUDA extensions are optional oracles."""

import gc
import importlib.util
import os
import unittest
from unittest.mock import patch

import torch

from benchmarks.rasterizer_microbench import _make_inputs, _settings
from gswarp import (
    GaussianRasterizer,
    distCUDA2,
    fused_ssim,
    get_compute_depth,
    rasterize_gaussians,
    set_compute_depth,
)


def dsl(name):
    return patch.dict(os.environ, GSWARP_DSL=name, GSWARP_WARP_BACKEND="stable")


def settings():
    return _settings(35, 49)._replace(binning_sort_mode=None, sh_degree=3)


def scene(sh=False, cov=False, count=81):
    data = _make_inputs(count, 422)
    device = data["means3D"].device
    gen = torch.Generator(device=device).manual_seed(333)
    if count:
        with torch.no_grad():
            data["means3D"][::9, 2] = -1
            data["means3D"][1::11, 0] = 8
            q = torch.randn(count, 4, device=device, generator=gen)
            data["rotations"].copy_(torch.nn.functional.normalize(q))
    if sh:
        data["colors_precomp"] = torch.empty(0)
        data["sh"] = torch.randn(count, 16, 3, device=device, generator=gen).requires_grad_()
    if cov:
        data["scales"] = data["rotations"] = torch.empty(0)
        data["cov3Ds_precomp"] = (
            torch.tensor([0.008, 0.001, -0.0002, 0.006, 0.0004, 0.008], device=device)
            .repeat(count, 1)
            .requires_grad_()
        )
    return data


def parameters(data):
    return [v for v in data.values() if v.requires_grad]


def render(data, config):
    color, radii, meta = rasterize_gaussians(**data, raster_settings=config)
    return radii, (color, *meta)


def gradients(outputs, inputs, weights):
    return torch.autograd.grad(outputs, parameters(inputs), weights)


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"),
    "requires Forge and CUDA",
)
class ForgeCUDA(unittest.TestCase):
    def test_default_tile_sort_uses_native_radix(self):
        from gswarp._internal.backends.forge import tiles

        data, config = scene(count=47), settings()
        with dsl("forge"), patch.object(tiles, "native_tile_sort", wraps=tiles.native_tile_sort) as native:
            _, actual = render(data, config)
            native.assert_called_once()
            self.assertTrue(native.call_args.kwargs["packed"])
            _, reference = render(data, config._replace(binning_sort_mode="torch"))
            native.assert_called_once()
        for got, want in zip(actual, reference, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_packed_rgb_state_survives_option_change(self):
        data = scene(sh=True, count=64)
        config = settings()._replace(image_height=1, image_width=1)
        with dsl("forge"):
            def forward(option):
                saved_masks = []

                def pack(tensor):
                    if tensor.dtype == torch.uint8:
                        saved_masks.append(tensor.shape)
                    return tensor

                with patch.dict(os.environ, GSWARP_FORGE_PACK_RGB_MASK=option):
                    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                        radii, outputs = render(data, config)
                return radii, outputs, saved_masks

            ref_radii, ref_outputs, plain_masks = forward("0")
            radii, outputs, masks = forward("1")
            self.assertEqual(plain_masks, [])
            self.assertEqual(masks, [(64,)])
            self.assertTrue(torch.equal(radii, ref_radii))
            for actual, reference in zip(outputs, ref_outputs, strict=True):
                self.assertTrue(torch.equal(actual.view(torch.int32), reference.view(torch.int32)))
            inputs = [data["sh"], *(p for p in parameters(data) if p is not data["sh"])]
            with patch.dict(os.environ, GSWARP_FORGE_PACK_RGB_MASK="0"):
                got = torch.autograd.grad(outputs[0].sum(), inputs)
            with patch.dict(os.environ, GSWARP_FORGE_PACK_RGB_MASK="1"):
                want = torch.autograd.grad(ref_outputs[0].sum(), inputs)
            self.assertGreater(torch.count_nonzero(got[0]).item(), 0)
            for actual, reference in zip(got, want, strict=True):
                self.assertTrue(torch.equal(actual.view(torch.int32), reference.view(torch.int32)))

    def test_packed_rgb_clamp_bits(self):
        from gswarp._internal.backends.forge import appearance
        from gswarp._internal.backends.forge.geometry import points
        from gswarp._internal.backends.forge.runtime import execution_context, launch, ti

        @ti.kernel
        def clamp(values: points, features: points, masks: appearance.rgb_masks):
            for i in range(values.shape[0]):
                features[i], masks[i] = appearance.clamp_and_mask(values[i])

        # Include both signs of zero, subnormal numbers, infinities and NaN payloads.
        patterns = [0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
                    0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f800000,
                    0xff800000, 0x7fc01234, 0xffc01234, 0x7f801234, 0xff801234]
        words = torch.tensor(patterns, dtype=torch.int64, device="cuda").int()
        rgb = torch.cartesian_prod(words, words, words).view(torch.float32)
        features = torch.empty_like(rgb)
        masks = rgb.new_empty(len(rgb), dtype=torch.uint8)
        positions = torch.ones_like(rgb)
        camera = rgb.new_zeros(3)
        sh = rgb.new_ones((len(rgb), 1, 3))
        with execution_context(rgb.device):
            launch(clamp, rgb, features, masks)
            self.assertTrue(torch.equal(features.view(torch.int32), rgb.clamp_min(0).view(torch.int32)))

            def adjoint(kernel, state):
                gs, gp = torch.empty_like(sh), torch.zeros_like(positions)
                launch(kernel, positions, camera, sh, 1, state, positions, gs, gp)
                return gs, gp

            ordinary = adjoint(appearance.backward, rgb)
            packed = adjoint(appearance.backward_masked, masks)
            for actual, reference in zip(packed, ordinary, strict=True):
                self.assertTrue(torch.equal(actual.view(torch.int32), reference.view(torch.int32)))

    def test_sparse_sh_preserves_zero_rows_and_unused_degrees(self):
        from gswarp._internal.backends.forge import tiles

        data = scene(sh=True, count=97)
        with dsl("forge"):
            for degree in (1, 3):
                config = settings()._replace(depth_mode="none", sh_degree=degree)
                grads = []
                for sparse in (False, True):
                    with patch.object(tiles, "prefer_sparse_sh", return_value=sparse):
                        radii, outputs = render(data, config)
                        grads.append(torch.autograd.grad(outputs[0].sum(), (data["sh"], data["means3D"])))
                for got, ref in zip(grads[1], grads[0]):
                    torch.testing.assert_close(got, ref, rtol=3e-5, atol=2e-6)
                self.assertTrue((radii == 0).any())
                self.assertEqual(grads[1][0][radii == 0].count_nonzero().item(), 0)
                self.assertEqual(grads[1][0][:, (degree + 1) ** 2:].count_nonzero().item(), 0)

    def test_alpha_loss_with_only_trainable_colors_skips_raster_adjoint(self):
        from gswarp._internal.backends.forge import tiles

        data = {k: v.detach().requires_grad_(k == "colors_precomp") for k, v in scene().items()}
        with dsl("forge"):
            _, outputs = render(data, settings())
            with patch.object(tiles, "raster_kernels", wraps=tiles.raster_kernels) as select:
                grad, = torch.autograd.grad(outputs[2].sum(), data["colors_precomp"])
                select.assert_not_called()
        torch.testing.assert_close(grad, torch.zeros_like(data["colors_precomp"]))

    def test_frozen_leaves_and_missing_cotangents_match_full_adjoint(self):
        config = settings()._replace(depth_mode="accumulated")
        data = scene(sh=True, count=47)
        # Evaluate the full adjoint with explicit zeros. A second graph freezes
        # the other leaves and only consumes the indicated outputs.
        cases = (
            (("means3D",), (0,)), (("sh",), (0,)), (("means2D",), (0,)),
            (("scales",), (4,)), (("rotations",), (5,)), (("means3D",), (3,)),
            (("opacities",), (2,)), (("sh", "means2D"), (1,)),
            (("opacities", "sh"), (3, 5)), (("scales", "sh"), (0, 2, 5)),
        )
        with dsl("forge"):
            _, full = render(data, config)
            live = []
            for names, outputs in cases:
                with self.subTest(names=names, outputs=outputs):
                    inputs = {k: v.detach().requires_grad_(k in names) for k, v in data.items()}
                    _, partial = render(inputs, config)
                    weights = [torch.ones_like(v) if j in outputs else torch.zeros_like(v)
                               for j, v in enumerate(full)]
                    expected = torch.autograd.grad(full, [data[k] for k in names], weights, retain_graph=True)
                    loss = sum(partial[j].sum() for j in outputs)
                    live.append((loss, [inputs[k] for k in names], expected))
            for loss, leaves, expected in reversed(live):
                actual = torch.autograd.grad(loss, leaves)
                for got, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, want, rtol=4e-5, atol=2e-5)

    def test_rgb_only_adjoint_with_depth_output(self):
        data = scene(count=47)
        opacity = data["opacities"].detach().clone()
        config = settings()._replace(depth_mode="inverse")
        for route in ("pixel", "warp32", "subgroup"):
            with self.subTest(route=route), dsl("forge"), patch.dict(os.environ, GSWARP_FORGE_RASTER=route):
                _, (rgb, depth, *_) = render(data, config)
                leaves = parameters(data)
                reference = torch.autograd.grad(rgb.sum() + 0 * depth.sum(), leaves, retain_graph=True)
                actual = torch.autograd.grad(rgb.sum(), leaves)
                for got, want in zip(actual, reference, strict=True):
                    torch.testing.assert_close(got, want, rtol=5e-5, atol=2e-5)
                torch.testing.assert_close(data["opacities"], opacity, rtol=0, atol=0)

    def test_standard_outputs_and_gradients(self):
        s = settings()
        # Nontrivial camera rotation, perspective division, hidden points and edge tiles.
        s.viewmatrix[:2, :2] = torch.tensor([[0.8, 0.6], [-0.6, 0.8]], device="cuda")
        s.projmatrix[2, 3] = 0.4
        s = s._replace(scale_modifier=1.2)
        for sh in (False, True):
            for cov in (False, True):
                with self.subTest(sh=sh, cov=cov):
                    data = scene(sh, cov)
                    with dsl("warp"):
                        radii, out = render(data, s)
                        weights = [
                            torch.cos(torch.arange(t.numel(), device=t.device)).reshape_as(t)
                            for t in out
                        ]
                        expected = gradients(out, data, weights)
                    with dsl("forge"):
                        r, actual = render(data, s)
                        visible = GaussianRasterizer(s).markVisible(data["means3D"])
                    torch.testing.assert_close(visible, data["means3D"][:, 2] > 0.2)
                    torch.testing.assert_close(r, radii)
                    for a, b in zip(actual, out):
                        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
                    with dsl("warp"):
                        g = gradients(actual, data, weights)
                    for a, b in zip(g, expected):
                        torch.testing.assert_close(a, b, atol=1e-3, rtol=3e-5)
                        self.assertLess(float((a - b).norm()), 1e-5 * max(float(b.norm()), 1.0))

    def test_lifetimes_and_nondefault_stream(self):
        s = settings()
        a, b = scene(), scene()
        with torch.no_grad():
            b["opacities"].mul_(0.37)
            b["means3D"][:, 0].add_(0.13)
        with dsl("forge"):
            expected = [
                gradients(render(d, s)[1][:1], d, [torch.ones(3, 35, 49, device="cuda")])
                for d in (a, b)
            ]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                live = []
                for d in (a, b):
                    d["colors_precomp"] = (
                        d["colors_precomp"].T.contiguous().T.detach().requires_grad_()
                    )
                    live.append(render(d, s)[1][0].sum())
                with dsl("warp"):
                    results = [
                        torch.autograd.grad(loss, parameters(d))
                        for loss, d in zip(reversed(live), (b, a))
                    ]
            torch.cuda.current_stream().wait_stream(stream)
        for actual, ref in zip(reversed(results), expected):
            for x, y in zip(actual, ref):
                torch.testing.assert_close(x, y, atol=3e-4, rtol=2e-5)

    def test_saturated_ties_and_depth_snapshot(self):
        data = scene(count=64)
        s = settings()
        with torch.no_grad():
            data["means3D"][:] = torch.tensor([0, 0, 2], device="cuda")
            data["scales"].fill_(0.3)
            data["opacities"].fill_(0.95)
        original = get_compute_depth()
        try:
            for enabled in (True, False):
                set_compute_depth(enabled)
                with dsl("warp"):
                    r, out = render(data, s)
                    weights = [torch.ones_like(t) for t in out]
                    expected = gradients(out, data, weights)
                with dsl("forge"):
                    actual_r, actual = render(data, s)
                    set_compute_depth(not enabled)
                    result = gradients(actual, data, weights)
                torch.testing.assert_close(r, actual_r)
                for a, b in zip(actual, out):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
                for a, b in zip(result, expected):
                    torch.testing.assert_close(a, b, atol=3e-3, rtol=1e-4)
        finally:
            set_compute_depth(original)

    def test_empty_and_culled(self):
        s = settings()
        with dsl("forge"):
            for n in (0, 4):
                data = scene(count=n)
                with torch.no_grad():
                    data["means3D"][:, 2] = 0
                r, out = render(data, s)
                torch.testing.assert_close(out[0], s.bg[:, None, None].expand_as(out[0]))
                self.assertFalse(r.any())
                g = gradients(out, data, [torch.ones_like(t) for t in out])
                self.assertTrue(all(not v.any() for v in g))

    def test_flow_spans_multiple_warps_and_keeps_accepted_order(self):
        from gswarp import rasterizer_flow as flow

        data = scene(count=97)
        cfg = flow.GaussianRasterizationSettings(**settings()._asdict())
        with torch.no_grad():
            data["means3D"][:] = data["means3D"].new_tensor([0, 0, 2])
            data["scales"].fill_(0.2)
            data["opacities"].fill_(0.02)
            data["opacities"][::5] = 0.0
        # Equal depth, noncontributors throughout the list, and a partial final warp.
        old = flow.get_flow_topk()
        try:
            flow.set_flow_topk(96)
            results = []
            for backend in ("warp", "forge"):
                with dsl(backend):
                    out = flow.rasterize_gaussians(**data, raster_settings=cfg)
                    grads = torch.autograd.grad(out[0].mean() + out[3].mean(), parameters(data))
                    results.append((out, grads))
            ids = results[1][0][7][:, 17, 24]
            self.assertEqual(ids[ids >= 0].tolist(), [i for i in range(97) if i % 5])
            for left, right in zip(*results, strict=True):
                for a, b in zip(left, right, strict=True):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=4e-5)
        finally:
            flow.set_flow_topk(old)

    def test_scale_modifier_gradient_by_finite_difference(self):
        data = scene(count=1)
        s = settings()._replace(scale_modifier=1.2)
        with torch.no_grad():
            data["means3D"][:] = torch.tensor([0.0, 0.0, 2.0], device="cuda")
            data["scales"][:] = torch.tensor([0.14, 0.18, 0.11], device="cuda")
            data["rotations"][:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        scale = data["scales"]

        def sample(scales):
            return render(dict(data, scales=scales), s)[1][2][0, 17, 26]

        with dsl("forge"):
            actual = torch.autograd.grad(sample(scale), scale)[0][0, 0]
            delta = torch.tensor([[1e-4, 0.0, 0.0]], device="cuda")
            with torch.no_grad():
                expected = (sample(scale + delta) - sample(scale - delta)) / (2e-4)
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)

    def test_raster_pixels_beyond_first_grid_stride(self):
        data = scene(count=9)
        config = settings()._replace(image_width=256, image_height=149)
        with torch.no_grad():
            data["means3D"][:, 1:] = data["means3D"].new_tensor([0.88, 2.0])
        results = []
        for backend in ("warp", "forge"):
            with dsl(backend):
                _, outputs = render(data, config)
                loss = outputs[0][:, 128:].mean()
                self.assertGreater(outputs[2][:, 128:].max().item(), 0.1)
                results.append((outputs, torch.autograd.grad(loss, parameters(data))))
        for left, right in zip(*results, strict=True):
            for a, b in zip(left, right, strict=True):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=4e-5)

    def test_retained_backward_and_storage_retirement(self):
        data = scene(count=512)
        s = settings()
        with dsl("forge"):
            image = render(data, s)[1][0]
            loss = image.sum()
            retained = torch.autograd.grad(loss, parameters(data), retain_graph=True)
            repeated = torch.autograd.grad(loss, parameters(data))
            for a, b in zip(retained, repeated):
                torch.testing.assert_close(a, b, atol=3e-4, rtol=2e-5)
            del retained, repeated, image, loss

            def live_bytes():
                gc.collect()
                torch.cuda.synchronize()
                return torch.cuda.memory_allocated()

            base = live_bytes()
            for _ in range(20):
                torch.autograd.grad(render(data, s)[1][0].sum(), parameters(data))
            self.assertLessEqual(live_bytes(), base + 65536)

    def test_ssim_and_knn(self):
        torch.manual_seed(44)
        x, y = (
            torch.rand(2, 3, 17, 23, device="cuda").transpose(2, 3),
            torch.rand(2, 3, 23, 17, device="cuda"),
        )
        x.requires_grad_()
        pts = torch.randn(207, 6, device="cuda")[:, ::2]
        pts[5:9] = pts[0]
        for padding in ("valid", "same"):
            with dsl("warp"):
                loss = fused_ssim(x, y, padding)
                (ref,) = torch.autograd.grad(loss, x)
            with dsl("forge"):
                train = fused_ssim(x, y, padding)
                infer = fused_ssim(x, y, padding, False)
                (actual,) = torch.autograd.grad(train, x)
            torch.testing.assert_close(train, loss, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(infer, train)
            torch.testing.assert_close(actual, ref, rtol=2e-4, atol=2e-7)
        exact = torch.cdist(pts, pts, compute_mode="donot_use_mm_for_euclid_dist").square()
        exact.fill_diagonal_(float("inf"))
        expected = exact.topk(3, largest=False).values.mean(1)
        for name in ("warp", "forge"):
            with dsl(name):
                torch.testing.assert_close(distCUDA2(pts), expected)

    @unittest.skipUnless(
        importlib.util.find_spec("diff_gaussian_rasterization"), "native CUDA rasterizer"
    )
    def test_native_rasterizer(self):
        import diff_gaussian_rasterization as native

        for use_sh in (False, True):
            data = scene(sh=use_sh)
            s = settings()
            with dsl("forge"):
                r, out = render(data, s)
            weights = torch.cos(torch.arange(out[0].numel(), device="cuda")).reshape_as(out[0])
            color, radii, _ = native.rasterize_gaussians(**data, raster_settings=s)
            torch.testing.assert_close(out[0], color, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(r, radii)
            ours = gradients(out[:1], data, [weights])
            ref = gradients((color,), data, [weights])
            for a, b in zip(ours, ref):
                torch.testing.assert_close(a, b, atol=5e-4, rtol=5e-5)

    @unittest.skipUnless(
        importlib.util.find_spec("simple_knn") and importlib.util.find_spec("fused_ssim"),
        "native CUDA SSIM and KNN",
    )
    def test_native_ssim_knn(self):
        from fused_ssim import fused_ssim as native_ssim
        from simple_knn._C import distCUDA2 as native_knn

        torch.manual_seed(304)
        x, y = (
            torch.rand(2, 3, 32, 25, device="cuda", requires_grad=True),
            torch.rand(2, 3, 32, 25, device="cuda"),
        )
        with dsl("forge"):
            for pad in ("same", "valid"):
                ours, native = fused_ssim(x, y, pad), native_ssim(x, y, pad)
                torch.testing.assert_close(ours, native, rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(
                    torch.autograd.grad(ours, x)[0],
                    torch.autograd.grad(native, x)[0],
                    rtol=2e-4,
                    atol=2e-7,
                )
            pts = torch.randn(1029, 3, device="cuda")
            torch.testing.assert_close(distCUDA2(pts), native_knn(pts))


if __name__ == "__main__":
    unittest.main()
