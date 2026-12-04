"""Regression checks for reused pair storage and live autograd graphs."""

import importlib.util
import shutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class TileWorkspaceTests(unittest.TestCase):
    def test_emission_consumes_integer_coverage_and_rejects_stale_counts(self):
        from gswarp._internal.backends.forge import standard
        from gswarp._internal.backends.forge.runtime import execution_context, ti

        program = ti.lang.impl.get_runtime().prog
        arch = program.config().arch if program else (ti.cuda if torch.cuda.is_available() else ti.cpu)
        device = torch.device("cuda:0" if arch == ti.cuda else "cpu")
        name = {ti.cuda: "cuda", ti.vulkan: "vulkan", ti.cpu: "cpu"}[arch]
        with execution_context(device, execution_arch=name):
            # Exercise both words of the 64-tile mask and a transposed sweep.
            p = SimpleNamespace(
                rect=torch.tensor([[0, 0, 8, 8], [1, 0, 3, 40]], device=device, dtype=torch.int32),
                proj_2d=torch.zeros(2, 2, device=device), conic_2d=torch.zeros(2, 3, device=device),
                opacity=torch.ones(2, device=device), depth=torch.tensor([1., 2.], device=device),
                radii=torch.ones(2, device=device, dtype=torch.int32), coverage_mode=2, counts=None,
            )
            bins = standard._build_known_size_bins(p, 8, 40, "warp_radix")
            self.assertEqual(torch.bincount(bins.point_list.long()).tolist(), [64, 80])
            for tile, (a, b) in enumerate(bins.ranges.tolist()):
                expected = ([0] if tile // 8 < 8 else []) + ([1] if tile % 8 in (1, 2) else [])
                self.assertEqual(bins.point_list[a:b].tolist(), expected)
            p.counts = torch.tensor([65, 80], dtype=torch.int32, device=device)
            with self.assertRaises(OverflowError):
                standard._build_known_size_bins(p, 8, 40, "warp_radix")
            if arch == ti.cuda:
                from gswarp.forge import tile_sort_workspace
                with tile_sort_workspace(200, provider="device_prefix"), \
                        patch.object(standard, "get_active_binning_sort_mode", return_value="warp_radix"):
                    with self.assertRaises(OverflowError):
                        standard._build_binning_state(p, 640, 128)
            # Two long sweeps exceed the initial four coverage records on CUDA.
            p.rect[:] = torch.tensor([0, 0, 8, 40], device=device)
            p.counts[:] = 320
            p.depth[:] = torch.tensor([2., 1.], device=device)
            for mode in ("warp_radix", "warp_depth_stable_tile"):
                bins = standard._build_known_size_bins(p, 8, 40, mode)
                self.assertEqual(bins.point_list.tolist(), [1, 0] * 320)
            if arch == ti.cuda:
                with tile_sort_workspace(1, provider="device_prefix"), \
                        patch.object(standard, "get_active_binning_sort_mode", return_value="warp_radix"):
                    self.assertEqual(standard._build_binning_state(p, 640, 128).point_list.tolist(), [1, 0] * 320)

    def test_counts_ties_fallback_and_scope(self):
        from gswarp._internal.backends.forge import standard
        from gswarp._internal.backends.forge.runtime import execution_context, ti
        from gswarp._internal.backends.forge.tile_workspace import current_tile_sort_workspace
        from gswarp.forge import tile_sort_workspace

        # Other tests also initialize Forge. Use its active device if present.
        program = ti.lang.impl.get_runtime().prog
        arch = program.config().arch if program else (ti.cuda if torch.cuda.is_available() else ti.cpu)
        name = {ti.cuda: "cuda", ti.vulkan: "vulkan", ti.cpu: "cpu"}[arch]
        device = torch.device("cuda:0" if arch == ti.cuda else "cpu")
        with execution_context(device, execution_arch=name):
            providers = [("native", None), ("prefix", None)]
            if arch == ti.cuda:
                providers.extend([("device_prefix", None), ("device_native", None)])
            if arch == ti.vulkan and (dxc := shutil.which("dxc")):
                providers.append(("fidelityfx", dxc))
            for provider, compiler in providers:
                with tile_sort_workspace(6, provider=provider, compiler_path=compiler):
                    workspace = current_tile_sort_workspace()
                    with self.assertRaisesRegex(RuntimeError, "unwind"):
                        with tile_sort_workspace(1):
                            raise RuntimeError("unwind")
                    self.assertIs(current_tile_sort_workspace(), workspace)
                    for mode in ("warp_depth_stable_tile", "warp_radix", "torch"):
                        with patch.object(standard, "get_active_binning_sort_mode", return_value=mode):
                            for lengths in ([2, 2, 2], [0, 0, 0], [0, 1, 0], [3, 3, 2], [2, 0, 1]):
                                p = SimpleNamespace(
                                    counts=torch.tensor(lengths, dtype=torch.int32, device=device),
                                    depth=torch.tensor([2., 1., 1.], device=device),
                                    rect=torch.tensor([[0, 0, n, 1] for n in lengths],
                                                      dtype=torch.int32, device=device),
                                    proj_2d=torch.zeros(3, 2, device=device),
                                    conic_2d=torch.zeros(3, 3, device=device),
                                    opacity=torch.ones(3, device=device), coverage_mode=0,
                                    radii=torch.ones(3, dtype=torch.int32, device=device),
                                )
                                bins = standard._build_binning_state(p, 16, 48)
                                expected = []
                                bounds = []
                                for tile in range(3):
                                    start = len(expected)
                                    expected.extend(i for i in (1, 2, 0) if tile < lengths[i])
                                    bounds.append([start, len(expected)] if len(expected) > start else [0, 0])
                                self.assertEqual(bins.point_list.tolist(), expected)
                                self.assertEqual(bins.ranges.tolist(), bounds)
                    layouts = {False} if provider == "fidelityfx" else {True, False}
                    self.assertEqual({packed for packed, _ in workspace.plans}, layouts)
                    if provider in ("native", "device_native"):
                        # Reuse the same capacity across bit-width changes. The
                        # last valid tile and its equal-depth pairs precede padding.
                        with patch.object(standard, "get_active_binning_sort_mode", return_value="warp_radix"):
                            for tile_count in (4, 9, 4):
                                last = tile_count - 1
                                p.rect[:] = torch.tensor([[last, 0, tile_count, 1], [0, 0, 1, 1],
                                                          [last, 0, tile_count, 1]], device=device)
                                p.counts[:] = 1
                                p.depth[:] = 1.
                                bins = standard._build_binning_state(p, 16, tile_count * 16)
                                self.assertEqual(bins.point_list.tolist(), [1, 0, 2])
                                self.assertEqual(bins.ranges[-1].tolist(), [1, 3])
                self.assertTrue(workspace.closed)
                self.assertFalse(workspace.plans)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_delayed_backward_on_producer_stream_matches_warp(self):
        from test_forge_cuda import dsl, parameters, render, scene, settings

        from gswarp.forge import tile_sort_workspace

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            a, b = scene(count=73), scene(count=47)
            s = settings()._replace(binning_sort_mode="warp_depth_stable_tile")
            configs = [s, s._replace(scale_modifier=2.0)]
            with dsl("warp"):
                refs = [render(d, cfg) for d, cfg in zip((a, b), configs)]
                grads = [torch.autograd.grad(out[0].mean(), parameters(d))
                         for (_, out), d in zip(refs, (a, b))]
            for provider in ("native", "device_native", "prefix", "device_prefix"):
                with dsl("forge"), tile_sort_workspace(2048, provider=provider):
                    outputs = [render(d, cfg) for d, cfg in zip((a, b), configs)]
                for j in (1, 0):
                    radii, out = outputs[j]
                    torch.testing.assert_close(radii, refs[j][0], rtol=0, atol=0)
                    for actual, target in zip(out, refs[j][1]):
                        torch.testing.assert_close(actual, target, rtol=2e-5, atol=2e-5)
                    actual = torch.autograd.grad(out[0].mean(), parameters((a, b)[j]))
                    for value, target in zip(actual, grads[j]):
                        torch.testing.assert_close(value, target, rtol=3e-5, atol=2e-6)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("diff_gaussian_rasterization"),
        "requires the native CUDA rasterizer",
    )
    def test_native_cuda_oracle(self):
        from benchmarks.dsl_accuracy import native_raster, scene, settings
        from gswarp.forge import tile_sort_workspace

        for provider in ("native", "prefix", "device_prefix"):
            with tile_sort_workspace(4096, provider=provider):
                for mode in ("warp_radix", "warp_depth_stable_tile"):
                    for points in (81, 47):
                        config = settings()._replace(scale_modifier=1.0, binning_sort_mode=mode)
                        errors = native_raster(scene(count=points), config)
                        self.assertEqual(errors["radii"]["mismatches"], 0)
                        self.assertLess(errors["color"]["max_abs"], 2e-5)
                        for gradient in errors["gradients"].values():
                            if gradient["relative_l2"] is not None:
                                self.assertLess(gradient["relative_l2"], 1e-5)
                            else:
                                self.assertLess(gradient["max_abs"], 1e-5)
