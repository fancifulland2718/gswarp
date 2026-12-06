"""Compare exact tile ranges and depth-ordered IDs for all coverage/sort contracts."""

import importlib.util
import unittest

import torch
from test_forge_cuda import dsl, parameters, render, scene, settings

from gswarp._internal.api.runtime_context import bind_execution_options, resolve_execution_options
from gswarp._internal.backends.select import resolve_backend
from gswarp._internal.methods.contracts import RasterPipelineInputs


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class BinningTests(unittest.TestCase):
    def test_global_depth_coverage_and_delayed_backward(self):
        from gswarp._internal.backends.forge import standard

        cfg = settings()._replace(image_width=143, image_height=137)
        data = scene(count=58)
        with torch.no_grad():
            data["means3D"][1:11] = torch.tensor([0, 0, 2.0], device="cuda")
            data["scales"][1:11] *= 14
            data["opacities"][1:11] = 0.98
            data["opacities"][11:13] = 1 / 255
        inputs = parameters(data)
        old_coverage = standard.get_tile_coverage_mode()
        try:
            with dsl("forge"):
                live = []
                for mode in ("snugbox", "conic_rect", "accutile_sweep"):
                    standard.set_tile_coverage_mode(mode)
                    r, tiled = render(data, cfg._replace(binning_sort_mode="warp_radix"))
                    actual_r, global_outputs = render(data, cfg._replace(binning_sort_mode="global_depth"))
                    torch.testing.assert_close(actual_r, r, atol=0, rtol=0)
                    for actual, expected in zip(global_outputs, tiled, strict=True):
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
                    expected = torch.autograd.grad(tiled[0].square().mean() + tiled[1].mean(), inputs)
                    live.append((global_outputs[0].square().mean() + global_outputs[1].mean(), expected))
                for loss, expected in reversed(live):
                    for actual, ref in zip(torch.autograd.grad(loss, inputs), expected, strict=True):
                        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=3e-5)
                for n in (0, 5):
                    hidden = scene(count=n)
                    with torch.no_grad():
                        hidden["means3D"][:, 2] = -1
                    for sort in ("warp_radix", "global_depth"):
                        radii, out = render(hidden, cfg._replace(binning_sort_mode=sort))
                        self.assertEqual(int(radii.count_nonzero()), 0)
                        torch.testing.assert_close(out[0], cfg.bg[:, None, None].expand_as(out[0]))
                        for grad in torch.autograd.grad(out[0].sum(), parameters(hidden)):
                            self.assertEqual(int(grad.count_nonzero()), 0)
        finally:
            standard.set_tile_coverage_mode(old_coverage)

    def test_pair_lists(self):
        s = settings()._replace(image_width=177, image_height=161)
        d = scene(count=20)
        with torch.no_grad():
            d["scales"][:, 0] *= 32
            d["scales"][:, 1:] *= 3
            d["means3D"][2:5, 2] = 1.15
        p = RasterPipelineInputs(
            s.bg,
            d["means3D"],
            d["colors_precomp"],
            d["opacities"],
            d["scales"],
            d["rotations"],
            s.scale_modifier,
            d["cov3Ds_precomp"],
            s.viewmatrix,
            s.projmatrix,
            s.tanfovx,
            s.tanfovy,
            s.image_height,
            s.image_width,
            d["sh"],
            s.sh_degree,
            s.campos,
            False,
        )
        for coverage in ("snugbox", "conic_rect", "accutile_sweep"):
            for sort in ("torch", "warp_radix", "warp_depth_stable_tile"):
                with self.subTest(coverage=coverage, sort=sort):
                    found = []
                    for name in ("warp", "forge"):
                        with dsl(name):
                            plan = resolve_backend("baseline_3dgs")
                            backend = plan.backend
                            prev = backend.get_tile_coverage_mode()
                            try:
                                backend.set_tile_coverage_mode(coverage)
                                options = resolve_execution_options(
                                    backend,
                                    s._replace(binning_sort_mode=sort),
                                    coverage_contract=plan.spec.coverage,
                                )
                                with bind_execution_options(backend, options):
                                    pp = plan.stages.preprocess(p)
                                    bins = plan.stages.binning(pp, s.image_height, s.image_width)
                                    # Warp's cached workspace can be recycled by the following call.
                                    found.append((bins.ranges.clone(), bins.point_list.clone()))
                            finally:
                                backend.set_tile_coverage_mode(prev)
                    for a, b in zip(*found):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
