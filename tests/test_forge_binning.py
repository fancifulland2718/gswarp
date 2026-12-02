"""Compare exact tile ranges and depth-ordered IDs for all coverage/sort contracts."""

import importlib.util
import unittest

import torch
from test_forge_cuda import dsl, scene, settings

from gswarp._internal.api.runtime_context import runtime_overrides
from gswarp._internal.backends.select import resolve_backend
from gswarp._internal.methods.contracts import RasterPipelineInputs


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class BinningTests(unittest.TestCase):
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
                                with runtime_overrides(
                                    backend,
                                    s._replace(binning_sort_mode=sort),
                                    coverage_contract=plan.spec.coverage,
                                ):
                                    pp = plan.stages.preprocess(p)
                                    bins = plan.stages.binning(pp, s.image_height, s.image_width)
                                    # Warp's cached workspace can be recycled by the following call.
                                    found.append((bins.ranges.clone(), bins.point_list.clone()))
                            finally:
                                backend.set_tile_coverage_mode(prev)
                    for a, b in zip(*found):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
