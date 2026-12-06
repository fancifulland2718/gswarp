"""Check Morton encoding and pruning, including partial boxes and degenerate axes."""

import importlib.util
import unittest
from unittest.mock import patch

import torch

from gswarp.knn import distCUDA2


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class MortonTests(unittest.TestCase):
    def test_encoding(self):
        from gswarp._internal.backends.forge import morton
        from gswarp._internal.backends.forge.runtime import execution_context, launch

        points = torch.tensor(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
            device="cuda",
            dtype=torch.float32,
        )
        codes = points.new_empty(len(points), dtype=torch.int32)
        with execution_context(points.device):
            launch(morton.encode, points, points.amin(0), points.amax(0), codes)
        self.assertEqual(codes.tolist(), [0, 0x09249249, 0x12492492, 0x24924924, 0x3FFFFFFF])

    def test_distance(self):
        g = torch.Generator(device="cuda").manual_seed(91)
        points = torch.rand((1031, 6), device="cuda", generator=g)[:, ::2]
        points[5:9] = points[0].clone()
        points[:, 1] = -12.0
        oracle = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
        expected = oracle.topk(4, largest=False).values[:, 1:].square().mean(1)
        with patch.dict("os.environ", GSWARP_DSL="warp"):
            warp = distCUDA2(points)
        with patch.dict("os.environ", GSWARP_DSL="forge", GSWARP_FORGE_KNN="morton"):
            forge = distCUDA2(points)
        for ref in (warp, expected):
            torch.testing.assert_close(forge, ref, atol=2e-7, rtol=2e-5)
