"""Compare the two Vulkan subgroup write paths at the sparse/dense boundary."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class SubgroupWriteTests(unittest.TestCase):
    def test_sparse_and_dense_writes(self):
        worker = subprocess.run([sys.executable, __file__, "--worker"], capture_output=True, text=True)
        if worker.returncode == 77:
            self.skipTest("requires Vulkan compute subgroup arithmetic and FP32 atomics")
        self.assertEqual(worker.returncode, 0, worker.stdout + worker.stderr)


def check_writes():
    import numpy as np
    import taichi_forge as ti

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gswarp._internal.backends.forge import tiles, tiles_subgroup

    if not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    try:
        tiles.select_raster("subgroup_vote", ti.vulkan, tiles.vulkan_raster_caps())
    except ValueError:
        sys.exit(77)

    # One Gaussian and one 16x2 group. The last-contributor image selects
    # the active lanes; small populations leave the first lane inactive.
    h, w = 2, 16
    last = np.zeros((h, w), np.int32)
    f32 = np.float32
    inputs = (np.array([[0, 1]], np.int32), np.array([0], np.int32),
              f32([[7, 1]]), f32([[0.01, 0, 0.02]]), f32([0.4]), f32([[0.2, 0.4, 0.6]]),
              f32([2]), f32([0, 0, 0]), 1, np.full((1, h, w), 0.7, np.float32), last,
              np.ones((3, h, w), np.float32), np.ones((1, h, w), np.float32),
              np.ones((1, h, w), np.float32))

    for count in (0, 1, 4, 5, 32):
        last.flat[:] = np.roll(np.arange(h * w) < count, 3)
        results = []
        caps = tiles.vulkan_raster_caps()
        variants = [(False, False), (True, False)]
        if caps["subgroup_size"] == 32 and caps["subgroup_shuffle_relative"]:
            variants += [(False, True), (True, True)]
        for sparse, shuffle in variants:
            outputs = [np.zeros(shape, np.float32) for shape in ((1, 2), (1, 3), (1,), (1, 3), (1,))]
            tiles_subgroup.subgroup_adjoint(True, sparse_writes=sparse, shuffle=shuffle)(*inputs, *outputs)
            results.append(outputs)
        assert bool(results[0][3].any()) == bool(count)
        for candidate in results[1:]:
            for dense, value in zip(results[0], candidate, strict=True):
                np.testing.assert_allclose(value, dense, rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        check_writes()
    else:
        unittest.main()
