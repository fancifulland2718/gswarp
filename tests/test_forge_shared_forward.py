"""Compare all forward outputs across a partial tile and multiple shared-memory batches."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class SharedForwardTests(unittest.TestCase):
    def check_arch(self, arch):
        run = subprocess.run([sys.executable, __file__, arch], capture_output=True, text=True)
        if run.returncode == 77:
            self.skipTest(f"{arch} unavailable")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_cuda(self):
        self.check_arch("cuda")

    def test_vulkan(self):
        self.check_arch("vulkan")


def worker(arch):
    import numpy as np
    import taichi_forge as ti

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gswarp._internal.backends.forge import tiles, tiles_shared
    from gswarp._internal.backends.forge.runtime import launch

    backend = getattr(ti, arch)
    if not ti.lang.misc.is_arch_supported(backend):
        sys.exit(77)
    ti.init(arch=backend, enable_fallback=False)
    if backend == ti.vulkan and tiles.vulkan_raster_caps()["workgroup_limit"] < 256:
        sys.exit(77)
    h, w, n, top_k = 17, 33, 530, 3
    rng = np.random.default_rng(42)
    # The top middle tile saturates early. On the bottom right only candidates
    # in the third batch contribute. Some full and partial tiles are empty.
    xy = np.zeros((n, 2), np.float32)
    xy[:300] = [18, 2]
    xy[512:] = [32, 16]
    inputs = [np.array([[0, 0], [0, 530], [0, 0], [7, 7], [510, 515], [0, 530]], np.int32),
              np.arange(n, dtype=np.int32), xy, np.tile([1, 0, 1], (n, 1)).astype(np.float32),
              np.full(n, 0.75, np.float32), rng.random((n, 3), dtype=np.float32),
              rng.random(n, dtype=np.float32), np.array([.1, .2, .3], np.float32)]

    def results(kernel, use_depth):
        outputs = [np.zeros((c, h, w), np.float32) for c in (3, 1, 1)]
        outputs += [np.zeros((h, w), np.int32), np.zeros((1, h, w), np.float32)]
        flow = [np.full(top_k * h * w, -1, np.int32), np.zeros(top_k * h * w, np.float32),
                np.zeros(2 * top_k * h * w, np.float32)]
        args = []
        for value, param in zip([*inputs, int(use_depth), *outputs, top_k, use_depth, *flow],
                                kernel._primal.arguments, strict=True):
            if isinstance(value, np.ndarray):
                arr = ti.ndarray(param.annotation.dtype, value.shape[:param.annotation.ndim])
                arr.from_numpy(value)
                value = arr
            args.append(value)
        launch(kernel, *args)
        return [args[i].to_numpy() for i in (9, 10, 11, 12, 13, 16, 17, 18)]

    for use_depth in (False, True):
        expected = results(tiles.render, use_depth)
        actual = results(tiles_shared.render, use_depth)
        assert 0 < expected[3][2, 18] < 256 and expected[3][-1, -1] > 512
        for got, ref in zip(actual, expected, strict=True):
            if ref.dtype == np.int32:
                np.testing.assert_array_equal(got, ref)
            else:
                np.testing.assert_allclose(got, ref, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    worker(sys.argv[1])
