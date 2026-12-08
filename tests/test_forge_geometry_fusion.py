"""Compare fused geometry with separate projection/covariance adjoints."""

import argparse
import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class GeometryFusionTests(unittest.TestCase):
    def check_arch(self, arch):
        result = subprocess.run([sys.executable, __file__, arch], capture_output=True, text=True)
        if result.returncode == 77:
            self.skipTest(f"{arch} unavailable")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cpu(self):
        self.check_arch("cpu")

    def test_cuda(self):
        self.check_arch("cuda")

    def test_vulkan(self):
        self.check_arch("vulkan")


def worker(arch, reference_path=None):
    import numpy as np
    import taichi_forge as ti

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gswarp._internal.backends.forge import geometry

    backend = getattr(ti, arch)
    if not ti.lang.misc.is_arch_supported(backend):
        sys.exit(77)
    ti.init(arch=backend, enable_fallback=False, cpu_max_num_threads=4, offline_cache=False)
    reference = geometry
    if reference_path is not None:
        # A frozen pre-edit source also verifies the shared-helper refactor.
        name = "gswarp._internal.backends.forge._geometry_fusion_reference"
        spec = importlib.util.spec_from_file_location(name, reference_path)
        reference = importlib.util.module_from_spec(spec)
        sys.modules[name] = reference
        spec.loader.exec_module(reference)

    rng = np.random.default_rng(7381)
    n = 257
    means = rng.normal(size=(n, 3)).astype(np.float32)
    means[:, 2] = np.abs(means[:, 2]) + .4
    scales = rng.uniform(.05, .4, (n, 3)).astype(np.float32)
    rotations = rng.normal(size=(n, 4)).astype(np.float32)
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = [[.8, 0, -.6], [0, 1, 0], [.6, 0, .8]]
    view[3, :3] = [.1, -.2, 2]
    proj = np.eye(4, dtype=np.float32)
    proj[0, 0], proj[1, 1], proj[2, 3] = 1.5, 1.4, .5
    footprint = rng.uniform(1, 4, (n, 3)).astype(np.float32)
    footprint[:, 1] *= .1
    radii = np.where(np.arange(n) % 3 == 0, 0, 2).astype(np.int32)
    gradients = [rng.normal(0, .01, (n, width)).astype(np.float32)
                 for width in (2, 2, 1, 3, 3, 3)]
    gradients[2] = gradients[2].reshape(n)

    def array(value, dtype, ndim=1):
        result = ti.ndarray(dtype, value.shape[:ndim])
        result.from_numpy(value)
        return result

    m, s, q = array(means, ti.math.vec3), array(scales, ti.math.vec3), array(rotations, ti.math.vec4)
    c = ti.ndarray(geometry.vec6, n)
    geometry.covariance(s, q, 1.2, c)
    common = [m, c, array(view, ti.f32, 2), array(proj, ti.f32, 2), .9, .8, 128., 120.,
              array(radii, ti.i32), array(footprint, ti.math.vec3)]
    common += [array(value, dtype) for value, dtype in zip(
        gradients, (ti.math.vec2, ti.math.vec2, ti.f32, ti.math.vec3, ti.math.vec3, ti.math.vec3))]

    def outputs():
        return [array(np.full((n, width), 4321., np.float32), dtype)
                for width, dtype in ((3, ti.math.vec3), (3, ti.math.vec3),
                                     (3, ti.math.vec3), (4, ti.math.vec4))]

    # Each metadata flag, each public output, depth, and flow's accumulation
    # semantics have a dedicated case. Absent inputs are poisoned with NaNs.
    cases = [
        ((False, False, False), (True, True, True, True), False, False),
        ((True, True, True), (True, True, True, True), True, True),
        ((True, False, False), (False, True, True, False), False, False),
        ((False, True, False), (True, False, False, True), True, False),
        ((False, False, True), (False, True, False, True), False, True),
        ((False, False, False), (False, False, True, False), False, True),
        ((False, False, False), (True, False, False, True), False, False),
        ((True, True, True), (False, True, True, True), False, False),
        ((True, True, True), (False, True, False, False), True, True),
        ((False, False, False), (True, False, False, False), False, False),
    ]
    rows = []
    for metadata, writes, depth, flow in cases:
        proxy, position, scale, rotation = writes
        args = list(common)
        for enabled, slot, width in zip(metadata, (11, 14, 15), (2, 3, 3)):
            if not enabled:
                args[slot] = array(np.full((n, width), np.nan, np.float32),
                                   ti.math.vec2 if width == 2 else ti.math.vec3)
        if not depth:
            args[12] = array(np.full(n, np.nan, np.float32), ti.f32)
        expected, actual, separate = outputs(), outputs(), outputs()
        gcov = array(np.full((n, 6), 4321., np.float32), geometry.vec6)
        projection = reference.projection_adjoint(*metadata, proxy, position, scale or rotation, depth)
        projection(*args, int(flow), expected[0], expected[1], gcov)
        reference.covariance_adjoint(scale, rotation)(s, q, 1.2, gcov, expected[2], expected[3])
        separate_cov = array(np.full((n, 6), 4321., np.float32), geometry.vec6)
        geometry.projection_adjoint(*metadata, proxy, position, scale or rotation, depth)(
            *args, int(flow), separate[0], separate[1], separate_cov)
        geometry.covariance_adjoint(scale, rotation)(s, q, 1.2, separate_cov, separate[2], separate[3])
        geometry.fused_projection_adjoint(*metadata, *writes, depth)(
            *args, int(flow), s, q, 1.2, *actual)
        errors = []
        for enabled, got, ref, fallback in zip(writes, actual, expected, separate):
            a, b = got.to_numpy(), ref.to_numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all()
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=3e-5)
            np.testing.assert_allclose(fallback.to_numpy(), b, atol=2e-5, rtol=3e-5)
            if not enabled:
                np.testing.assert_array_equal(a, np.full_like(a, 4321.))
            errors.append(float(np.max(np.abs(a - b))))
        np.testing.assert_allclose(separate_cov.to_numpy(), gcov.to_numpy(), atol=2e-5, rtol=3e-5)
        if proxy:
            a = actual[0].to_numpy()
            np.testing.assert_array_equal(a[:, :2], gradients[0])
            np.testing.assert_array_equal(a[:, 2], 0)
        for enabled, output in zip(writes[1:], actual[1:]):
            if enabled:
                np.testing.assert_array_equal(output.to_numpy()[radii == 0], 0)
        rows.append(dict(metadata=metadata, writes=writes, depth=depth, flow=flow, max_abs=errors))
    print(json.dumps(dict(arch=arch, reference=str(reference_path), cases=rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    worker(args.arch, args.reference)
