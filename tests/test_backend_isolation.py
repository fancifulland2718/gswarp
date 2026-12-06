"""Exercise public entry points with the other DSL unavailable in a fresh process."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch


def _check_isolation(dsl, arch):
    import importlib.abc
    from unittest.mock import patch

    providers = {
        "warp": ("warp", "gswarp._internal.backends.warp"),
        "forge": ("taichi_forge", "gswarp._internal.backends.forge"),
    }
    blocked = set(providers["warp"] + providers["forge"])

    class Guard(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if any(fullname == prefix or fullname.startswith(prefix + ".") for prefix in blocked):
                raise AssertionError(f"Unexpected backend import: {fullname}")

    sys.meta_path.insert(0, Guard())
    import gswarp
    from gswarp._internal.backends import dsl as routing
    from benchmarks.dsl_devices import operations

    assert all(name not in sys.modules for name in blocked)
    blocked.difference_update(providers[dsl])
    with patch.object(routing, "requested_arch", wraps=routing.requested_arch) as choose:
        points = torch.tensor([[0., 0., 2.]], device=arch)
        camera = torch.eye(4, device=arch)
        settings = gswarp.GaussianRasterizationSettings(
            16, 16, 1., 1., points[0], 1., camera, camera, 0, points[0], False,
        )
        assert gswarp.GaussianRasterizer(settings).markVisible(points).item()
        choose.assert_called_once_with(dsl)
        if "GSWARP_DSL" not in os.environ:
            from gswarp._internal.backends.select import resolve_backend
            assert resolve_backend("baseline_3dgs").backend.__name__.endswith(".warp.backend_3dgs")
        for name, run in operations(arch):
            choose.reset_mock()
            run()
            assert choose.call_count == 1, (name, choose.call_args_list)
            assert choose.call_args.args == (dsl,), (name, choose.call_args)
    assert providers[dsl][0] in sys.modules


class BackendIsolationTests(unittest.TestCase):
    def run_backend(self, dsl, arch="cpu", *, use_defaults=False):
        env = dict(os.environ, GSWARP_DSL=dsl, GSWARP_ARCH=arch, GSWARP_WARP_BACKEND="stable")
        if use_defaults:
            for key in ("GSWARP_DSL", "GSWARP_ARCH", "GSWARP_WARP_BACKEND"):
                env.pop(key, None)
        if dsl == "forge":
            # A Warp-only compiler option must have no effect on a Forge run.
            env["GSWARP_SSIM_REGISTER_CAP"] = "80"
        root = Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
        result = subprocess.run([sys.executable, "-B", __file__, dsl, arch], cwd=root, env=env,
                                capture_output=True, text=True, errors="replace", timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_warp_public_operators_on_cpu(self):
        self.run_backend("warp", use_defaults=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_cold_warp_cuda_submission(self):
        self.run_backend("warp", "cuda", use_defaults=True)

    @unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge is optional")
    def test_forge_public_operators(self):
        self.run_backend("forge")


if __name__ == "__main__":
    _check_isolation(*sys.argv[1:])
