"""Public ray KNN behaviour on a matching Torch CUDA and Forge Vulkan device."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class RayKnnTests(unittest.TestCase):
    def test_public_ray_workspace(self):
        env = dict(os.environ, GSWARP_DSL="forge", GSWARP_FORGE_ARCH="vulkan", GSWARP_FORGE_KNN="ray")
        proc = subprocess.run([sys.executable, __file__, "--worker"], env=env, capture_output=True, text=True)
        if proc.returncode == 77:
            self.skipTest("requires procedural Vulkan RT with matched CUDA storage")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


def worker():
    import json
    import uuid
    import torch
    import taichi_forge as ti
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gswarp import distCUDA2
    from gswarp.forge import ray_knn_workspace

    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    diag = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
    ray = ti.hardware.ray
    if (not hasattr(ray, "AabbBLAS") or not ray.is_program_available() or
            diag["device_uuid"] != uuid.UUID(str(torch.cuda.get_device_properties(0).uuid)).hex):
        sys.exit(77)
    rng = torch.Generator().manual_seed(538)
    host = torch.rand((3, 197), generator=rng).T
    with ray_knn_workspace(), torch.cuda.stream(torch.cuda.Stream()):
        for p in (host.cuda(), host.cuda() * 0.125, host[:27], host[:57].round(), host[:9] * 1e-22,
                  torch.ones((7, 3), device="cuda"), host.cuda()):
            expected = (p.cpu().double()[:, None] - p.cpu().double()[None]).square().sum(-1)
            expected.fill_diagonal_(torch.inf)
            expected = expected.topk(3, largest=False).values.mean(1).float()
            actual = distCUDA2(p)
            assert actual.device == p.device
            torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=3e-6)


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else unittest.main()
