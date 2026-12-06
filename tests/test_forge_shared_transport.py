"""Check public Torch/Vulkan routing in an isolated Forge runtime."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class SharedTransportTests(unittest.TestCase):
    def test_standard_training_transport(self):
        env = dict(os.environ, GSWARP_DSL="forge", GSWARP_ARCH="vulkan")
        env.pop("GSWARP_FORGE_VULKAN_IO", None)
        worker = subprocess.run([sys.executable, __file__, "--worker"], env=env,
                                capture_output=True, text=True, timeout=180)
        if worker.returncode == 77:
            self.skipTest("No matching Torch CUDA/Vulkan external-memory device")
        self.assertEqual(worker.returncode, 0, worker.stdout + worker.stderr)


def check_transport():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from gswarp import fused_ssim
    from gswarp._internal.backends.forge import runtime
    from test_forge_cuda import parameters, render, scene, settings

    if not torch.cuda.is_available() or not runtime.ti.lang.misc.is_arch_supported(runtime.ti.vulkan):
        sys.exit(77)
    device = torch.device("cuda", torch.cuda.current_device())
    if runtime.resolve_target(device).device != device:
        # A qualified provider on this physical device must pass the actual open.
        program = runtime.ti.lang.impl.get_runtime().prog
        caps = runtime.ti.interop.capabilities()["providers"]["torch_vulkan"]
        if caps.get("candidate") and caps.get("grouped_access"):
            import json
            from uuid import UUID
            identity = json.loads(program._vulkan_runtime_diagnostics()["device_json"])["device_uuid"]
            if UUID(identity) == UUID(str(torch.cuda.get_device_properties(device).uuid)):
                raise AssertionError("Matching Vulkan and CUDA device fell back to host storage")
        sys.exit(77)
    assert runtime.last_transport() == "vulkan_shared"
    with patch("gswarp._internal.backends.forge.shared_storage.available_pool", return_value=None):
        assert runtime.resolve_target(device).device.type == "cpu"
        assert runtime.last_transport() == "vulkan_host"
    assert runtime.resolve_target(torch.device("cpu")).device.type == "cpu"
    from gswarp._internal.backends.forge.shared_storage import available_pool

    pool = available_pool(runtime.ti.lang.impl.runtime_generation(), device)
    pool.budget = 256 * 1024  # Exercise eviction even for tiny images and point counts.
    torch.manual_seed(318)
    cases = [scene(sh=True, cov=cov, count=n) for n, cov in ((43, False), (17, True))]
    reference = torch.rand((1, 3, 35, 49), device=device)
    config = settings()._replace(sh_degree=1)

    def forward(data):
        radii, outputs = render(data, config)
        image = outputs[0]
        loss = fused_ssim(image[None], reference) + image.square().mean()
        return radii, image, loss

    with patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="resident"):
        assert runtime.resolve_target(device).device.type == "cpu"
        expected = []
        for data in cases:
            radii, image, loss = forward(data)
            expected.append((radii, image.detach(), torch.autograd.grad(loss, parameters(data))))
    caller = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        live = [forward(data) for data in cases]
        for data, (radii, image, loss), (ref_radii, ref_image, ref_grads) in reversed(list(zip(cases, live, expected))):
            torch.testing.assert_close(radii, ref_radii, atol=0, rtol=0)
            torch.testing.assert_close(image, ref_image, atol=2e-6, rtol=3e-5)
            for retain in (True, False):
                gradients = torch.autograd.grad(loss, parameters(data), retain_graph=retain)
                for value, ref in zip(gradients, ref_grads):
                    torch.testing.assert_close(value, ref, atol=2e-6, rtol=5e-5)
                for param, grad in zip(parameters(data), gradients):
                    if param is data["sh"]:
                        assert torch.count_nonzero(grad[:, 4:]) == 0
    caller.wait_stream(stream)
    torch.cuda.synchronize()
    assert 0 < pool.bytes <= pool.budget
    runtime.ti.reset()
    assert pool.bytes == 0
    assert runtime.resolve_target(device).device == device
    torch.testing.assert_close(forward(cases[0])[1], expected[0][1], atol=2e-6, rtol=3e-5)


if __name__ == "__main__":
    check_transport()
