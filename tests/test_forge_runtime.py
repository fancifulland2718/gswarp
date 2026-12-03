"""Exercise cached Torch bindings across tensor and Forge program lifetimes."""

import importlib.util
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class ForgeBindingTests(unittest.TestCase):
    def test_backward_uses_forward_architecture(self):
        from test_forge_cuda import dsl, parameters, render, scene, settings

        from gswarp import fused_ssim

        data = scene(count=11)
        x = torch.rand(1, 3, 17, 19, device="cuda", requires_grad=True)
        with dsl("forge"), patch.dict("os.environ", GSWARP_FORGE_ARCH="cuda"):
            image = render(data, settings())[1][0]
            loss = fused_ssim(x, torch.rand_like(x))
        with patch.dict("os.environ", GSWARP_DSL="warp", GSWARP_FORGE_ARCH="cpu"):
            grads = torch.autograd.grad(image.mean() + loss, [*parameters(data), x])
        self.assertTrue(all(g.isfinite().all() for g in grads))

    def test_rebind_after_shape_change_and_runtime_reset(self):
        from gswarp._internal.backends.forge import morton
        from gswarp._internal.backends.forge.runtime import (
            execution_context,
            launch,
            ti,
        )

        device = torch.device("cuda:0")
        for restart in (False, True):
            if restart:
                torch.cuda.synchronize()
                ti.reset()
            for count in (3, 11):
                points = torch.arange(6 * count, dtype=torch.float32, device=device)
                points = points.view(count, 6)[:, ::2].requires_grad_()
                order = torch.arange(count - 1, -1, -1, device=device)
                output = torch.empty((count, 3), dtype=torch.float32, device=device)
                with execution_context(device):
                    launch(morton.gather, points, order, output)
                torch.testing.assert_close(output, points.flip(0))
