"""Exercise cached Torch bindings across tensor and Forge program lifetimes."""

import importlib.util
import unittest

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class ForgeBindingTests(unittest.TestCase):
    def test_rebind_after_shape_change_and_runtime_reset(self):
        from gswarp._internal.backends.forge import morton
        from gswarp._internal.backends.forge.runtime import execution_context, launch, ti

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
