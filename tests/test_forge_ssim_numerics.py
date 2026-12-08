"""SSIM accuracy on identical and nearly identical images, against float64 moments."""
import importlib.util
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as functional


def reference_ssim(x, y, padding):
    # Independent conventional five-moment formula in double precision.
    offsets = torch.arange(-5, 6, dtype=torch.float64, device=x.device)
    weights = torch.exp(-offsets.square() / (2 * 1.5**2))
    weights /= weights.sum()
    window = (weights[:, None] * weights[None, :]).expand(x.shape[1], 1, 11, 11)
    def blur(value):
        return functional.conv2d(value, window, padding=5 if padding == "same" else 0,
                                 groups=x.shape[1])
    mx, my = blur(x), blur(y)
    vx, vy, covariance = blur(x*x)-mx*mx, blur(y*y)-my*my, blur(x*y)-mx*my
    return (((2*mx*my + .0001) * (2*covariance + .0009)) /
            ((mx*mx + my*my + .0001) * (vx+vy + .0009))).mean()


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class ForgeSSIMNumerics(unittest.TestCase):
    def setUp(self):
        self.arch = os.environ.get("GSWARP_ARCH", "cpu")
        if self.arch != "cpu" and not torch.cuda.is_available():
            self.skipTest("requires CUDA tensors")
        self.device = "cpu" if self.arch == "cpu" else "cuda"
        self.context = patch.dict(os.environ, GSWARP_DSL="forge", GSWARP_ARCH=self.arch)
        self.context.start()
        self.addCleanup(self.context.stop)
        torch.manual_seed(77)

    def test_identical_images_are_one_with_zero_gradient(self):
        from gswarp import fused_ssim
        for value in (0., .1, .5, 1.):
            for padding in ("same", "valid"):
                with self.subTest(value=value, padding=padding):
                    x = torch.full((1, 3, 23, 29), value, device=self.device, requires_grad=True)
                    score = fused_ssim(x, x.detach().clone(), padding)
                    gradient, = torch.autograd.grad(score, x)
                    torch.testing.assert_close(score, torch.ones_like(score), atol=1e-6, rtol=0)
                    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-9, rtol=0)

    def test_moments_and_adjoint_match_double_precision(self):
        from gswarp import fused_ssim
        for close in (False, True):
            for padding in ("same", "valid"):
                with self.subTest(close=close, padding=padding):
                    # Deliberately exercise non-contiguous inputs and image overhangs.
                    x = torch.rand(2, 2, 23, 17, device=self.device).transpose(2, 3)
                    y = ((x + .001*torch.randn_like(x)).clamp(0,1)
                         if close else torch.rand_like(x))
                    x.requires_grad_()
                    score = fused_ssim(x, y, padding)
                    actual, = torch.autograd.grad(score, x)
                    xd = x.detach().cpu().double().requires_grad_()
                    expected_score = reference_ssim(xd, y.detach().cpu().double(), padding)
                    expected, = torch.autograd.grad(expected_score, xd)
                    torch.testing.assert_close(score.detach().cpu().double(), expected_score,
                                               atol=2e-6, rtol=2e-5)
                    torch.testing.assert_close(actual.cpu().double(), expected,
                                               atol=3e-7, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()

