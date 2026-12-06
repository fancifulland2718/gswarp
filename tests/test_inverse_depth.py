"""Check compositing order and its adjoint with overlapping and culled Gaussians."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


class InverseDepthTests(unittest.TestCase):
    def check_backend(self, dsl, arch):
        if dsl == "forge" and not importlib.util.find_spec("taichi_forge"):
            self.skipTest("requires Forge")
        run = subprocess.run([sys.executable, __file__, dsl, arch], capture_output=True, text=True)
        if run.returncode == 77:
            self.skipTest(f"{arch} unavailable")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_warp_cpu(self):
        self.check_backend("warp", "cpu")

    def test_warp_cuda(self):
        self.check_backend("warp", "cuda")

    def test_forge_cpu(self):
        self.check_backend("forge", "cpu")

    def test_forge_cuda(self):
        self.check_backend("forge", "cuda")

    def test_forge_vulkan(self):
        self.check_backend("forge", "vulkan")


def check(dsl, arch):
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.update(GSWARP_DSL=dsl, GSWARP_FORGE_ARCH=arch, GSWARP_WARP_BACKEND="stable")
    if arch == "cuda" and not torch.cuda.is_available():
        sys.exit(77)
    if dsl == "forge":
        import taichi_forge as ti

        backend = getattr(ti, arch)
        if not ti.lang.misc.is_arch_supported(backend):
            sys.exit(77)
        ti.init(arch=backend, enable_fallback=False)
    from gswarp import GaussianRasterizationSettings, GaussianRasterizer, set_compute_depth

    device = "cuda" if arch == "cuda" else "cpu"

    def tensor(data, *, grad=False):
        return torch.tensor(data, dtype=torch.float32, device=device, requires_grad=grad)

    camera = GaussianRasterizationSettings(
        33, 33, 1., 1., tensor([.1, .2, .3]), 1., torch.eye(4, device=device),
        tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, -.01, 0]]), 0, tensor([0, 0, 0]), False,
        auto_tune=False, binning_sort_mode="warp_radix",
    )
    xyz = tensor([[0, 0, 4], [0, 0, 2], [0, 0, 0]], grad=True)
    opacity = tensor([[.5], [.4], [.9]], grad=True)

    def render(mode, positions=xyz, raster=None):
        count = len(positions)
        if raster is None:
            raster = GaussianRasterizer(camera._replace(depth_mode=mode))
        return raster(positions, torch.zeros_like(positions), opacity[:count],
                      colors_precomp=tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])[:count],
                      scales=tensor([[.22, .15, .16]]).expand(count, -1).contiguous(),
                      rotations=tensor([[1, 0, 0, 0]]).expand(count, -1).contiguous())

    # Back before front in the input. The sorted weights at the center are .3 and .4.
    set_compute_depth(False)
    image, _, inverse = render("inverse")
    _, _, disabled = render(None)
    assert disabled.depth.count_nonzero() == 0
    set_compute_depth(True)
    image_z, _, linear = render(None)
    torch.testing.assert_close(image, image_z)
    torch.testing.assert_close(inverse.alpha, linear.alpha)
    at = (0, 16, 16)
    torch.testing.assert_close(inverse.inverse_depth[at], tensor(.275))
    torch.testing.assert_close(linear.depth[at], tensor(2.))
    torch.testing.assert_close(inverse.inverse_depth[0, 0, 0], tensor(0.))
    for output, dz, dop in ((linear.depth, [.3, .4, 0], [2.4, 0, 0]),
                            (inverse.inverse_depth, [-.01875, -.1, 0], [.15, .375, 0])):
        grad_xyz, grad_op = torch.autograd.grad(output[at], (xyz, opacity), retain_graph=True)
        torch.testing.assert_close(grad_xyz[:, 2], tensor(dz), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(grad_op[:, 0], tensor(dop), atol=2e-6, rtol=1e-5)

    # Away from the center the projected footprint also contributes to dL/dz.
    offset = (0, 16, 18)
    grad = torch.autograd.grad(inverse.inverse_depth[offset], xyz)[0][1, 2]
    with torch.no_grad():
        step = torch.zeros_like(xyz)
        step[1, 2] = .001
        plus = render("inverse", xyz + step)[2].inverse_depth[offset]
        minus = render("inverse", xyz - step)[2].inverse_depth[offset]
        torch.testing.assert_close(grad, (plus - minus) / .002, atol=3e-5, rtol=.001)
        assert render("inverse", xyz[:0])[2].inverse_depth.count_nonzero() == 0

    if dsl == "warp" and arch == "cpu":
        colors = torch.eye(3, requires_grad=True)
        rgb = GaussianRasterizer(camera)(
            xyz.detach(), torch.zeros_like(xyz), opacity.detach(), colors_precomp=colors,
            scales=tensor([[.22, .15, .16]]).expand(3, -1).contiguous(),
            rotations=tensor([[1, 0, 0, 0]]).expand(3, -1).contiguous(),
        )[0]
        dc, = torch.autograd.grad(rgb[:, 16, 16].sum(), colors)
        torch.testing.assert_close(dc, tensor([[.3] * 3, [.4] * 3, [0.] * 3]))

    if dsl == "warp":
        from unittest.mock import patch
        from gswarp._internal.backends.warp.capabilities import detect_warp_features

        if "bounded_radix" in detect_warp_features().capabilities:
            with patch.dict(os.environ, GSWARP_WARP_BACKEND="advanced"):
                settings = camera._replace(depth_mode="inverse", backward_mode="deterministic")
                raster = GaussianRasterizer(settings)
                if arch == "cuda":
                    fixed = render("inverse", raster=raster)[2].inverse_depth
                    first = torch.autograd.grad(fixed[at], (xyz, opacity), retain_graph=True)
                    second = torch.autograd.grad(fixed[at], (xyz, opacity))
                    torch.testing.assert_close(first[0][:, 2], tensor([-.01875, -.1, 0]), atol=2e-6, rtol=1e-5)
                    torch.testing.assert_close(first[1][:, 0], tensor([.15, .375, 0]), atol=2e-6, rtol=1e-5)
                    for a, b in zip(first, second):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                else:
                    with unittest.TestCase().assertRaisesRegex(ValueError, "Warp CUDA"):
                        render("inverse", raster=raster)

    from gswarp import rasterizer_flow as flow
    from gswarp.methods.generated_3dgs import GeneratedGaussianRasterizer
    from gswarp.methods.mip_3dgs import MipGaussianRasterizationSettings, MipGaussianRasterizer

    inverse_camera = camera._replace(depth_mode="inverse")
    mip = MipGaussianRasterizationSettings(**inverse_camera._asdict(), filter_variance=0)
    flow_camera = flow.GaussianRasterizationSettings(**inverse_camera._asdict(), enable_flow_grad=False)
    variants = [GeneratedGaussianRasterizer(inverse_camera), MipGaussianRasterizer(mip),
                flow.GaussianRasterizer(flow_camera)]
    if dsl == "forge":
        variants.append(GaussianRasterizer(inverse_camera._replace(binning_sort_mode="global_depth", backward_mode="auto")))
    for raster in variants:
        output = render("inverse", raster=raster)[2]
        depth = output if isinstance(output, torch.Tensor) else output.inverse_depth
        torch.testing.assert_close(depth[at], tensor(.275))
        dz = torch.autograd.grad(depth[at], xyz)[0][:, 2]
        torch.testing.assert_close(dz, tensor([-.01875, -.1, 0]), atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    check(*sys.argv[1:])
