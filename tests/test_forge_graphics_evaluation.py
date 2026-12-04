"""Hardware coverage, stable compositing and texture metric on the same CUDA/Vulkan GPU."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class GraphicsEvaluationTests(unittest.TestCase):
    def test_graphics_and_texture(self):
        env = dict(os.environ, GSWARP_DSL="forge", GSWARP_FORGE_ARCH="vulkan")
        proc = subprocess.run([sys.executable, __file__, "--worker"], env=env, capture_output=True, text=True)
        if proc.returncode == 77:
            self.skipTest("requires matched CUDA/Vulkan graphics and interop")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


def worker():
    import uuid
    import torch
    import taichi_forge as ti

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks.rasterizer_microbench import _settings
    from examples.fit_multiview import ssim
    from gswarp.forge import VulkanGraphicsRGB, VulkanRGBTraining, VulkanTextureSSIM
    from gswarp._internal.backends.forge.tiles import vulkan_raster_caps

    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    if (not ti.interop.capabilities()["providers"]["torch_vulkan"]["candidate"]
            or not ti.hardware.graphics.is_indirect_available()
            or vulkan_raster_caps()["uuid"] != uuid.UUID(str(torch.cuda.get_device_properties(0).uuid)).hex):
        sys.exit(77)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        h, w = 31, 47
        cam = _settings(h, w)._replace(binning_sort_mode="warp_radix")
        device = cam.bg.device
        xyz = torch.tensor([[0., 0., 1.]] * 2, device=device)
        rgb = torch.eye(3, device=device)[:2]
        alpha = torch.full((2, 1), 0.6, device=device)
        scale = torch.tensor([[0.2, 0.05, 0.1]] * 2, device=device)
        rot = torch.tensor([[1., 0., 0., 0.]] * 2, device=device)
        args = (xyz, rgb, alpha, scale, rot)
        with VulkanRGBTraining(32) as tiled:
            expected = tiled.render([cam], *args)[0]
            opaque = alpha.new_full(alpha.shape, 0.995)
            early = tiled.render([cam], xyz, rgb, opaque, scale, rot)[0]
        for sides in (4, 8):
            with VulkanGraphicsRGB(sides) as graphics:
                first = graphics.render([cam], *args)[0]
                reverse = graphics.render([cam], xyz, rgb.flip([0]), alpha, scale, rot)[0]
                for image, colors in ((first, rgb), (reverse, rgb.flip([0]))):
                    center = 0.6 * colors[0] + 0.24 * colors[1] + 0.16 * cam.bg
                    torch.testing.assert_close(image[:, h//2, w//2], center)
                torch.testing.assert_close(first, expected, rtol=1e-5, atol=2e-6)
                full = graphics.render([cam], xyz, rgb, opaque, scale, rot)[0]
                center = 0.99 * rgb[0] + 0.0099 * rgb[1] + 0.0001 * cam.bg
                torch.testing.assert_close(full[:, h//2, w//2], center)
                # This pair deliberately crosses the tiled 1e-4 stopping threshold.
                delta = (full - early).abs().max().item()
                assert 0.001 < delta <= 0.0101, delta
                for hidden in ((-xyz, *args[1:]), (xyz, rgb, alpha*0, scale, rot), tuple(p[:0] for p in args)):
                    blank = graphics.render([cam], *hidden)[0]
                    torch.testing.assert_close(blank, cam.bg[:, None, None].expand_as(blank))
                with unittest.TestCase().assertRaisesRegex(ValueError, "forward-only"):
                    graphics.render([cam], xyz.detach().requires_grad_(), *args[1:])
            torch.testing.assert_close(first, expected, rtol=1e-5, atol=2e-6)
            with unittest.TestCase().assertRaisesRegex(RuntimeError, "closed"):
                graphics.render([cam], *args)
        rng = torch.Generator(device=device).manual_seed(904)
        x = torch.rand((1, 3, w, h), generator=rng, device=device).transpose(-1, -2)
        with VulkanTextureSSIM(h, w, device) as metric:
            for a, b in ((x, x), (x, 0.4*x+0.3), (torch.ones_like(x), 0.9+0.001*x)):
                torch.testing.assert_close(metric(a, b), ssim(a, b), atol=5e-4, rtol=0)
            with unittest.TestCase().assertRaisesRegex(ValueError, "evaluation"):
                metric(x.requires_grad_(), x)
        stream.synchronize()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        unittest.main()
