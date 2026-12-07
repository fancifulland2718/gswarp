"""Exercise cached Torch bindings across tensor and Forge program lifetimes."""

import importlib.util
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "Forge CPU")
class ForgeCompileStorageTests(unittest.TestCase):
    def test_first_specialization_releases_borrowed_tensor_storage(self):
        from torch.multiprocessing.reductions import StorageWeakRef

        from gswarp._internal.backends.forge import runtime
        from gswarp._internal.backends.forge.geometry import points
        ti = runtime.ti
        prog = ti.lang.impl.get_runtime().prog
        if prog is not None and runtime.active_arch() != ti.cpu:
            self.skipTest("Requires a CPU Forge process")
        if prog is None:
            self.addCleanup(ti.reset)

        @ti.kernel
        def scale_points(src: points, dst: points, factor: ti.i32, negate: ti.template()):
            for i in range(src.shape[0]):
                if ti.static(negate):
                    dst[i] = -factor * src[i]
                else:
                    dst[i] = factor * src[i]

        primal = scale_points._primal
        with patch.object(primal, "ensure_compiled", wraps=primal.ensure_compiled) as prepare:
            for n, factor, negate, specializations in ((7, 1, False, 1), (11, 3, False, 1),
                                                       (11, 2, True, 2), (5, 7, True, 2)):
                src = torch.randn(n, 3, requires_grad=True)
                dst = torch.empty_like(src)
                refs = [StorageWeakRef(t.untyped_storage()) for t in (src, dst)]
                with runtime.execution_context(src.device, execution_arch="cpu"):
                    runtime.launch(scale_points, src, dst, factor, negate)
                torch.testing.assert_close(dst, src * (-factor if negate else factor))
                self.assertEqual(prepare.call_count, specializations)
                del src, dst
                self.assertTrue(all(storage.expired() for storage in refs))


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class ForgeBindingTests(unittest.TestCase):
    def test_host_input_with_fixed_cuda_backend(self):
        from gswarp import fused_ssim
        from gswarp._internal.backends.forge.runtime import active_arch, ti

        host = torch.rand(1, 2, 17, 19, requires_grad=True)
        reference = torch.rand_like(host)
        with patch.dict("os.environ", GSWARP_DSL="forge", GSWARP_ARCH="cuda"):
            actual = fused_ssim(host, reference)
            gpu = host.detach().cuda().requires_grad_()
            expected = fused_ssim(gpu, reference.cuda())
            self.assertEqual(active_arch(), ti.cuda)
        with patch.dict("os.environ", GSWARP_DSL="warp", GSWARP_ARCH="cpu"):
            host_grad, gpu_grad = torch.autograd.grad((actual, expected), (host, gpu))
        self.assertEqual(actual.device, host.device)
        torch.testing.assert_close(actual, expected.cpu())
        torch.testing.assert_close(host_grad, gpu_grad.cpu())

    def test_cuda_binding_matches_the_active_gpu(self):
        from uuid import UUID
        from gswarp._internal.backends.forge import runtime

        with patch.dict("os.environ", GSWARP_ARCH="cuda"):
            target = runtime.resolve_target(torch.device("cpu"))
        self.assertEqual(target.arch, "cuda")
        torch_uuid = getattr(torch.cuda.get_device_properties(target.device), "uuid", None)
        forge_uuid = getattr(getattr(runtime.ti, "interop", None), "current_cuda_device_uuid", None)
        if torch_uuid is None or forge_uuid is None:
            self.skipTest("Both runtimes must expose a UUID to compare physical devices")
        self.assertEqual(UUID(str(torch_uuid)), UUID(bytes=forge_uuid()))

    def test_mark_visible_with_host_camera_and_cuda_execution(self):
        from test_classic_variant_methods_cuda import _settings
        from gswarp import GaussianRasterizer

        camera = _settings()
        host_camera = camera._replace(**{k: v.cpu() for k, v in camera._asdict().items() if torch.is_tensor(v)})
        points = torch.tensor([[0., 0., 2.], [0., 0., -1.]])
        with patch.dict("os.environ", GSWARP_DSL="forge", GSWARP_ARCH="cuda"):
            visible = GaussianRasterizer(host_camera).markVisible(points)
            expected = GaussianRasterizer(camera).markVisible(points.cuda())
        torch.testing.assert_close(visible, expected.cpu())

    def test_backward_uses_forward_architecture(self):
        from test_forge_cuda import dsl, parameters, render, scene, settings

        from gswarp import fused_ssim

        data = scene(count=11)
        x = torch.rand(1, 3, 17, 19, device="cuda", requires_grad=True)
        with dsl("forge"), patch.dict("os.environ", GSWARP_ARCH="cuda"):
            image = render(data, settings())[1][0]
            loss = fused_ssim(x, torch.rand_like(x))
        with patch.dict("os.environ", GSWARP_DSL="warp", GSWARP_ARCH="cpu"):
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
