"""Exercise split SH at the public module boundary on Warp and Forge targets."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


class SplitSHTests(unittest.TestCase):
    def check_arch(self, arch, dsl="forge"):
        if not importlib.util.find_spec("taichi_forge" if dsl == "forge" else "warp"):
            self.skipTest(f"requires {dsl}")
        env = dict(os.environ, GSWARP_DSL=dsl, GSWARP_ARCH=arch)
        result = subprocess.run([sys.executable, __file__, arch], capture_output=True, text=True,
                                env=env, timeout=180)
        if result.returncode == 77:
            self.skipTest(f"{arch} unavailable")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cpu(self):
        self.check_arch("cpu")

    def test_cuda(self):
        self.check_arch("cuda")

    def test_vulkan(self):
        self.check_arch("vulkan")

    def test_warp_cpu(self):
        self.check_arch("cpu", "warp")

    def test_warp_cuda(self):
        self.check_arch("cuda", "warp")


def run(arch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from contextlib import nullcontext
    import torch
    from gswarp import GaussianRasterizer, GaussianRasterizationSettings

    device = torch.device("cpu" if arch == "cpu" else "cuda:0")
    forge = os.environ["GSWARP_DSL"] == "forge"
    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit(77)
    if forge:
        from gswarp._internal.backends.forge import runtime, shared_storage, tiles
        if not runtime.ti.lang.misc.is_arch_supported(getattr(runtime.ti, arch)):
            sys.exit(77)
        target = runtime.resolve_target(device)
    torch.manual_seed(281)
    n = 37
    means = torch.rand(n, 3, device=device)
    means[:, :2] -= 0.5
    means[:, 2] += 2
    means.requires_grad_()
    dc = torch.randn(n, 1, 3, device=device).requires_grad_()
    rest = torch.randn(n, 3, 15, device=device).transpose(1, 2).requires_grad_()
    xy = torch.zeros_like(means, requires_grad=True)
    kw = dict(means3D=means, means2D=xy, opacities=means.new_full((n, 1), 0.6),
              scales=means.new_full((n, 3), 0.08), rotations=means.new_tensor([1, 0, 0, 0]).repeat(n, 1))
    setting = GaussianRasterizationSettings(28, 33, 1., 1., means.new_zeros(3), 1.,
                                            torch.eye(4, device=device), torch.eye(4, device=device),
                                            3, means.new_zeros(3), False, depth_mode="none")
    def forward(a, b, degree=3, split=True):
        render = GaussianRasterizer(setting._replace(sh_degree=degree))
        options = dict(dc=a, shs=b) if split else dict(shs=torch.cat((a, b), dim=1))
        return render(**kw, **options)

    def compare(a, b, degree, *, hooks=False):
        leaves = tuple(t for t in (means, xy, a, b) if t.requires_grad)
        def evaluate(split):
            ctx = torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t) if hooks else nullcontext()
            with ctx:
                image, radii, _ = forward(a, b, degree, split)
            return (image.detach(), radii, *torch.autograd.grad(image.sum(), leaves))
        for got, expected in zip(evaluate(True), evaluate(False)):
            torch.testing.assert_close(got, expected, rtol=2e-4, atol=1e-5)

    for degree in range(4):
        with patch.object(tiles, "prefer_sparse_sh", return_value=True) if forge else nullcontext():
            compare(dc, rest, degree)
    saved_shapes = []
    def snapshot(tensor):
        saved_shapes.append(tensor.shape)
        return tensor.detach().clone()
    with torch.autograd.graph.saved_tensors_hooks(snapshot, lambda t: t):
        image, _, _ = forward(dc, rest, degree=0)
    dc_grad, rest_grad = torch.autograd.grad(image.sum(), (dc, rest))
    assert dc_grad.abs().sum() > 0 and not torch.count_nonzero(rest_grad)
    assert rest.shape not in saved_shapes
    compare(dc.detach(), rest.detach(), 3)
    compare(dc.detach(), rest, 3)
    means.requires_grad_(False)
    compare(dc, rest, 2)
    means.requires_grad_()
    compare(dc, rest, 3, hooks=True)
    if not forge or arch != "vulkan" or device != target.device or not hasattr(runtime.ti.interop, "torch_access_session"):
        return

    with patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="resident"):
        compare(dc, rest, 1)

    from gswarp.forge import vulkan_sh_parameters
    transfer = shared_storage._transfer
    with torch.cuda.stream(torch.cuda.Stream()), vulkan_sh_parameters(dc, rest) as (a, b):
        counts = []
        def record(rows, stream, upload):
            if upload:
                counts.extend(r for r in rows if r.tensor.data_ptr() in (a.data_ptr(), b.data_ptr()))
            return transfer(rows, stream, upload)
        optimizer = torch.optim.SGD([a, b], lr=0.1)
        for degree in (0, 1, 2, 3):
            optimizer.zero_grad(set_to_none=True)
            with patch.object(shared_storage, "_transfer", record):
                image, _, _ = forward(a, b, degree=degree)
                image.sum().backward()
            assert not counts
            ref, _, _ = forward(a, b, degree=degree, split=False)
            expected = torch.autograd.grad(ref.sum(), (a, b))
            torch.testing.assert_close(image, ref, atol=1e-6, rtol=2e-5)
            for t, g in zip((a, b), expected):
                torch.testing.assert_close(t.grad, g, atol=1e-5, rtol=2e-4)
            optimizer.step()
        compare(a, b, 3, hooks=True)
        image, _, _ = forward(a, b)
    # A live graph can outlast registration. Its CUDA tensors still own the mappings.
    ga, gb = torch.autograd.grad(image.sum(), (a, b))
    assert torch.isfinite(ga).all() and torch.isfinite(gb).all()
    assert not shared_storage._sh_parameters

    with torch.cuda.stream(torch.cuda.Stream()), vulkan_sh_parameters(dc, rest, share_rest_gradient=True) as (a, b):
        ptr, = shared_storage._sh_outputs
        image, _, _ = forward(a, b)
        loss = image.sum()
        (first,) = torch.autograd.grad(loss, b, retain_graph=True)
        assert first.data_ptr() == ptr
        snapshot = first.clone()
        # A downstream consumer can own a different StorageImpl and a detached
        # slice after the original Torch gradient is gone.
        exported = torch.from_dlpack(first.detach().flatten()[1:])
        del first
        (second,) = torch.autograd.grad(2 * loss, b)
        assert second.data_ptr() != ptr
        torch.testing.assert_close(exported, snapshot.flatten()[1:], rtol=0, atol=0)
        torch.testing.assert_close(second, 2 * snapshot, atol=1e-5, rtol=2e-4)
        del exported

        with patch.object(tiles, "prefer_sparse_sh", return_value=True):
            image, _, _ = forward(a, b, degree=1)
            image.sum().backward()
        assert b.grad.data_ptr() == ptr
        assert not torch.count_nonzero(b.grad[:, 3:])
        low = b.grad.clone()
        # Existing .grad must accumulate with the next independent backward.
        forward(a, b)[0].sum().backward()
        torch.testing.assert_close(b.grad, low + snapshot, atol=1e-5, rtol=2e-4)
        b.grad = None

        # A failing consumer must release Vulkan ownership before the next step.
        interrupted = forward(a, b)[0]
        submit = runtime._submit_borrowed
        def fail_sh(kernel, args, device, bindings):
            if getattr(kernel, "_split_sh_inputs", False):
                raise RuntimeError("injected SH submission failure")
            return submit(kernel, args, device, bindings)
        with patch.object(runtime, "_submit_borrowed", fail_sh):
            try:
                torch.autograd.grad(interrupted.sum(), b)
            except RuntimeError as exc:
                assert "injected SH submission failure" in str(exc), exc
            else:
                raise AssertionError("SH submission unexpectedly succeeded")
        del interrupted
        surviving, = torch.autograd.grad(forward(a, b)[0].sum(), b)
        assert surviving.data_ptr() == ptr
    torch.testing.assert_close(surviving, snapshot, atol=1e-5, rtol=2e-4)
    assert not shared_storage._sh_parameters and not shared_storage._sh_outputs


if __name__ == "__main__":
    run(sys.argv[1])
