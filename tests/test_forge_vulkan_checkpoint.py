"""Run Vulkan lifetime checks in a separate Forge runtime from the CUDA suite."""

import gc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
import weakref
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class VulkanCheckpointTests(unittest.TestCase):
    def test_autograd_lifetime(self):
        env = dict(os.environ, GSWARP_DSL="forge", GSWARP_FORGE_ARCH="vulkan",
                   GSWARP_FORGE_VULKAN_IO="resident", GSWARP_FORGE_RASTER="pixel")
        for provider in ("native", "device_native", "device_prefix"):
            with self.subTest(provider=provider):
                worker = subprocess.run([sys.executable, __file__, "--worker", provider], env=env,
                                        capture_output=True, text=True)
                if worker.returncode == 77:
                    self.skipTest("Forge Vulkan runtime unavailable")
                self.assertEqual(worker.returncode, 0, worker.stdout + worker.stderr)


def check_lifetime(provider):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import taichi_forge as ti
    from benchmarks import rasterizer_microbench as scene
    from gswarp.forge import tile_sort_workspace

    if not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    torch.set_num_threads(2)
    with patch.object(scene, "DEVICE", torch.device("cpu")):
        settings = scene._settings(31, 37)._replace(binning_sort_mode="warp_radix")
        inputs = [scene._make_inputs(n, 47) for n in (137, 83)]

    def forward(i):
        color, _, meta = scene.rasterize_gaussians(**inputs[i], raster_settings=settings)
        return color, color.square().mean() + meta.alpha.mean() + meta.depth.mean() * 0.01

    def gradients(i, loss, retain=False):
        params = [value for value in inputs[i].values() if value.requires_grad]
        return torch.autograd.grad(loss, params, retain_graph=retain)

    def check(i, result, retain=False):
        color, loss = result
        torch.testing.assert_close(color, expected[i][0], atol=0, rtol=0)
        for value, reference in zip(gradients(i, loss, retain), expected[i][1], strict=True):
            torch.testing.assert_close(value, reference, atol=2e-6, rtol=3e-5)

    expected = []
    with patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="device"):
        for i in range(2):
            color, loss = forward(i)
            expected.append((color.detach().clone(), gradients(i, loss)))

    # Torch versions without the necessary autograd queries use tensor checkpoints.
    from gswarp._internal.backends.forge.vulkan_buffers import VulkanRasterCheckpoint
    if VulkanRasterCheckpoint.for_device(torch.device("cpu")) is None:
        frame = forward(0)
        assert getattr(frame[0].grad_fn, "device_checkpoint", None) is None
        check(0, frame)
        return

    # Leave the reusable workspace and backpropagate through both frames in reverse.
    if provider == "device_prefix":
        check_device_count(forward)
        check_projection_observation(forward, gradients)
        model = inputs[0]
        covariance = torch.tensor([0.008, 0.001, 0.0, 0.006, 0.0, 0.008]).repeat(len(model["means3D"]), 1)
        with patch.dict(model, scales=torch.empty(0), rotations=torch.empty(0),
                        cov3Ds_precomp=covariance.requires_grad_()):
            with patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="device"):
                ref, ref_loss = forward(0)
                expected_grads = gradients(0, ref_loss)
            with tile_sort_workspace(4096, provider=provider):
                color, loss = forward(0)
            native = color.grad_fn.device_checkpoint.projection
            assert len(native.storage) == 1 and covariance.data_ptr() not in native.storage
            torch.testing.assert_close(color, ref, atol=0, rtol=0)
            for actual, expected_grad in zip(gradients(0, loss), expected_grads, strict=True):
                torch.testing.assert_close(actual, expected_grad, atol=2e-6, rtol=3e-5)
        with torch.no_grad():
            original_z = inputs[0]["means3D"][:, 2].clone()
            inputs[0]["means3D"][:, 2].fill_(-1)
        background = forward(0)
        with tile_sort_workspace(1, provider=provider):
            clipped = forward(0)
        torch.testing.assert_close(clipped[0], background[0], atol=0, rtol=0)
        for actual, ref in zip(gradients(0, clipped[1]), gradients(0, background[1]), strict=True):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        with torch.no_grad():
            inputs[0]["means3D"][:, 2].copy_(original_z)
    with tile_sort_workspace(4096, provider=provider):
        frames = [forward(i) for i in range(2)]
    refs = [weakref.ref(frame[0].grad_fn.device_checkpoint) for frame in frames]
    for ref in refs:
        assert len(ref().storage) == 2 and len(ref().parent.storage) == 2
        if provider in ("device_native", "device_prefix"):
            cov, depth = ref().projection_args
            assert set(ref().projection.storage) == {cov.data_ptr(), depth.data_ptr()}
    check(1, frames[1], retain=True)
    assert refs[1]() is not None
    check(1, frames[1])
    gc.collect()
    assert refs[1]() is None and refs[0]() is not None

    # Invalidate the old Program with a live graph and consume its host snapshot.
    ti.reset()
    assert not refs[0]().storage and not refs[0]().parent.storage
    check(0, frames[0])
    gc.collect()
    assert refs[0]() is None

    packed = []

    def pack(value):
        packed.append(value.shape)
        return value.detach().clone()

    with (tile_sort_workspace(4096, provider=provider),
          torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value)):
        hooked = forward(0)
    assert packed and getattr(hooked[0].grad_fn, "device_checkpoint", None) is None
    check(0, hooked)
    abandoned = forward(1)
    abandoned_ref = weakref.ref(abandoned[0].grad_fn.device_checkpoint)
    del abandoned
    gc.collect()
    assert abandoned_ref() is None
    with torch.no_grad():
        assert forward(0)[0].grad_fn is None


def check_device_count(forward):
    import torch
    from gswarp._internal.backends.forge import standard
    from gswarp._internal.backends.forge.vulkan_buffers import DeviceCountBins, DeviceOutputs
    from gswarp._internal.backends.select import clear_method_plan_cache
    from gswarp.forge import tile_sort_workspace

    build = standard._build_binning_state
    read = DeviceOutputs.readback
    captured = []

    def capture(p, h, w):
        bins = build(p, h, w)
        captured.append((p, bins))
        return bins

    with patch.object(standard, "_build_binning_state", capture):
        clear_method_plan_cache()
        reference, _ = forward(0)
        _, ordinary = captured.pop()
        count = ordinary.num_rendered
        assert count > 1
        for capacity in (count, count + 7, count - 1):
            observed = []

            def record(batch, tensors):
                bindings = batch.bindings()
                observed.append([t for t in tensors if t.data_ptr() in bindings])
                read(batch, tensors)

            with tile_sort_workspace(capacity, provider="device_prefix"), \
                    patch.object(DeviceOutputs, "readback", record), \
                    patch.object(standard, "_build_known_size_bins", wraps=standard._build_known_size_bins) as retry:
                color, _ = forward(0)
                proj, bins = captured.pop()
                assert isinstance(bins, DeviceCountBins)
                assert bins.num_rendered == count and retry.call_count == int(capacity < count)
                expected_ptrs = {t.data_ptr() for t in proj.buffers.public_outputs()}
                publish = next(batch for batch in observed if any(t is bins.total for t in batch))
                assert len(publish) == 8 and expected_ptrs <= {t.data_ptr() for t in publish}
                if capacity >= count:
                    assert sum(bool(batch) for batch in observed) == 1
                    assert len(proj.tile_checkpoint.storage) == 1  # Only the integer rectangle remains private.
                    assert len(proj.backward_checkpoint.storage) == 2
                torch.testing.assert_close(color, reference, atol=0, rtol=0)
                torch.testing.assert_close(bins.point_list, ordinary.point_list, atol=0, rtol=0)
                torch.testing.assert_close(bins.ranges, ordinary.ranges, atol=0, rtol=0)
                # After observation, mutations to both public inputs must drive the next sort.
                if capacity == count:
                    assert int(proj.counts.sum()) == count
                    proj.counts.zero_()
                    proj.rect.zero_()
                    with patch.object(standard, "get_active_binning_sort_mode", return_value="warp_radix"):
                        empty = build(proj, 31, 37)
                    assert empty.num_rendered == 0 and empty.point_list.numel() == 0
                    assert not torch.any(empty.ranges)
                    proj.counts[:2].fill_(2**30)
                    with patch.object(standard, "get_active_binning_sort_mode", return_value="warp_radix"):
                        oversized = build(proj, 31, 37)
                    with unittest.TestCase().assertRaises(OverflowError):
                        _ = oversized.num_rendered
    clear_method_plan_cache()


def check_projection_observation(forward, gradients):
    """A custom stage may inspect or mutate fields before their next consumer."""
    import torch
    from gswarp._internal.backends.forge import standard
    from gswarp._internal.backends.select import clear_method_plan_cache
    from gswarp.forge import tile_sort_workspace

    render = standard.render_stage
    captures = []

    def shift_projection(inputs, p, bins, features):
        # Move the sample centers after producing a consistent tile list.
        xy = p.proj_2d
        original = xy.clone()
        xy.numpy()[:, 0] += 1
        captures.append((p, original))
        return render(inputs, p, bins, features)

    with patch.object(standard, "render_stage", shift_projection):
        clear_method_plan_cache()
        with patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="device"):
            ref_color, ref_loss = forward(0)
            refs = gradients(0, ref_loss)
        with tile_sort_workspace(4096, provider="device_prefix"):
            color, loss = forward(0)
        old, new = captures
        torch.testing.assert_close(new[1], old[1], atol=0, rtol=0)
        for name in ("proj_2d", "conic_2d", "conic_2d_inv", "radii"):
            torch.testing.assert_close(getattr(new[0], name), getattr(old[0], name), atol=0, rtol=0)
        torch.testing.assert_close(color, ref_color, atol=0, rtol=0)
        # Replacing an unobserved private field must preserve the earlier graph.
        new[0].depth = torch.zeros_like(old[0].depth)
        torch.testing.assert_close(new[0].cov, old[0].cov, atol=0, rtol=0)
        for actual, expected in zip(gradients(0, loss), refs, strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
    clear_method_plan_cache()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        check_lifetime(sys.argv[-1])
    else:
        unittest.main()
