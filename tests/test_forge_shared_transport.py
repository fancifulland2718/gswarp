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
    check_direct_sh()
    check_saved_sh(pool)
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

    device_pool = available_pool(runtime.ti.lang.impl.runtime_generation(), device)
    scan = check_shared_bins(device)
    with torch.no_grad():
        hidden = scene(sh=True, count=5)
        hidden["means3D"][:, 2] = -1
    _, _, loss = forward(hidden)
    for grad in torch.autograd.grad(loss, parameters(hidden)):
        assert torch.count_nonzero(grad) == 0
    runtime.ti.reset()
    assert device_pool.bytes == 0 and len(device_pool.views) == 0
    assert scan is None or (scan.ends is None and scan.records is None and scan.totals is None)


def check_direct_sh():
    from contextlib import ExitStack

    import torch
    from gswarp._internal.backends.forge import appearance, runtime

    ti = runtime.ti
    if not hasattr(ti.interop, "torch_vulkan_view"):
        return

    @ti.kernel
    def consume(values: ti.types.ndarray(ti.math.vec3, 1)):
        for i in values:
            values[i] += 1
    n = 37
    source = (torch.randn(n, 3, device="cuda"), torch.randn(3, device="cuda"),
              torch.randn(n, 16, 3, device="cuda"))
    expected = torch.empty_like(source[0])
    runtime.launch(appearance.evaluate, *source, 16, expected, outputs=("raw",))
    with ExitStack() as stack:
        specs = ((ti.math.vec3, (n,)), (ti.f32, (3,)), (ti.math.vec3, (n, 16)), (ti.math.vec3, (n,)))
        owners = [stack.enter_context(ti.interop.TorchVulkanBuffer(dtype, shape)) for dtype, shape in specs]
        session = stack.enter_context(ti.interop.torch_access_session(owners))
        for dst, src in zip(session.tensors, source):
            dst.copy_(src)
        prepared = session.prepare(*session.tensors)

        def no_copy(rows, *_):
            assert not rows, "Shared input/output unexpectedly entered the staging path"

        with patch("gswarp._internal.backends.forge.shared_storage._transfer", no_copy):
            args = (*session.tensors[:3], 16, session.tensors[3])
            runtime.launch_batch(((appearance.evaluate, args, ("raw",), ()),),
                                 consume=(("raw",), lambda arrays: consume(arrays[0])))
        torch.testing.assert_close(session.tensors[3], expected + 1, rtol=0, atol=0)
        assert all(ti.interop.torch_vulkan_view(t, element_shape=tuple(t.shape[len(v.shape):])) is v
                   for t, v in zip(session.tensors, prepared))


def check_saved_sh(pool):
    from contextlib import nullcontext

    import torch
    from gswarp._internal.backends.forge import shared_storage
    from test_forge_cuda import render, scene, settings

    data = scene(sh=True, count=73)
    source = data["sh"]
    transfer = shared_storage._transfer

    def run(*, evict=False, hooks=False):
        uploads = []

        def record(rows, stream, upload):
            if upload:
                uploads.extend(r.tensor.shape for r in rows if r.tensor.shape == source.shape)
            return transfer(rows, stream, upload)

        with patch.object(shared_storage, "_transfer", record):
            with torch.autograd.graph.save_on_cpu() if hooks else nullcontext():
                _, outputs = render(data, settings())
            if evict:
                pool.trim(0)
            grads = torch.autograd.grad(outputs[0].sum(), (data["means3D"], source))
        return grads, len(uploads)

    reference, copies = run(hooks=True)
    assert copies == 2
    for evict in (False, True):
        grads, copies = run(evict=evict)
        assert copies == 1 + int(evict)
        for got, want in zip(grads, reference):
            torch.testing.assert_close(got, want, atol=2e-6, rtol=5e-5)

    # Another live forward can use the same pool slot before the first backward.
    other = scene(sh=True, count=73)
    with torch.no_grad():
        other["sh"].add_(0.7)
    with torch.autograd.graph.save_on_cpu():
        _, other_ref = render(other, settings())
    expected = torch.autograd.grad(other_ref[0].sum(), (other["means3D"], other["sh"]))
    _, first = render(data, settings())
    _, second = render(other, settings())
    for inputs, outputs, ref in ((data, first, reference), (other, second, expected)):
        grads = torch.autograd.grad(outputs[0].sum(), (inputs["means3D"], inputs["sh"]))
        for got, want in zip(grads, ref):
            torch.testing.assert_close(got, want, atol=2e-6, rtol=5e-5)


def check_shared_bins(device):
    import torch
    from gswarp._internal.backends.forge import standard, tiles
    from gswarp._internal.backends.forge.tile_workspace import _shared_coverage_scan, shared_native_bins

    prog = tiles.ti.lang.impl.get_runtime().prog
    if not (prog.vulkan_scan_available() and prog.vulkan_radix_sort_available()):
        return
    check_projected_bins(device)
    # These point counts share one physical prefix bucket. The second view
    # must observe its own logical length, including its final Gaussian.
    for n, mode in [(65539, 1), (65563, 2), (65539, 0)]:
        ids = torch.arange(n, dtype=torch.int32, device=device)
        rect = torch.zeros((n, 4), dtype=torch.int32, device=device)
        rect[::3, 2:] = 1
        rect[::17, 2:] = 3
        rect[-1, 2:] = 2
        xy = torch.full((n, 2), 16., device=device)
        conic = torch.tensor([0.003, 0., 0.003], device=device).expand(n, 3).contiguous()
        depth = (ids % 7).float() + 1
        buffers = standard.ProjectionBuffers(None, ids, xy, conic, None, depth, rect, None)
        p = standard.Projected(buffers, torch.ones_like(depth), mode)
        actual = standard._build_binning_state(p, 48, 48)
        expected = standard._build_known_size_bins(p, 3, 3, "auto")
        torch.testing.assert_close(actual.ranges, expected.ranges, atol=0, rtol=0)
        torch.testing.assert_close(actual.point_list, expected.point_list, atol=0, rtol=0)
    # Genuine record overflow must retry before exporting a partial tile list.
    p.coverage_mode = 1
    rect[:, 2:] = 3
    assert shared_native_bins(p, 3, 3) is None
    actual = standard._build_binning_state(p, 48, 48)
    reference = standard._build_known_size_bins(p, 3, 3, "auto")
    torch.testing.assert_close(actual.point_list, reference.point_list, atol=0, rtol=0)
    torch.testing.assert_close(actual.ranges, reference.ranges, atol=0, rtol=0)
    scan = _shared_coverage_scan(tiles.ti.lang.impl.runtime_generation(), 2 * n)
    host_totals = scan.host_totals
    rect.zero_()
    empty = standard._build_binning_state(p, 48, 48)
    assert empty.point_list.numel() == 0
    assert torch.count_nonzero(empty.ranges) == 0
    assert scan.host_totals is host_totals and int(host_totals[1]) == 0
    return scan


def check_projected_bins(device):
    import torch
    from gswarp._internal.methods.contracts import RasterPipelineInputs
    from gswarp._internal.backends.forge import standard
    from test_forge_cuda import scene, settings

    n = 65536
    data = scene(count=n)
    config = settings()
    # Force a packed copy at the Torch boundary and ensure the scan reads that binding.
    opacity = data["opacities"].detach().repeat(1, 2)[:, :1]
    assert not opacity.is_contiguous()
    inputs = RasterPipelineInputs(
        config.bg, data["means3D"], data["colors_precomp"], opacity, data["scales"], data["rotations"],
        config.scale_modifier, data["cov3Ds_precomp"], config.viewmatrix, config.projmatrix,
        config.tanfovx, config.tanfovy, config.image_height, config.image_width,
        data["sh"], config.sh_degree, config.campos, False,
    )
    assert inputs.means3d.device == device
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        projected = standard.preprocess_stage(inputs)
        expected = standard._build_binning_state(projected, inputs.image_height, inputs.image_width)
        for overflow in (False, True):
            options = {"return_value": None} if overflow else {"wraps": standard.bin_native_arrays}
            with patch.object(standard, "bin_native_arrays", **options) as scan:
                actual, bins = standard._project_and_bin(inputs)
                scan.assert_called_once()
            torch.testing.assert_close(bins.ranges, expected.ranges, rtol=0, atol=0)
            torch.testing.assert_close(bins.point_list, expected.point_list, rtol=0, atol=0)
            for name in ("rect", "depth", "proj_2d", "conic_2d", "radii"):
                torch.testing.assert_close(getattr(actual, name), getattr(projected, name), rtol=0, atol=0)


if __name__ == "__main__":
    check_transport()
