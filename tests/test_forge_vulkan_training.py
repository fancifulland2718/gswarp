"""Cross-API RGB autograd and ownership on a matched Vulkan/CUDA device."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class VulkanTrainingTests(unittest.TestCase):
    def test_rgb_training(self):
        env = dict(os.environ, GSWARP_DSL="forge", GSWARP_FORGE_ARCH="vulkan")
        result = subprocess.run([sys.executable, __file__, "--worker"], env=env, capture_output=True, text=True)
        if result.returncode == 77:
            self.skipTest("requires matched Vulkan/CUDA external-memory support")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def worker():
    import torch
    import taichi_forge as ti
    import uuid

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks import rasterizer_microbench as scene
    from gswarp import rasterize_gaussians
    from gswarp.forge import VulkanRGBTraining
    from gswarp._internal.backends.forge import tiles

    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    if not ti.interop.capabilities()["providers"]["torch_vulkan"]["candidate"]:
        sys.exit(77)
    if tiles.vulkan_raster_caps()["uuid"] != uuid.UUID(str(torch.cuda.get_device_properties(0).uuid)).hex:
        sys.exit(77)
    with patch.object(scene, "DEVICE", torch.device("cpu")):
        host = scene._make_inputs(97, 374)
        cams = [scene._settings(h, w)._replace(scale_modifier=s, binning_sort_mode="warp_radix")
                for h, w, s in ((33, 43, 1.25), (27, 31, 1.75))]
    names = ("means3D", "colors_precomp", "opacities", "scales", "rotations")
    images = [rasterize_gaussians(**host, raster_settings=c)[0] for c in cams]
    targets = [torch.linspace(0.03, 0.95, img.numel()).reshape_as(img) for img in images]
    loss = torch.stack([(x-y).abs().mean() for x, y in zip(images, targets, strict=True)]).mean()
    leaves = [host[k] for k in names]
    ref_l1 = torch.autograd.grad(loss, leaves, retain_graph=True)
    ref_rgb = torch.autograd.grad(images[0].square().mean(), leaves)
    stream = torch.cuda.Stream()
    other = torch.cuda.Stream()

    def compare(actual, expected):
        for got, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(got.cpu(), ref, atol=2e-6, rtol=5e-5)

    with torch.cuda.stream(stream):
        cams = [c._replace(bg=c.bg.cuda(), viewmatrix=c.viewmatrix.cuda(), projmatrix=c.projmatrix.cuda())
                for c in cams]
        params = [host[k].detach().cuda().requires_grad_() for k in names]
        gpu_targets = [t.cuda() for t in targets]
        with VulkanRGBTraining(1) as renderer:
            scalar = renderer.l1_loss(cams, gpu_targets, *params)
            assert renderer.sorter.capacity > 1 and scalar.is_cuda
            torch.testing.assert_close(scalar.cpu(), loss, atol=2e-6, rtol=1e-5)
            rendered = renderer.render(cams, *params)
            compare(rendered, images)
            # Two simultaneously live batches, reverse order, one unused image.
            partial = torch.autograd.grad(rendered[0].square().mean(), params)
            compare(partial, ref_rgb)
            with torch.no_grad():
                later = renderer.render(cams[::-1], *params)
                compare(later, images[::-1])
                compare(rendered, images)
            # Exact equality uses the same zero subgradient as Torch L1.
            zero = renderer.l1_loss(cams, [img.detach() for img in rendered], *params)
            assert zero.item() == 0
            assert all(not torch.count_nonzero(g) for g in torch.autograd.grad(zero, params))
        # The caller can leave the workspace before consuming its live graph.
        other.wait_stream(stream)
    with torch.cuda.stream(other):
        twice = torch.autograd.grad(2 * scalar, params, retain_graph=True)
        compare([g * 0.5 for g in twice], ref_l1)
        compare(torch.autograd.grad(scalar, params), ref_l1)
    other.synchronize()

    compilers = [None]
    if dxc := os.environ.get("TI_TEST_PARALLEL_SORT_DXC"):
        compilers.append(dxc)
    for compiler in compilers:
        with VulkanRGBTraining(1, adjoint_graph=True, sort_compiler_path=compiler) as replay, \
                VulkanRGBTraining(1, sort_provider="prefix") as eager:
            def result(renderer, cam):
                value = renderer.l1_loss([cam], gpu_targets[:1], *params)
                return (value.detach(), *torch.autograd.grad(value, params))

            camera = cams[0]
            zoom = camera._replace(tanfovx=camera.tanfovx * 0.8, scale_modifier=1.5)
            for cam in (camera, zoom, camera):
                compare(result(replay, cam), [x.cpu() for x in result(eager, cam)])
            assert replay.idle.adjoint_replay.graphs
            assert replay.sorter.graph_sort is not None
            assert replay.sorter.graph_sort.compiler_path == compiler
            assert eager.sorter.graph_sort is None
            # Two forwards can have distinct view-owned outputs backed by one sort workspace.
            a = replay.l1_loss([camera], gpu_targets[:1], *params)
            b = replay.l1_loss([zoom], gpu_targets[:1], *params)
            wanted = result(eager, camera)[1:]
            compare(torch.autograd.grad(a, params), [x.cpu() for x in wanted])
            wanted = result(eager, zoom)[1:]
            compare(torch.autograd.grad(b, params), [x.cpu() for x in wanted])

    # A single unknown count can be observed before sorting, including on retry.
    from gswarp._internal.backends.forge.tile_workspace import _TileSortWorkspace

    events = []
    readback, sort = ti.interop.readback_batch, _TileSortWorkspace.sort_training_view

    def observe_count(sources):
        ticket = readback(sources)
        events.append("issue")

        class Count:
            def wait(self):
                events.append("consume")
                return ticket.wait()

        return Count()

    def sort_view(*args):
        events.append("sort")
        return sort(*args)

    with VulkanRGBTraining(1) as renderer, patch.object(ti.interop, "readback_batch", observe_count), \
            patch.object(_TileSortWorkspace, "sort_training_view", sort_view), torch.no_grad():
        compare(renderer.render(cams[:1], *params), images[:1])
        assert renderer.sorter.capacity > 1
        assert events == ["issue", "sort", "consume"] * (len(events) // 3) and len(events) >= 6

    # A mathematical upper bound removes even the pair-count host observation.
    # Reuse one batch on a different stream; the only crossings are model and
    # cameras, pixels, then the five parameter gradients.
    groups = []
    original = ti.interop.torch_access

    def record(buffers, stream):
        groups.append(len(buffers))
        return original(buffers, stream)

    with VulkanRGBTraining(97 * 9) as renderer, patch.object(ti.interop, "torch_access", record), \
            patch.object(ti.interop, "readback_batch", side_effect=AssertionError("unnecessary readback")):
        for source in (stream, other):
            with torch.cuda.stream(source):
                loss = renderer.l1_loss(cams, gpu_targets, *params)
                compare(torch.autograd.grad(loss, params), ref_l1)
        assert groups == [11, 2, 5] * 2
        hidden = params[0].detach().clone()
        hidden[:, 2] = -10
        blank = renderer.render(cams[:1], hidden, *params[1:])[0]
        torch.testing.assert_close(blank, cams[0].bg[:, None, None].expand_as(blank))
        assert all(not torch.count_nonzero(g) for g in torch.autograd.grad(blank.sum(), params[1:]))
        # All depths coincide. Every tile must retain the original emission order,
        # even after replaying the same capacity with fewer or zero live pairs.
        tied = params[0].detach().clone()
        tied[:, 2] = 2.5
        with torch.no_grad():
            for xyz in (tied, hidden, tied):
                renderer.render(cams[:1], xyz, *params[1:])
                view = renderer.idle.views[0]
                ids, ranges = view.ids.to_numpy(), view.ranges.to_numpy()
                assert int(ranges.max()) > 1 if xyz is tied else int(ranges.max()) == 0
                for begin, end in ranges:
                    ordered = ids[begin:end]
                    assert (ordered[1:] > ordered[:-1]).all()

    with VulkanRGBTraining(32) as renderer:
        empty = [p[:0].detach().requires_grad_() for p in params]
        blank = renderer.render(cams, *empty)
        for img, cam in zip(blank, cams, strict=True):
            torch.testing.assert_close(img, cam.bg[:, None, None].expand_as(img))
        assert all(g.numel() == 0 for g in torch.autograd.grad(blank[0].sum(), empty))
        with unittest.TestCase().assertRaisesRegex(ValueError, "constant|differentiable"):
            renderer.l1_loss(cams, [t.detach().requires_grad_() for t in gpu_targets], *params)
        edited = [p.detach().clone().requires_grad_() for p in params]
        stale = renderer.l1_loss(cams, gpu_targets, *edited)
        with torch.no_grad():
            edited[0].add_(1)
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            torch.autograd.grad(stale, edited)
        del stale
        abandoned = renderer.render(cams, *params)
        del abandoned
        assert renderer.idle is not None
        live = renderer.l1_loss(cams, gpu_targets, *params)
        ti.reset()
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "reset"):
            torch.autograd.grad(live, params)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        unittest.main()
