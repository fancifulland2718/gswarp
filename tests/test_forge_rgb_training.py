"""Forge RGB autograd and buffer ownership on one GPU."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from contextlib import contextmanager
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class RGBTrainingTests(unittest.TestCase):
    def test_rgb_training(self):
        self.run_worker("vulkan")

    def test_cuda_rgb_training(self):
        self.run_worker("cuda")

    def run_worker(self, arch):
        env = dict(os.environ, GSWARP_DSL="forge", GSWARP_ARCH=arch)
        result = subprocess.run([sys.executable, __file__, "--worker"], env=env, capture_output=True, text=True)
        if result.returncode == 77:
            self.skipTest(f"requires {arch} training with a matching Torch CUDA device")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def worker():
    import torch
    import taichi_forge as ti
    import uuid

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks import rasterizer_microbench as scene
    from gswarp import rasterize_gaussians
    from gswarp.forge import RGBTraining, VulkanRGBTraining
    from gswarp._internal.backends.forge import tiles

    arch = os.environ["GSWARP_ARCH"]
    if not torch.cuda.is_available() or not torch.cuda.device_count() or not ti.lang.misc.is_arch_supported(getattr(ti, arch)):
        sys.exit(77)
    ti.init(arch=getattr(ti, arch), enable_fallback=False)
    if arch == "vulkan":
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
        with RGBTraining(1) as renderer:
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

    def check_lifetime():
        with RGBTraining(32, adjoint_graph=True) as renderer:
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

    # Change only the second view's scalars after reusing the same batch.
    # The two sizes, targets and visibility lists are intentionally different.
    with RGBTraining(1, adjoint_graph=True) as replay, RGBTraining(1) as eager:
        zoom = cams[1]._replace(tanfovy=0.75 * cams[1].tanfovy, scale_modifier=1.5)
        with torch.cuda.stream(other):
            first = replay.l1_loss(cams, gpu_targets, *params)
            compare(torch.autograd.grad(first, params), ref_l1)
            assert replay.idle.adjoint_replay.graphs
            # Keep cameras and graph topology, replace the ID buffers and
            # change the point order so stale bindings produce wrong gradients.
            replay.grow(replay.sorter.capacity + 1)
            reordered = [p.detach().flip((0,)).requires_grad_() for p in params]
            after_growth = replay.l1_loss(cams, gpu_targets, *reordered)
            compare(torch.autograd.grad(after_growth, reordered), [g.flip((0,)) for g in ref_l1])
            changed = [cams[0], zoom]
            second = replay.l1_loss(changed, gpu_targets, *params)
            live = replay.l1_loss(cams, gpu_targets, *params)
            compare(torch.autograd.grad(live, params), ref_l1)
            expected = eager.l1_loss(changed, gpu_targets, *params)
            want = [g.cpu() for g in torch.autograd.grad(expected, params)]
            compare(torch.autograd.grad(second, params, retain_graph=True), want)
            compare(torch.autograd.grad(second, params), want)

    if arch == "cuda":
        # Each provider must grow safely, and the normal optimizer must consume
        # the same five gradients as the public per-view rasterizer.
        for provider in ("native", "prefix"):
            leaves = [v.detach().clone().requires_grad_() for v in params]
            reference = [v.detach().clone().requires_grad_() for v in params]
            with RGBTraining(1, sort_provider=provider) as renderer:
                grads = torch.autograd.grad(renderer.l1_loss(cams, gpu_targets, *leaves), leaves)
                for p, grad, q, want in zip(leaves, grads, reference, ref_l1, strict=True):
                    p.grad, q.grad = grad, want.cuda()
                opt = torch.optim.Adam(leaves, lr=0.001, fused=True)
                oracle = torch.optim.Adam(reference, lr=0.001, fused=True)
                opt.step()
                oracle.step()
                for p, q in zip(leaves, reference, strict=True):
                    torch.testing.assert_close(p, q, atol=3e-6, rtol=5e-5)
                    compare([opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]],
                            [oracle.state[q]["exp_avg"].cpu(), oracle.state[q]["exp_avg_sq"].cpu()])
        with RGBTraining(4096) as renderer:
            # Strided caller storage is legal and receives the same gradients.
            strided = [torch.stack((v, v), dim=-1)[..., 0].detach().requires_grad_() for v in params]
            assert not any(v.is_contiguous() for v in strided)
            scalar = renderer.l1_loss(cams, gpu_targets, *strided)
            compare(torch.autograd.grad(scalar, strided), ref_l1)
            assert renderer.idle is not None and renderer.idle.model == ()
        # A borrowed, strided model goes through fixed private Graph inputs.
        with RGBTraining(4096, adjoint_graph=True) as replay, RGBTraining(4096) as eager:
            for data in (strided, [p.detach().clone().requires_grad_() for p in params]):
                with torch.no_grad():
                    data[1].mul_(0.8)
                got = replay.l1_loss(cams[:1], gpu_targets[:1], *data)
                ref = eager.l1_loss(cams[:1], gpu_targets[:1], *data)
                compare(torch.autograd.grad(got, data), [g.cpu() for g in torch.autograd.grad(ref, data)])
                assert replay.idle.model == () and replay.idle.adjoint_replay.graphs
        check_lifetime()
        return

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
    from gswarp._internal.backends.forge.rgb_training import _View

    events = []
    transfers_at_wait = []
    transfers = []
    acquired = set()
    torch_access = ti.interop.torch_access
    readback, sort, raster = ti.interop.readback_batch, _TileSortWorkspace.sort_training_view, _View.raster

    @contextmanager
    def observe_access(buffers, stream):
        with torch_access(buffers, stream) as tensors:
            outputs = {id(b) for b in buffers} if len(buffers) in (1, 2) else set()
            acquired.update(outputs)
            if outputs:
                transfers.append(len(outputs))
            try:
                yield tensors
            finally:
                acquired.difference_update(outputs)

    def observe_count(sources):
        ticket = readback(sources)
        events.append("issue")

        class Count:
            def wait(self):
                events.append("consume")
                assert not acquired
                transfers_at_wait.append(tuple(transfers))
                return ticket.wait()

        return Count()

    def sort_view(*args):
        events.append("sort")
        return sort(*args)

    def raster_view(view, kernel, model):
        assert id(view.image) not in acquired
        events.append(("raster", view.nx, kernel))
        return raster(view, kernel, model)

    with VulkanRGBTraining(1) as renderer, patch.object(ti.interop, "readback_batch", observe_count), \
            patch.object(_TileSortWorkspace, "sort_training_view", sort_view), \
            patch.object(_View, "raster", raster_view), patch.object(ti.interop, "torch_access", observe_access), \
            torch.no_grad():
        hidden = params[0].detach().clone()
        hidden[:, 2] = -10
        blank = renderer.render(cams[:1], hidden, *params[1:])[0]
        torch.testing.assert_close(blank, cams[0].bg[:, None, None].expand_as(blank))
        assert events[:3] == ["issue", "sort", "consume"] and len(events) == 4
        assert transfers_at_wait == [()]
        pixel = events[-1]
        events.clear()
        transfers.clear()
        compare(renderer.render(cams[:1], *params), images[:1])
        assert renderer.sorter.capacity > 1
        assert events[:4] == ["issue", "sort", pixel, "consume"]
        assert events[4:-1] == ["issue", "sort", "consume"] * ((len(events) - 5) // 3)
        assert len(events) >= 8 and events[-1] == pixel
        assert all(t == (1,) for t in transfers_at_wait[1:]) and transfers == [1, 1]
        events.clear()
        transfers.clear()
        compare(renderer.render(cams[:1], *params), images[:1])
        assert events == ["issue", "sort", pixel, "consume"]
        assert transfers_at_wait[-1] == (1,) and transfers == [1]
        with patch.dict(os.environ, GSWARP_FORGE_FORWARD="shared"):
            events.clear()
            transfers.clear()
            compare(renderer.render(cams[:1], *params), images[:1])
            shared = events[-1]
            assert shared != pixel and events == ["issue", "sort", pixel, "consume", shared]
            assert transfers_at_wait[-1] == (1,) and transfers == [1, 1]
            events.clear()
            transfers.clear()
            compare(renderer.render(cams[:1], *params), images[:1])
            assert events == ["issue", "sort", "consume", shared]
            assert transfers_at_wait[-1] == () and not acquired
        for choice, expected in (
            ("pixel", ["issue", "sort", shared, "consume", pixel]),
            ("shared", ["issue", "sort", "consume", shared]),
            ("pixel", ["issue", "sort", "consume", pixel]),
        ):
            events.clear()
            with patch.dict(os.environ, GSWARP_FORGE_FORWARD=choice):
                compare(renderer.render(cams[:1], *params), images[:1])
            assert events == expected
        compare(renderer.render(cams[:1], *params), images[:1])
        transfers.clear()
        with patch.object(ti.interop.ReadbackTicket, "wait", side_effect=RuntimeError("failed count")):
            with unittest.TestCase().assertRaisesRegex(RuntimeError, "failed count"):
                renderer.render(cams[:1], *params)
        assert transfers == [1] and not acquired
        compare(renderer.render(cams[:1], *params), images[:1])

    # Only the larger view needs a count. The smaller view can finish on the
    # cold frame too. Both sorts and a single grouped snapshot precede the wait.
    with VulkanRGBTraining(500) as renderer, patch.object(ti.interop, "readback_batch", observe_count), \
            patch.object(_TileSortWorkspace, "sort_training_view", sort_view), \
            patch.object(_View, "raster", raster_view), patch.object(ti.interop, "torch_access", observe_access):
        events.clear()
        transfers.clear()
        value = renderer.l1_loss(cams, gpu_targets, *params)
        assert [e if isinstance(e, str) else e[:2] for e in events] == [
            "issue", "sort", "sort", ("raster", 2), "consume", ("raster", 3)]
        compare(torch.autograd.grad(value, params), ref_l1)
        assert transfers_at_wait[-1] == ()
        events.clear()
        transfers.clear()
        value = renderer.l1_loss(cams, gpu_targets, *params)
        assert [e if isinstance(e, str) else e[:2] for e in events] == [
            "issue", "sort", "sort", ("raster", 3), ("raster", 2), "consume"]
        compare(torch.autograd.grad(value, params), ref_l1)
        assert transfers_at_wait[-1] == (2,) and transfers == [2] and not acquired

        # Redo the larger view after CUDA already signed both private images.
        # The smaller view retains its own loss and its half-weighted adjoint.
        kernels = _View.kernels

        def change_one(view, count):
            if view.nx == 3:
                with patch.dict(os.environ, GSWARP_FORGE_FORWARD="shared"):
                    return kernels(view, count)
            return kernels(view, count)

        transfers.clear()
        with patch.object(_View, "kernels", change_one):
            value = renderer.l1_loss(cams, gpu_targets, *params)
            torch.testing.assert_close(value.cpu(), loss, atol=2e-6, rtol=1e-5)
            compare(torch.autograd.grad(value, params), ref_l1)
        assert transfers_at_wait[-1] == (2,) and transfers == [2, 1]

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

    check_lifetime()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        unittest.main()
