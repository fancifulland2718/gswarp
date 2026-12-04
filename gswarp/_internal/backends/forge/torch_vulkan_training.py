"""Batched RGB training with Vulkan kernels and stream-ordered Torch CUDA tensors."""

from contextlib import ExitStack
import math

import torch
from torch.autograd.function import once_differentiable

from ...coverage import BASELINE_3DGS_COVERAGE, resolve_tile_coverage_mode_id
from . import geometry, tiles
from .runtime import _lock, launch, ti
from .tile_workspace import _TileSortWorkspace


def _clear(*arrays):
    program = ti.lang.impl.get_runtime().prog
    for array in arrays:
        program.fill_int(array.arr, 0)


@ti.kernel
def _add_shape_gradients(dm: geometry.points, ds: geometry.points, dq: geometry.quats,
                         means: geometry.points, scales: geometry.points, rotations: geometry.quats):
    for i in dm:
        means[i] += dm[i]
        scales[i] += ds[i]
        rotations[i] += dq[i]


class _View:
    def __init__(self, shared, n, height, width, capacity):
        self.nx = (width + 15) // 16
        self.camera = (shared(ti.f32, (4, 4)), shared(ti.f32, (4, 4)), shared(ti.f32, 3))
        self.image = shared(ti.f32, (3, height, width))
        self.cov = ti.ndarray(geometry.vec6, n)
        self.radii = ti.ndarray(ti.i32, n)
        self.proj_2d = ti.ndarray(ti.math.vec2, n)
        self.conic_2d = ti.ndarray(ti.math.vec3, n)
        self.footprint = ti.ndarray(ti.math.vec3, n)
        self.depth = ti.ndarray(ti.f32, n)
        self.rect = ti.ndarray(ti.math.ivec4, n)
        self.ids = ti.ndarray(ti.i32, capacity)
        self.ranges = ti.ndarray(ti.math.ivec2, self.nx * ((height + 15) // 16))
        self.total = ti.ndarray(ti.i64, 1)
        self.last = ti.ndarray(ti.i32, (height, width))
        self.trans = ti.ndarray(ti.f32, (1, height, width))
        self.depth_image = ti.ndarray(ti.f32, self.trans.shape)
        self.alpha = ti.ndarray(ti.f32, self.trans.shape)
        self.zero_image = ti.ndarray(ti.f32, self.trans.shape)
        _clear(self.zero_image)

    def project(self, model):
        xyz, _, opacity, scales, rotation = model
        view, proj, _ = self.camera_arrays
        c = self.settings
        launch(geometry.project, xyz, self.cov, scales, rotation, c.scale_modifier, True, False,
               self.radii, xyz, self.depth, opacity, view, proj, c.image_width, c.image_height,
               c.tanfovx, c.tanfovy, 0., self.proj_2d, self.conic_2d, self.footprint,
               self.depth, self.radii, self.rect)

    def bin(self, sorter, opacity, mode, read_count_early=False):
        if self.ids.shape[0] < sorter.capacity:
            self.ids = ti.ndarray(ti.i32, sorter.capacity)
        ends = sorter.scan_projected(self.radii.shape[0], self, opacity, mode, launch)
        ticket = None
        native_graph = sorter.provider == "device_native" and sorter.compiler_path is None
        if read_count_early or (native_graph and self.radii.shape[0] * self.ranges.shape[0] > sorter.capacity):
            launch(tiles.publish_pair_count, ends, self.total)
        if read_count_early:
            ticket = ti.interop.readback_batch((self.total,))
        if native_graph or (read_count_early and sorter.compiler_path is not None):
            sorter.sort_training_view(self, mode)
            return ticket
        prefix = sorter.sort_projected_prefix(self, mode, self.nx, self.ranges.shape[0], launch)
        _clear(self.ranges)
        if read_count_early:
            launch(tiles.export_sorted_prefix, *prefix[:3], self.ranges, self.ids)
        else:
            launch(tiles.export_prefix_ranges, *prefix, self.ranges, self.ids, self.total)
        return ticket

    @property
    def camera_arrays(self):
        return tuple(b.ndarray for b in self.camera)

    def raster(self, kernel, model):
        _, rgb, opacity, _, _ = model
        launch(kernel, self.ranges, self.ids, self.proj_2d, self.conic_2d, opacity, rgb, self.depth,
               self.camera[2].ndarray, 0, self.image.ndarray, self.depth_image, self.alpha,
               self.last, self.trans, 0, False, self.radii, self.depth, self.depth)


class _Batch:
    def __init__(self, n, sizes, capacity, device, adjoint_graph=False):
        self.key = n, sizes, device
        self.owners = ExitStack()
        self.adjoint_replay = None

        def shared(dtype, shape):
            return self.owners.enter_context(ti.interop.TorchVulkanBuffer(dtype, shape, device=device))

        try:
            layout = (ti.math.vec3, ti.math.vec3, ti.f32, ti.math.vec3, ti.math.vec4)
            self.inputs = tuple(shared(dtype, n) for dtype in layout)
            self.grads = tuple(shared(dtype, n) for dtype in layout)
            self.views = [_View(shared, n, h, w, capacity) for h, w in sizes]
            self.center, self.conic, self.z = (ti.ndarray(d, n) for d in (ti.math.vec2, ti.math.vec3, ti.f32))
            self.zero_xy, self.zero_conic = ti.ndarray(ti.math.vec2, n), ti.ndarray(ti.math.vec3, n)
            _clear(self.zero_xy, self.zero_conic)
            self.proxy, self.dcov = ti.ndarray(ti.math.vec3, n), ti.ndarray(geometry.vec6, n)
            if len(sizes) > 1:
                self.shape_scratch = tuple(ti.ndarray(d, n) for d in (ti.math.vec3, ti.math.vec3, ti.math.vec4))
            if adjoint_graph and len(sizes) == 1:
                from .graph_adjoint import RGBAdjointGraph

                self.adjoint_replay = RGBAdjointGraph()
                self.owners.callback(self.adjoint_replay.close)
        except BaseException:
            self.owners.close()
            raise

    def forward(self, workspace, cameras, targets, params):
        stream = torch.cuda.current_stream(params[0].device)
        camera_buffers = [b for view in self.views for b in view.camera]
        sources = [*params]
        sources[2] = params[2].reshape(-1)
        for view, c in zip(self.views, cameras, strict=True):
            view.settings = c
            sources.extend((c.viewmatrix, c.projmatrix, c.bg))
        with ti.interop.torch_access((*self.inputs, *camera_buffers), stream) as aliases:
            for dest, source in zip(aliases, sources, strict=True):
                source.record_stream(stream)
                dest.copy_(source)
        model = tuple(b.ndarray for b in self.inputs)
        unbounded = [v for v in self.views if v.radii.shape[0] * v.ranges.shape[0] > workspace.sorter.capacity]
        early = len(self.views) == 1 and bool(unbounded)
        ticket = None
        for view in self.views:
            view.pair_count = None
            view.project(model)
            ticket = view.bin(workspace.sorter, model[2], workspace.coverage, early)
        # The bounded emit kernel skips all writes on overflow. Check the exact
        # 64-bit totals together, then re-emit only the views that did not fit.
        while unbounded:
            if ticket is None:
                ticket = ti.interop.readback_batch([v.total for v in unbounded])
            totals = ticket.wait()
            for view, total in zip(unbounded, totals, strict=True):
                view.pair_count = int(total[0])
            overflow = [v for v, total in zip(unbounded, totals, strict=True)
                        if int(total[0]) > workspace.sorter.capacity]
            if not overflow:
                break
            workspace.grow(max(int(t[0]) for t in totals))
            for view in overflow:
                ticket = view.bin(workspace.sorter, model[2], workspace.coverage, early)
            # The first retry can size coverage records before the exact pair count is known.
            unbounded = overflow
        for view in self.views:
            render, view.adjoint = tiles.raster_kernels(
                (view.ranges.shape[0], len(params[0]), view.pair_count), with_depth=False
            )
            view.raster(render, model)
        with ti.interop.torch_access([v.image for v in self.views], stream) as images:
            if targets is None:
                # Returned tensors may outlive or be mutated independently of the workspace.
                return tuple(image.clone() for image in images)
            losses = []
            for image, target in zip(images, targets, strict=True):
                target.record_stream(stream)
                residual = image - target
                losses.append(residual.abs().mean())
                # The Vulkan adjoint consumes the same allocation. Torch's L1
                # subgradient at zero is zero. No pixel buffer leaves the scope.
                torch.sign(residual, out=image)
                image.mul_(1.0 / (len(images) * image.numel()))
            return torch.stack(losses).mean()

    def backward(self, gradients, l1):
        stream = torch.cuda.current_stream(self.key[2])
        if not l1:
            with ti.interop.torch_access([v.image for v in self.views], stream) as images:
                for image, grad in zip(images, gradients, strict=True):
                    if grad is not None:
                        grad.record_stream(stream)
                        image.copy_(grad)
        if l1 and self.adjoint_replay is not None:
            self.adjoint_replay.run(self, gradients)
        else:
            self.dispatch_backward(gradients, l1, launch, _clear)
        with ti.interop.torch_access(self.grads, stream) as values:
            return tuple(v * gradients[0] if l1 else v.clone() for v in values)

    def dispatch_backward(self, gradients, l1, submit, clear):
        xyz, rgb, op, scales, rot = (b.ndarray for b in self.inputs)
        dm, dc, do, ds, dq = (b.ndarray for b in self.grads)
        single = len(self.views) == 1
        # Projection and covariance overwrite every point, including culled points.
        if single:
            if not l1 and gradients[0] is None:
                clear(dm, dc, do, ds, dq)
                return
            clear(dc, do, self.center, self.conic, self.z)
        else:
            clear(dm, dc, do, ds, dq)
        mean, scale, rotation = (dm, ds, dq) if single else self.shape_scratch
        for i in reversed(range(len(self.views))):
            if not l1 and gradients[i] is None:
                continue
            v = self.views[i]
            c = v.settings
            view, proj, bg = v.camera_arrays
            if not single:
                clear(self.center, self.conic, self.z)
            submit(v.adjoint, v.ranges, v.ids, v.proj_2d, v.conic_2d, op, rgb, v.depth, bg, 0,
                   v.trans, v.last, v.image.ndarray, v.zero_image, v.zero_image,
                   self.center, self.conic, do, dc, self.z)
            submit(geometry.project_backward, xyz, v.cov, view, proj, c.tanfovx, c.tanfovy,
                   c.image_width / (2 * c.tanfovx), c.image_height / (2 * c.tanfovy),
                   v.radii, v.footprint, self.center, self.zero_xy, self.z, self.conic,
                   self.zero_conic, self.zero_conic, 0, self.proxy, mean, self.dcov)
            submit(geometry.covariance_backward, scales, rot, c.scale_modifier, self.dcov, scale, rotation)
            if not single:
                submit(_add_shape_gradients, mean, scale, rotation, dm, ds, dq)


class _Lease:
    def __init__(self, workspace, batch):
        self.workspace = workspace
        self.batch = batch
        self.reusable = False

    def __del__(self):
        with _lock:
            if not self.reusable or self.workspace.closed or self.workspace.idle is not None:
                self.batch.owners.close()
            else:
                self.workspace.idle = self.batch


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(ctx, workspace, cameras, targets, *params):
        ctx.set_materialize_grads(False)
        with _lock:
            lease = workspace.acquire(params[0], cameras)
            result = lease.batch.forward(workspace, cameras, targets, params)
            lease.reusable = True
            ctx.lease = lease
            ctx.l1 = targets is not None
            ctx.save_for_backward(*params)
            return result

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        opacity = ctx.saved_tensors[2]  # Also checks the input versions for this forward.
        with _lock:
            lease = ctx.lease
            lease.workspace.check_program()
            try:
                dm, dc, do, ds, dq = lease.batch.backward(gradients, ctx.l1)
            except BaseException:
                lease.reusable = False
                raise
            keep_graph = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)
            if keep_graph is not None and not keep_graph():
                ctx.lease = None
        return None, None, None, dm, dc, do.reshape_as(opacity), ds, dq


class VulkanRGBTraining:
    """Standard fixed-topology RGB batches on Vulkan with eager CUDA Torch endpoints.

    Inputs are FP32 position, activated RGB, opacity, scales and normalized
    wxyz rotation. Each live batch owns its forward state until backward.
    adjoint_graph replays the single-view L1 backward pass. Passing a SPIR-V
    DXC as sort_compiler_path enables FidelityFX Graph sorting on single views
    whose pair count must be checked. The default uses native packed radix
    sorting. sort_provider="prefix" selects the device-count merge plan.
    """

    def __init__(self, pair_capacity, *, coverage="auto", sort_compiler_path=None, adjoint_graph=False,
                 sort_provider=None):
        if type(pair_capacity) is not int or not 0 < pair_capacity <= 2**31 - 1:
            raise ValueError("pair_capacity must be a positive int32")
        self.program = ti.lang.impl.get_runtime().prog
        if self.program is None or self.program.config().arch != ti.vulkan:
            raise RuntimeError("Initialize Forge Vulkan before opening the training workspace")
        caps = ti.interop.capabilities().get("providers", {}).get("torch_vulkan", {})
        if not (caps.get("candidate") and caps.get("grouped_access")):
            raise RuntimeError("Vulkan CUDA external memory and grouped semaphore handoffs are required")
        self.coverage = resolve_tile_coverage_mode_id(coverage, BASELINE_3DGS_COVERAGE)
        self.adjoint_graph = adjoint_graph
        if sort_provider not in (None, "native", "prefix") or (sort_provider and sort_compiler_path is not None):
            raise ValueError("Choose native, prefix, or a FidelityFX compiler path")
        # The optional SDK route retains its prefix fallback for multi-view batches.
        provider = sort_provider or ("prefix" if sort_compiler_path is not None else "native")
        self.sorter = _TileSortWorkspace(pair_capacity, "device_" + provider, sort_compiler_path)
        self.idle = None
        self.closed = False

    def check_program(self):
        if self.program is not ti.lang.impl.get_runtime().prog:
            raise RuntimeError("The Vulkan runtime for this training batch was reset")

    def grow(self, required):
        if required > 2**31 - 1:
            raise OverflowError("tile pair count exceeds int32 indexing")
        self.sorter.close()
        self.sorter = _TileSortWorkspace(required, self.sorter.provider, self.sorter.compiler_path)

    def acquire(self, xyz, cameras):
        self.check_program()
        if self.closed:
            raise RuntimeError("The Vulkan RGB training workspace is closed")
        sizes = tuple((c.image_height, c.image_width) for c in cameras)
        key = len(xyz), sizes, xyz.device
        if self.idle is not None and self.idle.key == key:
            batch, self.idle = self.idle, None
        else:
            if self.idle is not None:
                self.idle.owners.close()
                self.idle = None
            batch = _Batch(len(xyz), sizes, self.sorter.capacity, xyz.device, self.adjoint_graph)
        return _Lease(self, batch)

    def _apply(self, cameras, targets, params):
        if self.closed:
            raise RuntimeError("The Vulkan RGB training workspace is closed")
        self.check_program()
        cameras = tuple(cameras)
        xyz, _, opacity, _, _ = params
        n = len(xyz)
        shapes = [(n, 3), (n, 3), (n, 1) if opacity.ndim == 2 else (n,), (n, 3), (n, 4)]
        if xyz.device.type != "cuda" or not cameras:
            raise ValueError("Provide CUDA model tensors and at least one camera")
        with torch.cuda.device(xyz.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Vulkan interop requires an eager CUDA stream")

        def check(t, shape):
            if t.shape != shape or t.device != xyz.device or t.dtype != torch.float32:
                raise ValueError(f"Expected FP32 tensor of shape {shape} on {xyz.device}")

        for t, shape in zip(params, shapes, strict=True):
            check(t, shape)
        for c in cameras:
            if c.prefiltered or c.antialiasing or c.binning_sort_mode not in (None, "auto", "warp_radix"):
                raise ValueError("Use standard RGB with packed tile sorting")
            if min(c.image_width, c.image_height) <= 0 or not all(math.isfinite(v) and v > 0 for v in (c.tanfovx, c.tanfovy)):
                raise ValueError("Camera dimensions and field of view must be positive")
            for t, shape in ((c.viewmatrix, (4, 4)), (c.projmatrix, (4, 4)), (c.bg, (3,))):
                check(t, shape)
                if t.requires_grad:
                    raise ValueError("Camera and background must be constant")
        if targets is not None:
            targets = tuple(targets)
            for t, c in zip(targets, cameras, strict=True):
                check(t, (3, c.image_height, c.image_width))
                if t.requires_grad:
                    raise ValueError("Use render() for differentiable targets")
        if not n:
            zero = sum(p.sum() for p in params)
            images = tuple(c.bg[:, None, None].expand(3, c.image_height, c.image_width) + zero for c in cameras)
            if targets is None:
                return images
            return torch.stack([(a - b).abs().mean() for a, b in zip(images, targets, strict=True)]).mean()
        return _Render.apply(self, cameras, targets, *params)

    def render(self, cameras, means, colors, opacity, scales, rotations):
        """Return independent CUDA RGB images for arbitrary differentiable Torch losses."""
        return self._apply(cameras, None, (means, colors, opacity, scales, rotations))

    def l1_loss(self, cameras, targets, means, colors, opacity, scales, rotations):
        """Compute mean per-view RGB L1 and write its adjoint directly into shared storage."""
        return self._apply(cameras, targets, (means, colors, opacity, scales, rotations))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with _lock:
            self.closed = True
            self.sorter.close()
            if self.idle is not None:
                self.idle.owners.close()
                self.idle = None
