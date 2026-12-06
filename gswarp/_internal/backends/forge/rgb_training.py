"""Batched Forge RGB training with stream-ordered Torch CUDA tensors."""

from contextlib import ExitStack
import math

import torch
from torch.autograd.function import once_differentiable

from ...coverage import BASELINE_3DGS_COVERAGE, resolve_tile_coverage_mode_id
from . import geometry, rgb_adjoint_kernels as adjoints, tiles
from .runtime import _lock, launch, ti
from .tile_workspace import _TileSortWorkspace
from .training_buffers import CudaBuffers, VulkanBuffers


def _clear(*arrays):
    program = ti.lang.impl.get_runtime().prog
    for array in arrays:
        if isinstance(array, torch.Tensor):
            array.zero_()
        else:
            program.fill_int(array.arr, 0)


def _clear_adjoints(_kernel, *arrays):
    _clear(*arrays)


class _View:
    def __init__(self, shared, buffers, n, height, width, capacity):
        self.buffers = buffers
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
        self.total = buffers.count()
        self.previous_forward = None
        self.forward_hint = None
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

    def bin(self, sorter, opacity, mode, checked_views, single_view):
        if self.ids.shape[0] < sorter.capacity:
            self.ids = ti.ndarray(ti.i32, sorter.capacity)
        ends = sorter.scan_projected(self.radii.shape[0], self, opacity, mode, launch)
        ticket = None
        native_graph = sorter.provider == "device_native" and sorter.compiler_path is None
        snapshot = bool(checked_views) and self is checked_views[-1]
        if snapshot or (native_graph and self in checked_views):
            launch(tiles.publish_pair_count, ends, self.total)
        if snapshot:
            ticket = self.buffers.snapshot(tuple(v.total for v in checked_views))
        if native_graph or (single_view and snapshot and sorter.compiler_path is not None):
            sorter.sort_training_view(self, mode)
            return ticket
        prefix = sorter.sort_projected_prefix(self, mode, self.nx, self.ranges.shape[0], launch)
        _clear(self.ranges)
        if snapshot:
            launch(tiles.export_sorted_prefix, *prefix[:3], self.ranges, self.ids)
        else:
            launch(tiles.export_prefix_ranges, *prefix, self.ranges, self.ids, self.total)
        return ticket

    def kernels(self, pair_count):
        return tiles.raster_kernels((self.ranges.shape[0], self.radii.shape[0], pair_count), with_depth=False)

    @property
    def camera_arrays(self):
        return tuple(b.ndarray for b in self.camera)

    def raster(self, kernel, model):
        _, rgb, opacity, _, _ = model
        launch(kernel, self.ranges, self.ids, self.proj_2d, self.conic_2d, opacity, rgb, self.depth,
               self.camera[2].ndarray, 0, self.image.ndarray, self.depth_image, self.alpha,
               self.last, self.trans, 0, False, self.radii, self.depth, self.depth)


class _Batch:
    def __init__(self, n, sizes, capacity, device, buffers, adjoint_graph=False):
        self.buffers = buffers
        self.key = n, sizes, device
        self.owners = ExitStack()
        self.adjoint_replay = None

        def shared(dtype, shape):
            return buffers.buffer(self.owners, dtype, shape, device)

        try:
            layout = (ti.math.vec3, ti.math.vec3, ti.f32, ti.math.vec3, ti.math.vec4)
            fixed_inputs = isinstance(buffers, VulkanBuffers) or adjoint_graph
            self.inputs = tuple(shared(dtype, n) for dtype in layout) if fixed_inputs else ()
            self.model = ()
            self.grads = tuple(shared(dtype, n) for dtype in layout)
            self.views = [_View(shared, buffers, n, h, w, capacity) for h, w in sizes]
            self.center, self.conic, self.z = (ti.ndarray(d, n) for d in (ti.math.vec2, ti.math.vec3, ti.f32))
            self.zero_xy, self.zero_conic = ti.ndarray(ti.math.vec2, n), ti.ndarray(ti.math.vec3, n)
            _clear(self.zero_xy, self.zero_conic)
            self.proxy, self.dcov = ti.ndarray(ti.math.vec3, n), ti.ndarray(geometry.vec6, n)
            if len(sizes) > 1:
                self.shape_scratch = tuple(ti.ndarray(d, n) for d in (ti.math.vec3, ti.math.vec3, ti.math.vec4))
            if adjoint_graph:
                from .graph_adjoint import RGBAdjointGraph

                self.adjoint_replay = RGBAdjointGraph(cuda=isinstance(buffers, CudaBuffers))
                self.owners.callback(self.adjoint_replay.close)
        except BaseException:
            self.owners.close()
            raise

    def forward(self, workspace, cameras, targets, params):
        stream = torch.cuda.current_stream(params[0].device)
        camera_buffers = [b for view in self.views for b in view.camera]
        model = (*params[:2], params[2].reshape(-1), *params[3:])
        # A CUDA L1 Graph binds private model storage. Ordinary CUDA render
        # calls can still borrow the caller's model in the same workspace.
        inputs = self.inputs if targets is not None or isinstance(self.buffers, VulkanBuffers) else ()
        if inputs:
            self.model = tuple(b.ndarray for b in inputs)
            sources = list(model)
        else:
            # CUDA kernels can borrow the saved model for the lifetime of this
            # forward. Camera tensors still get private snapshots for backward.
            for param in params:
                param.record_stream(stream)
            self.model = tuple(p.detach().contiguous() for p in model)
            sources = []
        for view, c in zip(self.views, cameras, strict=True):
            view.settings = c
            sources.extend((c.viewmatrix, c.projmatrix, c.bg))
        with self.buffers.access((*inputs, *camera_buffers), stream) as aliases:
            for dest, source in zip(aliases, sources, strict=True):
                source.record_stream(stream)
                dest.copy_(source)
        targets_by_view = None if targets is None else dict(zip(self.views, targets, strict=True))
        parts = self._render_views(workspace, self.model, stream, targets_by_view)
        ordered = tuple(parts[v] for v in self.views)
        if targets is None:
            return ordered
        return torch.stack(ordered).mean()

    def _consume(self, views, targets, stream):
        with self.buffers.access([v.image for v in views], stream) as images:
            if targets is None:
                # Returned tensors may outlive or be mutated independently of the workspace.
                return {v: image.clone() for v, image in zip(views, images, strict=True)}
            losses = {}
            for view, image in zip(views, images, strict=True):
                target = targets[view]
                target.record_stream(stream)
                residual = image - target
                losses[view] = residual.abs().mean()
                # The Forge adjoint consumes the same allocation. Torch's L1
                # subgradient at zero is zero. No pixel buffer leaves the scope.
                torch.sign(residual, out=image)
                image.mul_(1.0 / (len(self.views) * image.numel()))
            return losses

    def _render_views(self, workspace, model, stream, targets):
        checked = [v for v in self.views if v.radii.shape[0] * v.ranges.shape[0] > workspace.sorter.capacity]
        single = len(self.views) == 1
        ticket = None
        for view in self.views:
            view.project(model)
            snapshot = view.bin(workspace.sorter, model[2], workspace.coverage, checked, single)
            if snapshot is not None:
                ticket = snapshot

        submitted = {}
        counts = {}
        parts = {}
        if ticket is not None:
            # Sorting produces bounded ranges even on overflow. Only this batch
            # can see its raster outputs until the count and kernel are verified.
            for view in self.views:
                render = view.forward_hint if view in checked else view.kernels(None)[0]
                if render is not None:
                    view.raster(render, model)
                    submitted[view] = render
            if len(submitted) == len(self.views):
                # The Vulkan handoff submits pending commands; CUDA is stream ordered.
                # These CUDA results and adjoint buffers stay private until validation.
                parts = self._consume(self.views, targets, stream)

        while ticket is not None:
            for view, total in zip(checked, ticket.wait(), strict=True):
                counts[view] = int(total[0])
            checked = [v for v in checked if counts[v] > workspace.sorter.capacity]
            if not checked:
                break
            workspace.grow(max(counts[v] for v in checked))
            for view in checked:
                submitted.pop(view, None)
                parts.pop(view, None)
                ticket = view.bin(workspace.sorter, model[2], workspace.coverage, checked, single)

        for view in self.views:
            render, view.adjoint = view.kernels(counts.get(view))
            early = submitted.get(view)
            if early is not render:
                parts.pop(view, None)
                view.raster(render, model)
            # After a change, wait for consecutive matching routes. Alternating
            # views of the same dimensions would otherwise redo every other frame.
            view.forward_hint = render if view.previous_forward is None or view.previous_forward is render else None
            view.previous_forward = render
        missing = [v for v in self.views if v not in parts]
        if missing:
            parts.update(self._consume(missing, targets, stream))
        return parts

    def backward(self, gradients, l1):
        stream = torch.cuda.current_stream(self.key[2])
        if not l1:
            with self.buffers.access([v.image for v in self.views], stream) as images:
                for image, grad in zip(images, gradients, strict=True):
                    if grad is not None:
                        grad.record_stream(stream)
                        image.copy_(grad)
        if l1 and self.adjoint_replay is not None:
            self.adjoint_replay.run(self, gradients)
        else:
            self.dispatch_backward(gradients, l1, launch, _clear_adjoints)
        with self.buffers.access(self.grads, stream) as values:
            return tuple(v * gradients[0] if l1 else v.clone() for v in values)

    def dispatch_backward(self, gradients, l1, submit, clear):
        xyz, rgb, op, scales, rot = self.model
        dm, dc, do, ds, dq = (b.ndarray for b in self.grads)
        single = len(self.views) == 1
        # Projection and covariance overwrite every point, including culled points.
        if single:
            if not l1 and gradients[0] is None:
                clear(adjoints.clear_model, dm, dc, do, ds, dq)
                return
            clear(adjoints.clear_single, dc, do, self.center, self.conic, self.z)
        else:
            clear(adjoints.clear_model, dm, dc, do, ds, dq)
        mean, scale, rotation = (dm, ds, dq) if single else self.shape_scratch
        for i in reversed(range(len(self.views))):
            if not l1 and gradients[i] is None:
                continue
            v = self.views[i]
            c = v.settings
            view, proj, bg = v.camera_arrays
            if not single:
                clear(adjoints.clear_view, self.center, self.conic, self.z)
            submit(v.adjoint, v.ranges, v.ids, v.proj_2d, v.conic_2d, op, rgb, v.depth, bg, 0,
                   v.trans, v.last, v.image.ndarray, v.zero_image, v.zero_image,
                   self.center, self.conic, do, dc, self.z)
            submit(geometry.project_backward, xyz, v.cov, view, proj, c.tanfovx, c.tanfovy,
                   c.image_width / (2 * c.tanfovx), c.image_height / (2 * c.tanfovy),
                   v.radii, v.footprint, self.center, self.zero_xy, self.z, self.conic,
                   self.zero_conic, self.zero_conic, 0, self.proxy, mean, self.dcov)
            submit(geometry.covariance_backward, scales, rot, c.scale_modifier, self.dcov, scale, rotation)
            if not single:
                submit(adjoints.add_shape_gradients, mean, scale, rotation, dm, ds, dq)


class _Lease:
    def __init__(self, workspace, batch):
        self.workspace = workspace
        self.batch = batch
        self.reusable = False

    def __del__(self):
        with _lock:
            self.batch.model = ()
            if not self.reusable or self.workspace.closed or self.workspace.idle is not None:
                self.batch.owners.close()
            else:
                self.workspace.idle = self.batch


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(ctx, workspace, cameras, targets, *params):
        ctx.set_materialize_grads(False)
        device = params[0].device
        with _lock, workspace.buffers.submission(device) as caller:
            lease = workspace.acquire(params[0], cameras)
            result = lease.batch.forward(workspace, cameras, targets, params)
            lease.reusable = True
            if caller is not None:
                for value in (result if targets is None else (result,)):
                    value.record_stream(caller)
            ctx.lease = lease
            ctx.l1 = targets is not None
            ctx.save_for_backward(*params)
            return result

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        opacity = ctx.saved_tensors[2]  # Also checks the input versions for this forward.
        lease = ctx.lease
        with _lock, lease.workspace.buffers.submission(opacity.device, gradients) as caller:
            lease.workspace.check_program()
            try:
                dm, dc, do, ds, dq = lease.batch.backward(gradients, ctx.l1)
                if caller is not None:
                    for grad in (dm, dc, do, ds, dq):
                        grad.record_stream(caller)
            except BaseException:
                lease.reusable = False
                raise
            keep_graph = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)
            if keep_graph is not None and not keep_graph():
                ctx.lease = None
        return None, None, None, dm, dc, do.reshape_as(opacity), ds, dq


class RGBTraining:
    """Standard fixed-topology RGB batches on Forge CUDA or Vulkan with eager CUDA Torch endpoints.

    Inputs are FP32 position, activated RGB, opacity, scales and normalized
    wxyz rotation. Each live batch owns its forward state until backward.
    adjoint_graph replays the batched L1 backward pass with fixed model storage. Passing a SPIR-V
    DXC as sort_compiler_path enables FidelityFX Graph sorting on single views
    whose pair count must be checked. The default uses native packed radix
    sorting. sort_provider="prefix" selects the device-count merge plan.
    """

    _required_arch = None

    def __init__(self, pair_capacity, *, coverage="auto", sort_compiler_path=None, adjoint_graph=False,
                 sort_provider=None):
        if type(pair_capacity) is not int or not 0 < pair_capacity <= 2**31 - 1:
            raise ValueError("pair_capacity must be a positive int32")
        self.program = ti.lang.impl.get_runtime().prog
        if self.program is None or self.program.config().arch not in (ti.cuda, ti.vulkan):
            raise RuntimeError("Initialize Forge CUDA or Vulkan before opening the RGB training workspace")
        if self._required_arch is not None and self.program.config().arch != self._required_arch:
            raise RuntimeError("Initialize Forge Vulkan before opening the training workspace")
        if self.program.config().arch == ti.cuda:
            if sort_compiler_path is not None:
                raise ValueError("The external sort compiler requires Forge Vulkan")
            self.buffers = CudaBuffers()
        else:
            self.buffers = VulkanBuffers()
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
            raise RuntimeError("The Forge runtime for this training batch was reset")

    def grow(self, required):
        if required > 2**31 - 1:
            raise OverflowError("tile pair count exceeds int32 indexing")
        self.sorter.close()
        self.sorter = _TileSortWorkspace(required, self.sorter.provider, self.sorter.compiler_path)

    def acquire(self, xyz, cameras):
        self.check_program()
        if self.closed:
            raise RuntimeError("The RGB training workspace is closed")
        sizes = tuple((c.image_height, c.image_width) for c in cameras)
        key = len(xyz), sizes, xyz.device
        if self.idle is not None and self.idle.key == key:
            batch, self.idle = self.idle, None
        else:
            if self.idle is not None:
                self.idle.owners.close()
                self.idle = None
            batch = _Batch(len(xyz), sizes, self.sorter.capacity, xyz.device, self.buffers, self.adjoint_graph)
        return _Lease(self, batch)

    def _apply(self, cameras, targets, params):
        if self.closed:
            raise RuntimeError("The RGB training workspace is closed")
        self.check_program()
        cameras = tuple(cameras)
        xyz, _, opacity, _, _ = params
        n = len(xyz)
        shapes = [(n, 3), (n, 3), (n, 1) if opacity.ndim == 2 else (n,), (n, 3), (n, 4)]
        if xyz.device.type != "cuda" or not cameras:
            raise ValueError("Provide CUDA model tensors and at least one camera")
        with torch.cuda.device(xyz.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("RGB training requires an eager CUDA stream")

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


class VulkanRGBTraining(RGBTraining):
    """Standard RGB training with Vulkan rasterization and Torch CUDA endpoints."""

    _required_arch = ti.vulkan
