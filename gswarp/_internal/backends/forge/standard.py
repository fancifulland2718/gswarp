"""Forge implementation of the registered standard 3DGS stage protocol."""

import os
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import torch

from ...api.validation import SplitSH
from ...coverage import (
    BASELINE_3DGS_COVERAGE,
    normalize_tile_coverage_mode,
    resolve_tile_coverage_mode_id,
)
from ...methods.results import BinningState, ForwardResult, RenderStageResult
from ...api.execution_options import (
    active_execution_options, get_active_compute_depth, get_active_depth_mode, get_compute_depth, set_compute_depth,
)
from . import appearance, geometry, tiles
from .runtime import active_arch, bind_target, launch, launch_batch, resolve_target, ti  # noqa: F401
from .shared_storage import (
    ResidentFrame, SavedRead, _resident, available_pool, declare_points, point_domain_for, shared_rest_gradient,
)
from .tile_workspace import (
    bin_native_arrays, current_tile_sort_workspace, shared_bins_available, shared_native_bins,
)
from .vulkan_buffers import (
    DeviceCountBins, DeviceOutputs, ResidentBins, ResidentRenderResult, VulkanRasterCheckpoint,
    io_mode, publish, use_device_outputs,
)

BACKEND_CAPABILITIES = frozenset(
    {"typed_forward", "typed_backward", "mark_visible", "generated_3dgs"}
)


_cuda_defer_counts = ContextVar("forge_cuda_defer_counts", default=False)


@contextmanager
def forward_scope(plan, inputs):
    """Retain private values only for the unchanged standard stage protocol."""
    token_scope = _cuda_defer_counts.set(False)
    try:
        expected = (preprocess_stage, _build_binning_state, feature_stage, render_stage, build_state_stage,
                    rasterize_gaussians_backward_typed)
        actual = tuple(getattr(plan.stages, name) for name in
                       ("preprocess", "binning", "features", "render", "build_state", "backward"))
        if (active_arch() == ti.cuda and actual == expected and inputs.means3d.is_cuda
                and not inputs.colors.numel() and inputs.degree > 0
                and torch.cuda.current_stream(inputs.means3d.device).cuda_stream == 0
                and current_tile_sort_workspace() is None
                and get_active_binning_sort_mode() in ("warp_radix", "auto")
                and os.getenv("GSWARP_FORGE_DEFER_COUNTS", "1") == "1"):
            _cuda_defer_counts.set(True)
            yield None
            return
        hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
        enabled = (os.getenv("GSWARP_FORGE_RESIDENT_FRAME", "1") == "1" and inputs.means3d.is_cuda
                   and not torch.is_inference_mode_enabled()
                   and active_arch() == ti.vulkan and actual == expected and hooks is not None
                   and _uses_shared_bins(inputs.means3d, current_tile_sort_workspace(), get_active_binning_sort_mode())
                   and shared_bins_available())
        if enabled:
            names = ("background", "means3d", "colors", "opacities", "scales", "rotations",
                     "cov3d_precomp", "viewmatrix", "projmatrix", "campos")
            sh = inputs.sh if isinstance(inputs.sh, SplitSH) else (inputs.sh,)
            enabled = not any(t.is_inference() for t in (*[getattr(inputs, n) for n in names], *sh))
        if enabled:
            try:
                enabled = hooks(True) is None
            except TypeError:
                enabled = False
        if not enabled:
            yield None
            return
        domain = point_domain_for(inputs.sh.rest) if isinstance(inputs.sh, SplitSH) else None
        frame = ResidentFrame(inputs.means3d.device, point_domain=domain, point_count=len(inputs.means3d))
        try:
            with frame.activate():
                declare_points(inputs.means3d, inputs.colors, inputs.opacities, inputs.scales,
                               inputs.rotations, inputs.cov3d_precomp, inputs.sh)
                if os.getenv("GSWARP_FORGE_PREFETCH_STATIC", "1") == "1":
                    later_reads = (inputs.background,) if inputs.colors.numel() else (inputs.campos, inputs.background)
                    frame.prepare_reads((tensor, ti.f32, tuple(tensor.shape)) for tensor in later_reads)
                yield frame
        except BaseException:
            frame.close()
            raise

    finally:
        _cuda_defer_counts.reset(token_scope)


@dataclass
class ProjectionBuffers:
    cov: torch.Tensor
    radii: torch.Tensor
    proj_2d: torch.Tensor
    conic_2d: torch.Tensor
    conic_2d_inv: torch.Tensor
    depth: torch.Tensor
    rect: torch.Tensor
    counts: torch.Tensor | None

    def public_outputs(self):
        return self.radii, self.proj_2d, self.conic_2d, self.conic_2d_inv


def _observable(name, *, backward=False):
    """Access from a replaceable stage transfers authority to the Torch tensor."""
    def owner(p):
        return p.backward_checkpoint if backward else p.tile_checkpoint

    def get(p):
        value = getattr(p.buffers, name)
        checkpoint = owner(p)
        if checkpoint is not None and value is not None:
            if checkpoint.device_lost or value.data_ptr() in checkpoint.storage:
                checkpoint.materialize((value,))
        return value

    def set_value(p, value):
        previous = getattr(p.buffers, name)
        checkpoint = owner(p)
        if checkpoint is not None and previous is not None:
            if backward:
                # An earlier render may still need the tensor this stage replaces.
                checkpoint.materialize((previous,))
            else:
                checkpoint.discard(previous)
        setattr(p.buffers, name, value)

    return property(get, set_value)


@dataclass
class Projected:
    buffers: ProjectionBuffers
    opacity: torch.Tensor
    coverage_mode: int
    tiled: bool = True
    raw_rgb: torch.Tensor | None = None
    features: torch.Tensor | None = None
    tile_checkpoint: VulkanRasterCheckpoint | None = None
    rgb_mask: torch.Tensor | None = None
    sh_read: SavedRead | None = None

    @property
    def backward_checkpoint(self):
        return self.tile_checkpoint.parent if self.tile_checkpoint is not None else None

    cov = _observable("cov", backward=True)
    depth = _observable("depth", backward=True)
    radii = _observable("radii")
    proj_2d = _observable("proj_2d")
    conic_2d = _observable("conic_2d")
    conic_2d_inv = _observable("conic_2d_inv")
    rect = _observable("rect")
    @property
    def counts(self):
        if self.tiled and self.buffers.counts is None:
            _, _, counts = _prepare_coverage(self, self.rect)
            self.buffers.counts = counts.int()
        return self.buffers.counts

    @counts.setter
    def counts(self, value):
        self.buffers.counts = value


@dataclass
class GlobalDepthOrder:
    """One sorted ID per nonempty footprint and the original per-point bounds."""

    bounds: torch.Tensor
    point_list: torch.Tensor

    @property
    def num_rendered(self):
        return self.point_list.numel()


class ForwardState(NamedTuple):
    """Observable Torch values and the optional per-view native checkpoint."""

    cov: torch.Tensor | None
    proj_2d: torch.Tensor
    conic_2d: torch.Tensor
    conic_2d_inv: torch.Tensor
    depth: torch.Tensor | None
    features: torch.Tensor
    raw_rgb: torch.Tensor | None
    raster_regions: torch.Tensor | None
    point_list: torch.Tensor | None
    last: torch.Tensor | None
    transmittance: torch.Tensor | None
    device_checkpoint: VulkanRasterCheckpoint | ResidentFrame | None = None
    rgb_mask: torch.Tensor | None = None
    sh_read: SavedRead | None = None


def save_autograd_state(ctx, state):
    if state is None:
        return (), False
    if state.device_checkpoint is not None:
        ctx.device_checkpoint = state.device_checkpoint
        state = state._replace(device_checkpoint=None)
    if state.sh_read is not None:
        ctx.sh_read = state.sh_read
        state = state._replace(sh_read=None)
    return state, False


@contextmanager
def backward_state(ctx, saved, has_points, replay):
    state = ForwardState(*saved) if saved else None
    checkpoint = getattr(ctx, "device_checkpoint", None)
    if checkpoint is not None:
        state = state._replace(device_checkpoint=checkpoint)
    if hasattr(ctx, "sh_read"):
        state = state._replace(sh_read=ctx.sh_read)
    yield state
    if checkpoint is not None and not torch._C._autograd._get_current_graph_task_keep_graph():
        ctx.device_checkpoint = None


def get_active_binning_sort_mode():
    options = active_execution_options.get()
    return get_binning_sort_mode() if options is None else options.binning_sort_mode


def get_active_tile_coverage_mode():
    options = active_execution_options.get()
    return get_tile_coverage_mode() if options is None else options.tile_coverage_mode


def empty_forward_stage(inputs):
    m = inputs.means3d
    h, w = inputs.image_height, inputs.image_width
    return ForwardResult(
        0,
        inputs.background.view(3, 1, 1).expand(3, h, w).clone(),
        m.new_zeros((1, h, w)),
        m.new_zeros((1, h, w)),
        m.new_empty(0, dtype=torch.int32),
        m.new_empty((0, 2)),
        m.new_empty((0, 3)),
        m.new_empty((0, 3)),
        None,
    )


def mark_visible(positions, view, proj):
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if view.device != positions.device or view.shape != (4, 4):
        raise ValueError("viewmatrix must have shape (4,4) on the positions device")
    mask = positions.new_empty(positions.shape[0], dtype=torch.int32)
    if mask.numel():
        launch(geometry.visibility, positions, view, mask, outputs=("out",))
    return mask.bool()


def preprocess_stage(inputs, *, candidates=None, variance=0.0, consume_projection=None):
    if inputs.prefiltered:
        raise NotImplementedError("prefiltered=True is unsupported")
    m = inputs.means3d
    n = m.shape[0]
    cov = inputs.cov3d_precomp
    from_scales = cov.numel() == 0
    count_tiles = get_active_binning_sort_mode() != "global_depth"
    if from_scales:
        cov = m.new_empty((n, 6))
    buffers = ProjectionBuffers(
        cov,
        m.new_empty(n, dtype=torch.int32),
        m.new_empty((n, 2)),
        m.new_empty((n, 3)),
        m.new_empty((n, 3)),
        m.new_empty(n),
        m.new_empty((n, 4), dtype=torch.int32),
        None,
    )
    p = Projected(
        buffers,
        inputs.opacities.reshape(-1),
        resolve_tile_coverage_mode_id(get_active_tile_coverage_mode(), BASELINE_3DGS_COVERAGE),
        tiled=count_tiles,
    )
    declare_points(buffers.cov, buffers.radii, buffers.proj_2d, buffers.conic_2d,
                   buffers.conic_2d_inv, buffers.depth, buffers.rect)
    if not from_scales and candidates is None:
        candidates = (torch.empty_like(buffers.radii), m.new_empty((n, 3)), torch.empty_like(buffers.depth))
        declare_points(candidates)
        launch(
            geometry.project_candidates,
            m,
            cov,
            m,
            inputs.scale_modifier,
            inputs.viewmatrix,
            inputs.projmatrix,
            inputs.image_width,
            inputs.image_height,
            inputs.tan_fovx,
            inputs.tan_fovy,
            "covariance",
            *candidates, outputs=("mask", "ndc", "depth"),
        )
    workspace = current_tile_sort_workspace()
    keep_projection = (workspace is not None and workspace.device_count
                       and get_active_binning_sort_mode() in ("warp_radix", "auto"))
    outputs = (
        (("cov",) if from_scales else ()) + ("xy", "inverse", "footprint", "z", "radii", "rect")
    )
    projection_args = (
        m,
        cov,
        inputs.scales if from_scales else m,
        inputs.rotations if from_scales else m.new_empty((0, 4)),
        inputs.scale_modifier,
        from_scales,
        candidates is not None,
        *(candidates if candidates is not None else (buffers.radii[:1], m, buffers.depth[:1])),
        p.opacity,
        inputs.viewmatrix,
        inputs.projmatrix,
        inputs.image_width,
        inputs.image_height,
        inputs.tan_fovx,
        inputs.tan_fovy,
        variance,
        buffers.proj_2d,
        buffers.conic_2d,
        buffers.conic_2d_inv,
        buffers.depth,
        buffers.radii,
        buffers.rect,
    )
    if consume_projection is None:
        p.tile_checkpoint = publish(geometry.project, *projection_args, outputs=outputs,
                                    retain=outputs if keep_projection else ())
    else:
        capture = ("rect", "xy", "inverse", "opacity", "z"), lambda arrays: consume_projection(p, arrays)
        launch_batch(((geometry.project, projection_args, outputs, ()),), consume=capture)
    if p.tile_checkpoint is not None:
        # Backward outlives binning and must not pin tile bounds or counts.
        p.tile_checkpoint.retain_for_backward((buffers.cov, buffers.depth))
    return p


def feature_stage(inputs, p):
    if inputs.colors.numel():
        p.features = inputs.colors
    else:
        m = inputs.means3d
        split = isinstance(inputs.sh, SplitSH)
        source = inputs.sh.rest if split else inputs.sh
        coefficients = source.reshape(len(m), -1, 3)
        args = (m, inputs.campos)
        if split:
            args += (inputs.sh.dc.reshape(len(m), 3),)
        args += (coefficients, min(16, (inputs.degree + 1) ** 2))
        saved_read = None
        if m.is_cuda and active_arch() == ti.vulkan and inputs.degree > 0 and m.requires_grad:
            p.sh_read = SavedRead.for_tensor(source)
            if p.sh_read is not None:
                saved_read = (coefficients, p.sh_read)
        if m.is_cuda and (os.environ.get("GSWARP_FORGE_PACK_RGB_MASK") == "1" or _resident.get() is not None):
            p.features = torch.empty_like(m, memory_format=torch.contiguous_format)
            p.rgb_mask = m.new_empty(len(m), dtype=torch.uint8)
            declare_points(p.features, p.rgb_mask)
            kernel = appearance.evaluate_split_masked if split else appearance.evaluate_masked
            launch(kernel, *args, p.features, p.rgb_mask, outputs=("features", "masks"), saved_read=saved_read)
        else:
            p.raw_rgb = torch.empty_like(m, memory_format=torch.contiguous_format)
            declare_points(p.raw_rgb)
            kernel = appearance.evaluate_split if split else appearance.evaluate
            launch(kernel, *args, p.raw_rgb, outputs=("raw",), saved_read=saved_read)
            p.features = p.raw_rgb.clamp_min(0)
    return p.features


preprocess_stage.accepts_split_sh = True
feature_stage.accepts_split_sh = True


def _uses_shared_bins(points, workspace, sort):
    return (workspace is None and points.is_cuda and len(points) >= 65536
            and sort in ("warp_radix", "auto") and active_arch() == ti.vulkan)


def _build_binning_state(p, height, width):
    nx, ny = (width + 15) // 16, (height + 15) // 16
    sort = get_active_binning_sort_mode()
    if sort == "global_depth":
        # One entry per eligible Gaussian. Stable depth ties retain input order.
        bounds = p.rect
        visible = ((bounds[:, 2] > bounds[:, 0]) & (bounds[:, 3] > bounds[:, 1])).nonzero().flatten()
        order = p.depth.view(torch.int32)[visible].argsort(stable=True)
        return GlobalDepthOrder(bounds, visible[order].int())
    workspace = current_tile_sort_workspace()
    if isinstance(p, Projected) and p.buffers.counts is None and _uses_shared_bins(p.opacity, workspace, sort):
        result = shared_native_bins(p, nx, ny)
        if result is not None:
            return BinningState(nx, ny, *result)
    if workspace is not None and workspace.device_count and sort in ("warp_radix", "auto"):
        if p.opacity.is_cuda and len(p.rect) and torch.cuda.current_stream(p.opacity.device).cuda_stream == 0:
            # Using the same capacity for records and pairs makes emit_prefix's
            # overflow guard reject incomplete coverage before indexing records.
            rect = p.rect
            record_ends, records, counts = _prepare_coverage(p, rect, workspace.capacity)
            _, ends = _pair_prefix(p, counts, False)
            result = workspace.sort_cuda_prefix(p, ends, record_ends, records, nx, ny)
            if result is not None:
                return BinningState(nx, ny, *result)
            return _build_known_size_bins(p, nx, ny, sort)
        checkpoint = VulkanRasterCheckpoint.for_device(p.opacity.device)
        if checkpoint is not None and isinstance(p, Projected) and len(p.buffers.radii):
            return workspace.sort_device_counts(
                p, nx, ny, checkpoint, lambda: _build_known_size_bins(p, nx, ny, sort)
            )
    return _build_known_size_bins(p, nx, ny, sort)


def _project_and_bin(inputs):
    """Hand the five projected binning inputs to the native scan before releasing their leases."""
    width, height = inputs.image_width, inputs.image_height
    sort = get_active_binning_sort_mode()
    if _uses_shared_bins(inputs.means3d, current_tile_sort_workspace(), sort) and shared_bins_available():
        nx, ny = (width + 15) // 16, (height + 15) // 16
        result = None

        def consume(projected, arrays):
            nonlocal result
            defer = (_resident.get() is not None and not inputs.colors.numel() and inputs.degree > 0
                     and os.getenv("GSWARP_FORGE_DEFER_COUNTS", "1") == "1"
                     and hasattr(ti.interop, "readback_batch"))
            result = bin_native_arrays(projected, nx, ny, arrays, defer=defer)

        projected = preprocess_stage(inputs, consume_projection=consume)
        if callable(result):
            def fallback():
                with _resident.get().torch_fallback():
                    return _build_known_size_bins(projected, nx, ny, sort)
            bins = _DeferredBins(nx, ny, result, fallback)
        elif result is not None:
            bins = BinningState(nx, ny, *result)
        else:
            frame = _resident.get()
            with frame.torch_fallback() if frame is not None else nullcontext():
                bins = _build_known_size_bins(projected, nx, ny, sort)
        return projected, bins
    projected = preprocess_stage(inputs)
    if _cuda_defer_counts.get():
        return projected, _build_known_size_bins(projected, (width + 15) // 16, (height + 15) // 16, sort, defer=True)
    return projected, _build_binning_state(projected, height, width)


PROJECT_AND_BIN = preprocess_stage, _build_binning_state, _project_and_bin


class _DeferredBins:
    """Resolve the scan snapshot after independent feature work is submitted."""

    def __init__(self, nx, ny, finish, fallback):
        self.grid_x, self.grid_y = nx, ny
        self._finish, self._fallback, self._bins = finish, fallback, None

    def resolve(self):
        if self._bins is None:
            result = self._finish()
            if isinstance(result, BinningState):
                self._bins = result
            elif result is not None:
                self._bins = BinningState(self.grid_x, self.grid_y, *result)
            else:
                self._bins = self._fallback()
            self._finish = self._fallback = None
        return self._bins

    @property
    def num_rendered(self):
        return self.resolve().num_rendered

    @property
    def ranges(self):
        return self.resolve().ranges

    @property
    def point_list(self):
        return self.resolve().point_list


def _prepare_coverage(p, rect, capacity=None):
    sizes = rect.new_empty(len(rect), dtype=torch.int64)
    if not len(rect):
        return sizes, rect.new_empty((1, 2)), sizes
    declare_points(sizes)
    launch(tiles.record_sizes, rect, p.coverage_mode, sizes, outputs=("sizes",))
    record_ends = sizes.cumsum(0)
    declare_points(record_ends)
    if capacity is None:
        capacity = int(record_ends[-1])
    records = _count_coverage(p, rect, record_ends, sizes, capacity)
    return record_ends, records, sizes


def _count_coverage(p, rect, record_ends, counts, capacity):
    if capacity > 2**31 - 1:
        raise OverflowError("tile coverage record count exceeds int32 indexing")
    records = rect.new_empty((max(1, capacity), 2))
    declared = p.buffers.counts if isinstance(p, Projected) else p.counts
    launch(tiles.build_coverage, rect, p.proj_2d, p.conic_2d, p.opacity, p.coverage_mode,
           record_ends, records, counts, declared if declared is not None else record_ends, declared is not None,
           outputs=("records", "counts"))
    return records


def _pair_prefix(p, counts, ordered):
    order = p.radii
    if ordered and counts.device.type == "cpu":
        permutation = p.depth.view(torch.int32).argsort(stable=True)
        order, counts = permutation.int(), counts.index_select(0, permutation)
    elif ordered:
        depth_keys = torch.empty_like(order)
        payload = torch.empty_like(counts)
        launch(tiles.depth_payload, p.depth, counts, depth_keys, payload, outputs=("depths", "payload"))
        order, counts = torch.empty_like(order), torch.empty_like(counts)
        launch(tiles.unpack_payload, payload, depth_keys.argsort(stable=True), order, counts, outputs=("points_out", "counts_out"))
    ends = counts.cumsum(0, dtype=torch.int64)
    declare_points(order, counts, ends)
    return order, ends


def _build_known_size_bins(p, nx, ny, sort, *, defer=False):
    ordered = sort == "warp_depth_stable_tile"
    rect = p.rect
    # Try bounded scratch first on CUDA. The kernel reports record demand safely
    # on overflow. Read it alongside the pair extent before touching the list.
    capacity = min(2 * len(rect), 1 << 20) if rect.is_cuda and len(rect) else None
    record_ends, records, counts = _prepare_coverage(p, rect, capacity)
    order, ends = _pair_prefix(p, counts, ordered)
    if defer and capacity is not None:
        from .count_readback import CountSnapshot

        snapshot = CountSnapshot(torch.stack((record_ends[-1], ends[-1])))

        def finish():
            return _finish_known_size_bins(p, nx, ny, sort, capacity, record_ends, records,
                                           counts, order, ends, snapshot.wait())
        return _DeferredBins(nx, ny, finish, None)
    return _finish_known_size_bins(p, nx, ny, sort, capacity, record_ends, records, counts, order, ends)


def _finish_known_size_bins(p, nx, ny, sort, capacity, record_ends, records, counts, order, ends, totals=None):
    rect = p.rect
    ordered = sort == "warp_depth_stable_tile"
    if capacity is not None:
        required, count = totals if totals is not None else torch.stack((record_ends[-1], ends[-1])).tolist()
        if required > capacity:
            records = _count_coverage(p, rect, record_ends, counts, required)
            order, ends = _pair_prefix(p, counts, ordered)
            count = int(ends[-1])
    else:
        count = int(ends[-1]) if len(ends) else 0
    if count > 2**31 - 1:
        raise OverflowError("tile pair count exceeds int32 indexing or supplied counts disagree with coverage")
    ids = rect.new_empty(count)
    ranges = rect.new_zeros((nx * ny, 2))
    if count:
        packed = sort == "warp_radix" or sort == "auto"
        emit_args = (
            rect,
            ends,
            p.depth,
            record_ends,
            records,
            p.coverage_mode,
            nx,
            order,
            ordered,
        )
        workspace = current_tile_sort_workspace()
        checkpoint = VulkanRasterCheckpoint.for_device(ids.device) if workspace is not None else None
        sorted_on_device = workspace is not None and workspace.sort(
            emit_args, ids, ranges, packed=not ordered, checkpoint=checkpoint,
        )
        if not sorted_on_device and tiles.use_native_tile_sort(count, packed=not ordered, torch_mode=sort == "torch"):
            if workspace is None:
                checkpoint = VulkanRasterCheckpoint.for_device(ids.device)
            tiles.native_tile_sort(emit_args, ids, ranges, packed=not ordered, checkpoint=checkpoint)
            sorted_on_device = True
        if sorted_on_device:
            if checkpoint is not None:
                return ResidentBins(nx, ny, ids, ranges, count, checkpoint)
            return BinningState(nx, ny, ids, ranges, count)
        keys = ids.new_empty(count) if ordered else ends.new_empty(count)
        launch(tiles.emit, *emit_args, packed, keys, ids, outputs=("keys", "ids"))
        if ordered and ids.device.type == "cpu":
            ids = tiles.host_ordered_ids(keys, ids, ranges)
            return BinningState(nx, ny, ids, ranges, count)
        if not (ordered or packed):
            launch(tiles.pack_keys, keys, ids, p.depth, outputs=("keys",), preserve=("keys",))
        keys, permutation = keys.sort(stable=True)
        sorted_ids = torch.empty_like(ids)
        launch(tiles.ranges, keys, not ordered, ranges, ids, permutation, sorted_ids,
               outputs=("ranges_out", "sorted_ids"), preserve=("ranges_out",))
        ids = sorted_ids
    return BinningState(nx, ny, ids, ranges, count)


def render_stage(inputs, p, bins, features, aux=()):
    m = inputs.means3d
    h, w = inputs.image_height, inputs.image_width
    color, depth, alpha = m.new_empty((3, h, w)), m.new_empty((1, h, w)), m.new_empty((1, h, w))
    last = m.new_empty((h, w), dtype=torch.int32)
    transmittance = torch.empty_like(alpha)
    bounded = isinstance(bins, DeviceCountBins)
    if bounded and bins.replacement is not None:
        return render_stage(inputs, p, bins.replacement, features, aux)
    if bounded or bins.num_rendered:
        if isinstance(bins, GlobalDepthOrder):
            render, _ = tiles.pixel_kernels(p.coverage_mode)
            ranges, ids = bins.bounds, bins.point_list
        else:
            ranges, ids = bins.kernel_args if isinstance(bins, ResidentBins) else (bins.ranges, bins.point_list)
            # The bounded Vulkan path observes its count with the image after rendering.
            pair_count = None if bounded else bins.num_rendered
            render, _ = tiles.raster_kernels(
                (ranges.shape[0], len(m), pair_count), with_depth=get_active_compute_depth()
            )
        checkpoint = VulkanRasterCheckpoint.for_device(m.device)
        projection = p.tile_checkpoint if isinstance(p, Projected) else None
        resident = checkpoint is not None and projection is not None
        geometry_args = p.buffers if resident else p
        depth_mode = get_active_depth_mode()
        opacity = inputs.opacities.reshape(-1)
        point_depth = geometry_args.depth if depth_mode else opacity
        args = (
            ranges,
            ids,
            geometry_args.proj_2d,
            geometry_args.conic_2d,
            opacity,
            features,
            point_depth,
            inputs.background,
            depth_mode,
            color,
            depth,
            alpha,
            last,
            transmittance,
            aux[0].shape[0] if aux else 0,
            bool(aux and aux[0].numel()),
            aux[0].reshape(-1) if aux and aux[0].numel() else ids,
            aux[1].reshape(-1) if aux and aux[0].numel() else point_depth,
            aux[2].reshape(-1) if aux and aux[0].numel() else point_depth,
        )
        outputs = ("color", "depth", "alpha", "last", "transmittance")
        if checkpoint is not None:
            if isinstance(bins, ResidentBins):
                checkpoint.parent = bins.checkpoint
            checkpoint.projection = projection
            checkpoint.launch(render, args, outputs)
            observed = (color, depth, alpha, bins.total) if bounded else (color, depth, alpha)
            if resident:
                observed += p.buffers.public_outputs()
            checkpoint.materialize(observed)
            if resident:
                for tensor in p.buffers.public_outputs():
                    projection.discard(tensor)
                checkpoint.projection = p.backward_checkpoint
                checkpoint.projection_args = p.buffers.cov, p.buffers.depth
            if bounded:
                replacement = bins.resolve(observed=True)
                if replacement is not None:
                    checkpoint.close()
                    return render_stage(inputs, p, replacement, features, aux)
            checkpoint.raster_args = ranges, ids, last, transmittance
            return ResidentRenderResult(color, depth, alpha, aux, checkpoint)
        if bounded:
            replacement = bins.resolve()
            if replacement is not None:
                return render_stage(inputs, p, replacement, features, aux)
        if isinstance(bins, ResidentBins):
            bins.checkpoint.materialize(bins.kernel_args)
        flow = ("contributors", "weights", "offsets") if aux and aux[0].numel() else ()
        publish(render, *args, outputs=outputs, preserve=flow)
    else:
        color.copy_(inputs.background.reshape(3, 1, 1))
        depth.zero_()
        alpha.zero_()
        last.zero_()
        transmittance.fill_(1)
    return RenderStageResult(color, depth, alpha, last, backward_interop=transmittance, aux=aux)


render_stage.accepts_split_sh = True


def build_state_stage(projected, bins, rendered):
    checkpoint = rendered.checkpoint if isinstance(rendered, ResidentRenderResult) else None
    if checkpoint is None:
        regions = bins.bounds if isinstance(bins, GlobalDepthOrder) else bins.ranges
        raster = regions, bins.point_list, rendered.n_contrib, rendered.backward_interop
    else:
        raster = (None,) * 4
    private = checkpoint.projection.storage if checkpoint is not None and checkpoint.projection else {}
    cov, depth = checkpoint.projection_args if private else (projected.cov, projected.depth)
    return ForwardState(
        None if cov.data_ptr() in private else cov,
        projected.proj_2d,
        projected.conic_2d,
        projected.conic_2d_inv,
        None if depth.data_ptr() in private else depth,
        projected.features,
        projected.raw_rgb,
        *raster,
        checkpoint,
        getattr(projected, "rgb_mask", None),
        getattr(projected, "sh_read", None),
    )


class _GradientPlan(NamedTuple):
    inputs: tuple
    results: tuple
    covariance: bool
    sh_direction: bool
    appearance: bool
    precomputed_rgb: bool
    projection_writes: tuple
    covariance_writes: tuple
    appearance_writes: tuple


def _write_names(*slots):
    return tuple(name for name, enabled in slots if enabled)


@lru_cache(maxsize=256)
def _gradient_plan(mask, has_sh, has_colors, has_scales, has_cov, directional_sh):
    # Only structural choices are cached. Point counts, tensors, cameras and
    # device resources belong to the live forward, including after densification.
    position, screen, sh, color, op, scale, rotation, covariance = mask
    need_cov = (covariance and has_cov) or ((scale or rotation) and has_scales)
    sh_direction = position and has_sh and directional_sh
    return _GradientPlan(
        mask, (screen, color, op, position, covariance, sh, scale, rotation),
        need_cov, sh_direction, has_sh and (sh or sh_direction), color and has_colors,
        _write_names(("proxy", screen), ("g_mean", position), ("g_cov", need_cov)),
        _write_names(("gs", scale), ("gq", rotation)) if has_scales else (),
        _write_names(("g_sh", sh), ("g_mean", sh_direction)),
    )


def prepare_input_grads(mask, sh, colors, scales, cov, degree):
    return _gradient_plan(mask, isinstance(sh, SplitSH) or bool(sh.numel()), bool(colors.numel()), bool(scales.numel()),
                          bool(cov.numel()), degree > 0)


def rasterize_gaussians_backward_typed(
    bg,
    means,
    radii,
    colors,
    opacity,
    scales,
    rotations,
    modifier,
    cov,
    view,
    proj,
    tanx,
    tany,
    gc,
    gz,
    ga,
    gxy,
    gconic,
    gfoot,
    sh,
    degree,
    camera,
    _geom,
    pair_count,
    _bins,
    _img,
    alpha,
    *,
    forward_state,
    flow_grad=False,
    input_grads=None,
):
    plan = input_grads
    if not isinstance(plan, _GradientPlan):
        mask = (True,) * 8 if plan is None else tuple(plan)
        plan = prepare_input_grads(mask, sh, colors, scales, cov, degree)
    position, screen, sh_grad, _, op, scale, rotation, _ = plan.inputs
    n = len(means)
    leaves = (means, colors, opacity, means, cov, sh, scales, rotations)

    def zeros(t):
        if isinstance(t, SplitSH):
            return SplitSH(zeros(t.dc), zeros(t.rest))
        return torch.zeros_like(t, memory_format=torch.contiguous_format)

    def empty(t):
        return torch.empty_like(t, memory_format=torch.contiguous_format)

    with_depth = get_active_compute_depth()
    image_grads = (gc is not None, gz is not None and with_depth, ga is not None)
    need_cov = plan.covariance
    geometry_grad = position or need_cov
    metadata = (gxy is not None, gconic is not None, gfoot is not None)
    use_sh = plan.appearance and gc is not None
    color_grad = gc is not None and plan.precomputed_rgb
    use_raster = any(image_grads) and (geometry_grad or screen or op or use_sh or color_grad)
    if not n or not (use_raster or (geometry_grad and any(metadata))):
        return tuple(zeros(t) if need else None for t, need in zip(leaves, plan.results))

    p = forward_state
    checkpoint = p.device_checkpoint
    point_bindings = checkpoint.point_bindings if isinstance(checkpoint, ResidentFrame) else None
    cov3d = p.cov if p.cov is not None else checkpoint.projection_args[0]
    point_depth = p.depth if p.depth is not None else checkpoint.projection_args[1]
    ranges, ids, last, transmittance = (checkpoint.raster_args if checkpoint is not None else
                                        (p.raster_regions, p.point_list, p.last, p.transmittance))
    use_raster = bool(use_raster and ids.numel())
    shared = means.is_cuda and active_arch() == ti.vulkan
    pool = (available_pool(ti.lang.impl.runtime_generation(), means.device)
            if shared and (checkpoint is None or isinstance(checkpoint, ResidentFrame)) else None)
    with ExitStack() as temporaries:
        def temporary(dtype, element_bytes, *, zero=False, slot=None):
            return temporaries.enter_context(pool.temporary(
                dtype, (n,), element_bytes, zero=zero, slot=slot, point_bindings=point_bindings))

        allocate = empty if shared and use_raster else zeros
        gopacity = allocate(opacity) if use_raster or op else None
        rgb_grad = (temporary(ti.math.vec3, 12, zero=True) if pool is not None and use_raster and not colors.numel()
                    else allocate(p.features) if use_raster or plan.precomputed_rgb else None)
        depth_adjoint = image_grads[1] and use_raster
        opacity_vector = opacity.reshape(-1)
        if pool is not None:
            # After backward retires, evaluation can reuse either vec2 owner.
            # Other gradient layouts keep their private allocation slots.
            center_grad = temporary(ti.math.vec2, 8, zero=True, slot=0)
            conic_grad = temporary(ti.math.vec3, 12, zero=True)
            depth_grad = temporary(ti.f32, 4, zero=True) if depth_adjoint else opacity_vector
        else:
            scratch_size = (6 if depth_adjoint else 5) * n
            scratch = means.new_empty(scratch_size) if shared else means.new_zeros(scratch_size)
            center_grad = scratch[:2 * n].view(n, 2)
            conic_grad = scratch[2 * n:5 * n].view(n, 3)
            # Inactive DSL slots borrow an existing scalar array instead of staging a dummy.
            depth_grad = scratch[5 * n:] if depth_adjoint else opacity_vector
        workload = ranges.shape[0], n, pair_count
        commands = []
        zeroed = [t for t in (center_grad, conic_grad) if isinstance(t, torch.Tensor)]
        if depth_adjoint and isinstance(depth_grad, torch.Tensor):
            zeroed.append(depth_grad)
        if use_raster:
            zeroed.extend(t for t in (gopacity, rgb_grad) if isinstance(t, torch.Tensor))
            if get_active_binning_sort_mode() == "global_depth":
                mode = resolve_tile_coverage_mode_id(get_active_tile_coverage_mode(), BASELINE_3DGS_COVERAGE)
                backward = tiles.pixel_adjoint(mode, image_grads)
            else:
                _, backward = tiles.raster_kernels(
                    workload, backward_only=True, with_depth=with_depth, image_grads=image_grads,
                )
            # Inactive reads compile away. Reuse an already bound argument of the
            # same ndarray type so Vulkan never stages a fabricated gradient.
            args = (
                ranges, ids, p.proj_2d, p.conic_2d, opacity_vector, p.features,
                point_depth if depth_adjoint else opacity_vector, bg,
                get_active_depth_mode(), transmittance, last,
                gc if image_grads[0] else transmittance,
                gz if image_grads[1] else transmittance,
                ga if image_grads[2] else transmittance,
                center_grad, conic_grad, gopacity.reshape(-1), rgb_grad, depth_grad,
            )
            accumulators = ("g_xy", "g_conic", "g_opacity", "g_rgb") + (("g_z",) if depth_adjoint else ())
            commands.append((backward, args, accumulators, accumulators))

        # An unused specialization slot borrows a compatible binding and never writes to it.
        proxy = empty(means) if screen else means
        gmean = empty(means) if position else means
        gs = empty(scales) if scale else scales
        gr = empty(rotations) if rotation else rotations
        geometry_mode = os.getenv("GSWARP_FORGE_GEOMETRY_FUSED", "auto")
        # The fused math is portable. Admission follows measured phase costs:
        # Vulkan keeps the independent path while screen gradients are needed
        # for densification; CUDA also benefits in that phase. CPU stays eager
        # until its performance has been qualified separately.
        geometry_default = active_arch() == ti.cuda or (active_arch() == ti.vulkan and not screen)
        fused_geometry = (bool(plan.covariance_writes) and not cov.numel()
                          and (geometry_mode == "1" or (geometry_mode == "auto" and geometry_default)))
        gcov = (cov3d if fused_geometry else
                temporary(geometry.vec6, 24) if pool is not None and need_cov and not cov.numel()
                else empty(cov3d) if need_cov else cov3d)
        if geometry_grad or screen:
            h, w = alpha.shape[1:]
            args = (
                means, cov3d, view, proj, tanx, tany, w / (2 * tanx), h / (2 * tany), radii,
                p.conic_2d_inv, center_grad, gxy if metadata[0] else center_grad, depth_grad,
                conic_grad, gconic if metadata[1] else conic_grad, gfoot if metadata[2] else conic_grad,
                int(flow_grad),
            )
            if fused_geometry:
                adjoint = geometry.fused_projection_adjoint(
                    *metadata, screen, position, scale, rotation, depth_adjoint)
                args += (scales, rotations, modifier, proxy, gmean, gs, gr)
                writes = tuple(name for name in plan.projection_writes if name != "g_cov")
                writes += plan.covariance_writes
            else:
                adjoint = geometry.projection_adjoint(*metadata, screen, position, need_cov, depth_adjoint)
                args += (proxy, gmean, gcov)
                writes = plan.projection_writes
            commands.append((adjoint, args, writes, ()))

        if plan.covariance_writes and not fused_geometry:
            commands.append((geometry.covariance_adjoint(scale, rotation),
                             (scales, rotations, modifier, gcov, gs, gr), plan.covariance_writes, ()))

        saved_read = None
        gsh = None
        if use_sh and use_raster:
            active_sh = min(16, (degree + 1) ** 2)
            sparse_sh = (not with_depth and get_active_binning_sort_mode() != "global_depth"
                         and tiles.prefer_sparse_sh(workload))
            split = isinstance(sh, SplitSH)
            coefficients = (sh.rest if split else sh).reshape(n, -1, 3)
            width = coefficients.shape[1] + int(split)
            clear_sh = sh_grad and (sparse_sh or width != active_sh)
            allocate_sh = zeros if clear_sh and not shared else empty
            if sh_grad:
                if split:
                    rest_grad = shared_rest_gradient(sh.rest) if shared and (checkpoint is None or isinstance(checkpoint, ResidentFrame)) else None
                    gsh = SplitSH(allocate_sh(sh.dc), rest_grad if rest_grad is not None else allocate_sh(sh.rest))
                else:
                    gsh = allocate_sh(sh)
                if clear_sh:
                    zeroed.extend(gsh if split else (gsh,))
            packed = p.rgb_mask is not None
            sh_position = plan.sh_direction
            if sh_position and p.sh_read is not None and p.sh_read.matches(sh.rest if split else sh):
                saved_read = (coefficients, p.sh_read)
            dummy = means[:1].reshape(1, 1, 3)
            args = (means, camera, coefficients if sh_position else dummy,
                    active_sh, p.rgb_mask if packed else p.raw_rgb, rgb_grad)
            writes = plan.appearance_writes
            preserve = ("g_sh",) if clear_sh else ()
            if split:
                adjoint = appearance.split_backward_kernel(packed, sparse_sh, sh_grad, sh_position)
                args += (gsh.dc.reshape(n, 3) if sh_grad else means,
                         gsh.rest if sh_grad else dummy, gmean)
                if sh_grad:
                    writes += ("g_dc",)
                if clear_sh:
                    preserve += ("g_dc",)
            else:
                adjoint = appearance.backward_kernel(packed, sparse_sh, sh_grad, sh_position)
                args += (gsh.reshape_as(coefficients) if sh_grad else dummy, gmean)
            commands.append((adjoint, args, writes, preserve))
        elif sh_grad:
            gsh = zeros(sh)
        values = (proxy, rgb_grad if colors.numel() else colors.detach(), gopacity, gmean,
                  gcov if cov.numel() else cov.detach(), gsh, gs, gr)
        results = tuple(value if need else None for value, need in zip(values, plan.results))
        transfers = tuple(t for value in results if value is not None
                          for t in (value if isinstance(value, SplitSH) else (value,)) if t.numel())
        declare_points(gopacity, rgb_grad, center_grad, conic_grad, depth_grad, proxy, gmean, gcov,
                       gs, gr, gsh, gxy, gconic, gfoot, bindings=point_bindings)
        if isinstance(checkpoint, ResidentFrame):
            batch = ResidentFrame(means.device, parent=checkpoint)
            try:
                with batch.activate():
                    launch_batch(commands, transfers, zeroed=zeroed, saved_read=saved_read)
            finally:
                batch.close()
        elif checkpoint is not None or use_device_outputs(means.device):
            with DeviceOutputs(checkpoint) as batch:
                for command in commands:
                    batch.launch(*command)
                batch.readback(transfers)
        else:
            launch_batch(commands, transfers, zeroed=zeroed, saved_read=saved_read)
        return results


rasterize_gaussians_backward_typed.accepts_split_sh = True
rasterize_gaussians_backward_typed.prepare_input_grads = prepare_input_grads
rasterize_gaussians_backward_typed.accepts_missing_grads = True
rasterize_gaussians_backward_typed.accepts_input_grad_mask = True


def get_backward_mode():
    return "manual"


_sort_mode = "auto"
_coverage_mode = "auto"
_SORT_MODES = {"torch", "warp_radix", "warp_depth_stable_tile", "global_depth", "auto"}


def get_binning_sort_mode():
    return _sort_mode


def get_tile_coverage_mode():
    return _coverage_mode


def _fixed(name, requested, supported):
    if requested not in (None, "auto", supported):
        raise ValueError(f"Forge {name} supports {supported!r}, got {requested!r}")


def set_backward_mode(mode):
    _fixed("backward", mode, get_backward_mode())


def set_binning_sort_mode(mode):
    global _sort_mode
    if mode not in _SORT_MODES:
        raise ValueError(f"Unknown binning sort mode {mode!r}")
    _sort_mode = mode


def set_tile_coverage_mode(mode):
    global _coverage_mode
    _coverage_mode = normalize_tile_coverage_mode(mode)


def validate_execution_modes(backward, sort):
    set_backward_mode(backward)
    if sort is not None and sort not in _SORT_MODES:
        raise ValueError(f"Unknown binning sort mode {sort!r}")


def get_default_parameter_info():
    return {
        "backward_mode": get_backward_mode(),
        "binning_sort_mode": get_binning_sort_mode(),
        "tile_coverage_mode": get_tile_coverage_mode(),
    }


def get_runtime_auto_tuning_config():
    return {"enabled": False, "verbose": False}


def get_runtime_tuning_report(device=None):
    from .runtime import last_transport, ti

    report = {"backend": "forge", **get_default_parameter_info()}
    program = ti.lang.impl.get_runtime().prog
    if program is not None:
        arch = program.config().arch
        raster = "global_pixel" if get_binning_sort_mode() == "global_depth" else tiles.raster_route()
        report.update(active_arch=arch.name, tensor_transport=last_transport(), raster=raster, last_raster_selection=tiles.last_raster_selection())
        if arch == ti.vulkan:
            report["hardware"] = tiles.vulkan_raster_caps()
            report["native_sort_available"] = program.vulkan_radix_sort_available()
            policy = tiles.vulkan_sort_policy(get_binning_sort_mode() == "torch")
            report["sort_policy"] = policy
            report["sort_min_pairs"] = (tiles.native_sort_thresholds(report["hardware"]) if policy == "auto"
                                        else dict.fromkeys(("packed", "ordered"), None if policy == "host" else 1))
            report["output_storage"] = "shared" if last_transport() == "vulkan_shared" else io_mode()
        elif arch == ti.cuda:
            report["hardware"] = dict(program._cuda_device_identity())
    return report


def initialize_runtime_tuning(device=None, verbose=True):
    return get_runtime_tuning_report(device)
