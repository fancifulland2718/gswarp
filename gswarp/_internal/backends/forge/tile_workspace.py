"""Bound the lifetime and capacity of sort plans reused across views."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache, partial
from inspect import signature

import numpy as np
import torch

from . import tiles
from .runtime import _lock, active_arch, launch, ti

_sort_scratch = partial(ti.ndarray, zero_fill=False) if "zero_fill" in signature(ti.ndarray).parameters else ti.ndarray

_current = ContextVar("forge_tile_sort_workspace", default=None)


@ti.kernel
def pad_tile_pairs(
    keys: ti.types.ndarray(ndim=1), ids: ti.types.ndarray(ti.u32, ndim=1),
    count: ti.i32, packed: ti.template(),
):
    for i in range(count, keys.shape[0]):
        if ti.static(packed):
            keys[i] = ti.i64(0x7FFF_FFFF_FFFF_FFFF)
        else:
            keys[i] = ti.u32(0xFFFF_FFFF)
        ids[i] = 0


class _CoverageScan:
    def __init__(self, capacity):
        self.capacity = capacity
        self._invalidate_runtime()

    def _invalidate_runtime(self):
        self.scan = self.record_ends = self.ends = self.records = None
        self.totals = self.host_totals = None

    def scan_projected(self, n, buffers, opacity, coverage_mode, submit):
        if self.scan is None or self.scan.sorting_length != n:
            self.scan = ti.algorithms.PrefixSumExecutor(n)
            self.ends = ti.ndarray(ti.i64, n)
            self.record_ends = ti.ndarray(ti.i64, n)
        if self.records is None:
            self.records = ti.ndarray(ti.math.ivec2, self.capacity)
        ends = self.ends
        submit(tiles.record_sizes, buffers.rect, coverage_mode, self.record_ends)
        self.scan.run(self.record_ends)
        declared = getattr(buffers, "counts", None)
        submit(tiles.build_coverage, buffers.rect, buffers.proj_2d, buffers.conic_2d, opacity,
               coverage_mode, self.record_ends, self.records, ends,
               declared if declared is not None else self.record_ends, declared is not None)
        self.scan.run(ends)
        return ends


class _TileSortWorkspace(_CoverageScan):
    def __init__(self, capacity, provider, compiler_path):
        super().__init__(capacity)
        self.provider = provider
        self.device_count = provider in ("device_native", "device_prefix")
        self.compiler_path = compiler_path
        self.program = None
        self.plans = {}
        self.graph_sort = None
        self.graph_sorts = {}
        self.host_counts = self.count_ready = None
        self.owners = ExitStack()
        self.closed = False

    def _prepare(self, packed, end_bit):
        hardware = self.provider == "fidelityfx"
        if hardware and active_arch() != ti.vulkan:
            raise ValueError("FidelityFX tile sorting requires Forge Vulkan")
        keys = ti.ndarray(ti.i64 if packed else ti.u32, self.capacity)
        ids = ti.ndarray(ti.u32, self.capacity)
        extent = None
        if hardware:
            plan = ti.hardware.sort.VulkanParallelSortPlan(
                keys, ids, compiler_path=self.compiler_path, fuse_prefix=True
            )
        elif self.provider in ("prefix", "device_prefix"):
            extent = ti.DeviceExtent(self.capacity)
            plan = ti.algorithms.prepare_sort(keys, ids, count=extent)
        else:
            plan = self.owners.enter_context(tiles.prepare_tile_sort(keys, ids, end_bit))
            persistent = plan.report()["persistent_recording_available"]
            # emit_prefix publishes the length in the same dispatch that writes
            # the keys, including when Torch already knows the output shape.
            if self.device_count or persistent:
                extent = ti.DeviceExtent(self.capacity)
            if persistent:
                builder = ti.graph.GraphBuilder()
                bindings = {"keys": keys, "ids": ids, "extent": extent.state}
                arrays = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, buf.dtype, ndim=1)
                          for name, buf in bindings.items()]
                builder.dispatch(tiles.pad_radix_tail, *arrays, template_args={"packed": packed})
                builder.append_native(plan.record(persistent=True), admission="auto")
                graph = builder.compile()
                self.owners.callback(graph.close)
                return keys, ids, extent, partial(graph.run, graph.bind(bindings))
            if extent is None:
                return keys, ids, extent, plan.run

            def run():
                tiles.pad_radix_tail(keys, ids, extent.state, packed)
                plan.run()

            return keys, ids, extent, run
        self.owners.enter_context(plan)
        return keys, ids, extent, plan.run

    def scan_projected(self, n, buffers, opacity, coverage_mode, submit):
        """Find exact coverage and pair extents before dispatching any sort work."""
        program = ti.lang.impl.get_runtime().prog
        if self.closed or (self.program is not None and self.program is not program):
            raise RuntimeError("Open a new tile sort workspace after closing or resetting Forge")
        self.program = program
        return super().scan_projected(n, buffers, opacity, coverage_mode, submit)

    def _plan(self, packed, tile_count):
        end_bit = tiles.tile_sort_end_bit(packed, tile_count) if self.provider in ("native", "device_native") else None
        key = (packed, end_bit)
        if key not in self.plans:
            self.plans[key] = self._prepare(packed, end_bit)
        return self.plans[key]

    def sort_projected_prefix(self, buffers, coverage_mode, nx, tile_count, submit):
        keys, values, extent, run = self._plan(True, tile_count)
        ends = self.ends
        submit(tiles.emit_prefix, buffers.rect, ends, buffers.depth, self.record_ends, self.records,
               coverage_mode, nx, buffers.radii, False, True, keys, values, extent.state)
        run()
        return keys, values, extent.state, ends

    def sort_cuda_prefix(self, projected, ends, record_ends, records, nx, ny):
        """Enqueue sort and range export before consuming exact counts on the Torch default stream."""
        program = ti.lang.impl.get_runtime().prog
        if self.closed or (self.program is not None and self.program is not program):
            raise RuntimeError("Open a new tile sort workspace after closing or resetting Forge")
        self.program = program
        keys, values, extent, run = self._plan(True, nx * ny)
        rect = projected.rect
        if self.host_counts is None:
            self.host_counts = torch.empty(2, dtype=torch.int64, device="cpu", pin_memory=True)
            self.count_ready = torch.cuda.Event()
        self.host_counts.copy_(torch.stack((record_ends[-1], ends[-1])), non_blocking=True)
        self.count_ready.record(torch.cuda.current_stream(rect.device))
        ids = rect.new_empty(self.capacity)
        ranges = rect.new_zeros((nx * ny, 2))
        launch(tiles.emit_prefix, rect, ends, projected.depth, record_ends, records, projected.coverage_mode,
               nx, projected.radii, False, True, keys, values, extent.state, outputs=())
        run()
        launch(tiles.export_sorted_prefix, keys, values, extent.state, ranges, ids,
               outputs=("ranges_out", "sorted_ids"), preserve=("ranges_out",))
        self.count_ready.synchronize()
        required, count = self.host_counts.tolist()
        if required > self.capacity or not 0 <= count <= self.capacity:
            return None
        return ids[:count], ranges, count

    def sort_training_view(self, view, mode):
        from .graph_tile_sort import GraphTileSort

        bits = tiles.tile_sort_end_bit(True, view.ranges.shape[0]) if self.compiler_path is None else None
        if bits not in self.graph_sorts:
            graph = GraphTileSort(self.capacity, self.compiler_path, bits)
            self.owners.callback(graph.close)
            self.graph_sorts[bits] = graph
        self.graph_sort = self.graph_sorts[bits]
        self.graph_sort.run(self, view, mode)

    def sort_device_counts(self, p, nx, ny, checkpoint, retry):
        from .vulkan_buffers import DeviceCountBins

        program = ti.lang.impl.get_runtime().prog
        buffers = p.buffers
        source = p.tile_checkpoint
        if source is not None and source.program is not program:
            # A reset materializes the host snapshot. Surface device loss before using it.
            source.bindings()
            source = None
        if source is None:
            source = checkpoint
        def submit(kernel, *args):
            source.launch(kernel, args, ())

        self.scan_projected(len(buffers.radii), buffers, p.opacity, p.coverage_mode, submit)
        prefix = self.sort_projected_prefix(buffers, p.coverage_mode, nx, nx * ny, submit)
        ids = buffers.radii.new_empty(self.capacity)
        ranges = buffers.radii.new_empty((nx * ny, 2))
        total = buffers.radii.new_empty(1, dtype=torch.int64)
        checkpoint.launch(tiles.export_prefix_ranges,
                          (*prefix, ranges, ids, total),
                          ("ranges_out", "sorted_ids", "total"), zero=("ranges_out",))
        return DeviceCountBins(nx, ny, ids, ranges, total, checkpoint, retry)

    def sort(self, emit_args, ids, ranges, packed, checkpoint=None):
        if self.closed:
            raise RuntimeError("Forge tile sort workspace has closed")
        if len(ids) > self.capacity or (packed and self.provider == "fidelityfx"):
            return False
        program = ti.lang.impl.get_runtime().prog
        if self.program is not None and self.program is not program:
            raise RuntimeError("Open a new tile sort workspace after resetting Forge")
        self.program = program
        keys, values, extent, run = self._plan(packed, ranges.shape[0])
        if extent is not None:
            launch(tiles.emit_prefix, *emit_args, packed, keys, values, extent.state, outputs=())
        else:
            launch(tiles.emit, *emit_args, packed, keys, values, outputs=())
            if len(ids) < self.capacity:
                pad_tile_pairs(keys, values, len(ids), packed)
        run()
        if checkpoint is None:
            launch(tiles.export_ranges, keys, values, packed, ranges, ids,
                   outputs=("ranges_out", "sorted_ids"), preserve=("ranges_out",))
        else:
            tiles.export_tile_list(keys, values, packed, ranges, ids, checkpoint)
        return True

    def close(self):
        with _lock:
            try:
                if self.program is not None and ti.lang.impl.get_runtime().prog is self.program:
                    ti.sync()
            finally:
                self.closed = True
                self.owners.close()
                self.plans.clear()
                self.graph_sorts.clear()
                self.graph_sort = None
                self.host_counts = self.count_ready = None
                self._invalidate_runtime()
                self.program = None


@lru_cache(maxsize=1)
def _shared_coverage_scan(generation, capacity):
    scan = _CoverageScan(capacity)
    ti.lang.impl.get_runtime().register_runtime_object(scan)
    return scan


def shared_bins_available():
    program = ti.lang.impl.get_runtime().prog
    return (tiles.vulkan_sort_policy() in ("native", "prefer_native")
            and getattr(program, "vulkan_scan_available", lambda: False)()
            and program.vulkan_radix_sort_available())


def shared_native_bins(projected, nx, ny):
    from .shared_storage import available_pool

    if not shared_bins_available():
        return None
    pool = available_pool(ti.lang.impl.runtime_generation(), projected.opacity.device)
    buffers = projected.buffers
    inputs = [(buffers.rect, ti.math.ivec4), (buffers.proj_2d, ti.math.vec2),
            (buffers.conic_2d, ti.math.vec3), (projected.opacity, ti.f32), (buffers.depth, ti.f32)]
    with pool.read_inputs(inputs) as arrays:
        return bin_native_arrays(projected, nx, ny, arrays)


def bin_native_arrays(projected, nx, ny, arrays, *, defer=False):
    """Scan and sort the producer's Vulkan arrays while their leases are active."""
    buffers = projected.buffers
    rect = buffers.rect
    n = len(rect)
    capacity = min(2 * n, 1 << 20)
    scan = _shared_coverage_scan(ti.lang.impl.runtime_generation(), capacity)
    program = ti.lang.impl.get_runtime().prog
    bounds, xy, conic, opacity, depth = arrays
    native = replace(buffers, rect=bounds, proj_2d=xy, conic_2d=conic)
    ends = scan.scan_projected(n, native, opacity, projected.coverage_mode, lambda k, *args: k(*args))
    if scan.totals is None:
        scan.host_totals = np.empty(2, dtype=np.int64)
        scan.totals = ti.ndarray(ti.i64, 2)
    tiles.coverage_totals(scan.record_ends, ends, scan.totals)
    if defer:
        # Capture this queue prefix before independent SH work is submitted.
        # Reacquire input leases at consumption: borrowed projection views must
        # never escape their access scope.
        ticket = ti.interop.readback_batch((scan.totals,))

        def finish():
            required, count = map(int, ticket.wait()[0])
            return _export_native_bins(projected, nx, ny, scan, required, count)

        return finish
    program.copy_ndarrays_to_host([scan.totals.arr], [scan.host_totals])
    required, count = map(int, scan.host_totals)
    return _export_native_bins(projected, nx, ny, scan, required, count, (bounds, depth))


def _export_native_bins(projected, nx, ny, scan, required, count, native=None):
    if required > scan.capacity:
        return None
    if count > 2**31 - 1:
        raise OverflowError("tile pair count exceeds int32 indexing or supplied counts disagree with coverage")
    buffers = projected.buffers
    rect = buffers.rect
    ranges = rect.new_empty((nx * ny, 2)) if count else rect.new_zeros((nx * ny, 2))
    ids = rect.new_empty(count)
    if count:
        # The exact prefix sum partitions all slots among the emitters.
        keys, values = _sort_scratch(ti.i64, count), _sort_scratch(ti.i32, count)
        if native is None:
            launch(tiles.emit, rect, scan.ends, buffers.depth, scan.record_ends, scan.records,
                   projected.coverage_mode, nx, values, False, True, keys, values, outputs=())
        else:
            tiles.emit(native[0], scan.ends, native[1], scan.record_ends, scan.records,
                       projected.coverage_mode, nx, values, False, True, keys, values)
        tiles.sort_and_export(keys, values, True, ranges, ids)
    return ids, ranges, count


@contextmanager
def tile_sort_workspace(capacity, *, provider="native", compiler_path=None):
    """Reuse sort scratch for a sequence of Forge raster calls.

    capacity bounds the number of point/tile pairs per plan. Larger views use
    the ordinary binning path. Native and prefix plans accept both key widths.
    device_native pads the unused tail and sorts the full range with native
    radix. device_prefix sorts only the live prefix by merging. Both keep
    projected counts on the GPU for packed keys with
    resident Vulkan outputs. On the default CUDA stream it overlaps the exact
    count observation with a capacity-bounded packed sort. Oversized CUDA
    views retry at their exact size.
    FidelityFX accepts the 32-bit warp_depth_stable_tile mode on Vulkan and
    requires an explicit SPIR-V-capable DXC. Exit before resetting Forge.
    """
    if type(capacity) is not int or not 0 < capacity <= 2**31 - 1:
        raise ValueError("capacity must be a positive int32 number of tile pairs")
    if provider not in ("native", "device_native", "prefix", "device_prefix", "fidelityfx"):
        raise ValueError("provider must be native, device_native, prefix, device_prefix or fidelityfx")
    if (provider == "fidelityfx") != (compiler_path is not None):
        raise ValueError("Only the fidelityfx provider requires compiler_path")
    workspace = _TileSortWorkspace(capacity, provider, compiler_path)
    token = _current.set(workspace)
    try:
        yield
    finally:
        _current.reset(token)
        workspace.close()


def current_tile_sort_workspace():
    return _current.get()
