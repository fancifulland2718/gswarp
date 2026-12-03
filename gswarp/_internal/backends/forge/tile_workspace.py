"""Bound the lifetime and capacity of sort plans reused across views."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar

from . import tiles
from .runtime import _lock, active_arch, launch, ti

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


class _TileSortWorkspace:
    def __init__(self, capacity, provider, compiler_path):
        self.capacity = capacity
        self.provider = provider
        self.compiler_path = compiler_path
        self.program = None
        self.plans = {}
        self.owners = ExitStack()
        self.closed = False

    def _prepare(self, packed):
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
        elif self.provider == "prefix":
            extent = ti.DeviceExtent(self.capacity)
            plan = ti.algorithms.prepare_sort(keys, ids, count=extent)
        else:
            plan = ti.algorithms.PreparedSortPlan(keys, ids)
        self.owners.enter_context(plan)
        return keys, ids, extent, plan

    def sort(self, emit_args, ids, ranges, packed, checkpoint=None):
        if self.closed:
            raise RuntimeError("Forge tile sort workspace has closed")
        if len(ids) > self.capacity or (packed and self.provider == "fidelityfx"):
            return False
        program = ti.lang.impl.get_runtime().prog
        if self.program is not None and self.program is not program:
            raise RuntimeError("Open a new tile sort workspace after resetting Forge")
        self.program = program
        if packed not in self.plans:
            self.plans[packed] = self._prepare(packed)
        keys, values, extent, plan = self.plans[packed]
        if extent is not None:
            launch(tiles.emit_prefix, *emit_args, packed, keys, values, extent.state)
        else:
            launch(tiles.emit, *emit_args, packed, keys, values)
            if len(ids) < self.capacity:
                pad_tile_pairs(keys, values, len(ids), packed)
        plan.run()
        if checkpoint is None:
            launch(tiles.export_ranges, keys, values, packed, ranges, ids)
        else:
            tiles.export_tile_list(keys, values, packed, ranges, ids, checkpoint)
        return True

    def close(self):
        with _lock:
            try:
                if self.plans and ti.lang.impl.get_runtime().prog is self.program:
                    ti.sync()
            finally:
                self.closed = True
                self.owners.close()
                self.plans.clear()
                self.program = None


@contextmanager
def tile_sort_workspace(capacity, *, provider="native", compiler_path=None):
    """Reuse sort scratch for a sequence of Forge raster calls.

    capacity bounds the number of point/tile pairs per plan. Larger views use
    the ordinary binning path. Native and prefix plans accept both key widths.
    FidelityFX accepts the 32-bit warp_depth_stable_tile mode on Vulkan and
    requires an explicit SPIR-V-capable DXC. Exit before resetting Forge.
    """
    if type(capacity) is not int or not 0 < capacity <= 2**31 - 1:
        raise ValueError("capacity must be a positive int32 number of tile pairs")
    if provider not in ("native", "prefix", "fidelityfx"):
        raise ValueError("provider must be native, prefix or fidelityfx")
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
