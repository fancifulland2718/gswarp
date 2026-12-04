"""Replay packed tile emission, stable radix sorting, and range export."""

from contextlib import ExitStack

from . import tiles
from .runtime import ti

u32s = ti.types.ndarray(ti.u32, ndim=1)
tile_ranges = ti.types.ndarray(ti.math.ivec2, ndim=1)


@ti.kernel
def depth_keys(packed: tiles.longs, extent: tiles.indices, keys: u32s, order: u32s):
    for i in keys:
        keys[i] = ti.u32(0xffff_ffff)
        if i < ti.device_extent_count(extent):
            keys[i] = ti.cast(packed[i], ti.u32)
        order[i] = i


@ti.kernel
def tile_keys(packed: tiles.longs, point_ids: u32s, extent: tiles.indices, keys: u32s, order: u32s):
    # A second stable sort preserves depth and the original order of equal-depth pairs.
    for i in keys:
        keys[i] = ti.u32(0xffff_ffff)
        if i < ti.device_extent_count(extent):
            j = order[i]
            keys[i] = ti.cast(packed[j] >> 32, ti.u32)
            order[i] = point_ids[j]


@ti.kernel
def clear_ranges(ranges: tile_ranges):
    for tile in ranges:
        ranges[tile] = ti.math.ivec2(0)


@ti.kernel
def export_tiles(keys: u32s, order: u32s, extent: tiles.indices, ranges: tile_ranges, dest: tiles.indices):
    for k in range(ti.device_extent_count(extent)):
        dest[k] = ti.cast(order[k], ti.i32)
        tiles.mark_range(k, ti.device_extent_count(extent), keys, False, ranges)


class GraphTileSort:
    def __init__(self, capacity, compiler_path, end_bit=None):
        self.packed = ti.ndarray(ti.i64, capacity)
        self.point_ids = ti.ndarray(ti.u32, capacity)
        self.compiler_path = compiler_path
        self.extent = ti.DeviceExtent(capacity)
        self.binding = self.inputs = None
        with ExitStack() as owners:
            builder = ti.graph.GraphBuilder()
            kinds = ti.graph.ArgKind
            types = dict(rect=ti.math.ivec4, ends=ti.i64, depth=ti.f32, record_ends=ti.i64,
                         records=ti.math.ivec2, radii=ti.i32, packed=ti.i64, point_ids=ti.u32,
                         extent=ti.i32, keys=ti.u32, order=ti.u32, ranges=ti.math.ivec2, dest=ti.i32)
            args = {name: ti.graph.Arg(kinds.NDARRAY, name, dtype, ndim=1) for name, dtype in types.items()}
            args.update({name: ti.graph.Arg(kinds.SCALAR, name, ti.i32) for name in ("mode", "nx")})

            def dispatch(kernel, names, **templates):
                builder.dispatch(kernel, *(args[name] for name in names.split()), template_args=templates)

            dispatch(tiles.emit_prefix, "rect ends depth record_ends records mode nx radii packed point_ids extent",
                     ordered=False, packed=True)
            if compiler_path is None:
                sort = owners.enter_context(tiles.prepare_tile_sort(self.packed, self.point_ids, end_bit))
                dispatch(tiles.pad_radix_tail, "packed point_ids extent", packed=True)
                builder.append_native(sort.record(persistent=sort.report()["persistent_recording_available"]),
                                      admission="auto")
            else:
                self.keys = ti.ndarray(ti.u32, capacity)
                self.order = ti.ndarray(ti.u32, capacity)
                sort = owners.enter_context(ti.hardware.sort.VulkanParallelSortPlan(
                    self.keys, self.order, compiler_path=compiler_path, fuse_prefix=True))
                record = sort.record(keys="keys", values="order")
                dispatch(depth_keys, "packed extent keys order")
                builder.append_native(record, admission="auto")
                dispatch(tile_keys, "packed point_ids extent keys order")
                builder.append_native(record, admission="auto")
            dispatch(clear_ranges, "ranges")
            if compiler_path is None:
                dispatch(tiles.export_sorted_prefix, "packed point_ids extent ranges dest")
            else:
                dispatch(export_tiles, "keys order extent ranges dest")
            self.graph = builder.compile()
            owners.callback(self.graph.close)
            self.owners = owners.pop_all()

    def run(self, workspace, view, mode):
        # Scans can change point count inside one capacity generation. Views own
        # separate output arrays while their backward passes are outstanding.
        inputs = (view.rect, view.ids, workspace.ends, mode)
        if inputs != self.inputs:
            bindings = dict(
                rect=view.rect, ends=workspace.ends, depth=view.depth, record_ends=workspace.record_ends,
                records=workspace.records, mode=mode, nx=view.nx, radii=view.radii, packed=self.packed,
                point_ids=self.point_ids, extent=self.extent.state, ranges=view.ranges, dest=view.ids)
            if self.compiler_path is not None:
                bindings.update(keys=self.keys, order=self.order)
            self.binding = self.graph.bind(bindings)
            self.inputs = inputs
        self.graph.run(self.binding)

    def close(self):
        self.binding = self.inputs = None
        self.owners.close()
