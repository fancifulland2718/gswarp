"""Accumulate one reduced gradient per tile reference in a repeatable order."""

import torch
import warp as wp

from gswarp._stream import torch_launch_array

from .memory import _warp_radix_sort_pairs_in_place


@wp.kernel(enable_backward=False)
def _sum_references(
    sorted_ids: wp.array(dtype=wp.int32),
    reference_order: wp.array(dtype=wp.int32),
    count: int,
    xy: wp.array(dtype=wp.vec2),
    depth: wp.array(dtype=wp.float32),
    conic: wp.array(dtype=wp.vec4),
    feature: wp.array(dtype=wp.vec3),
    out_xy: wp.array(dtype=wp.vec2),
    out_depth: wp.array(dtype=wp.float32),
    out_conic: wp.array(dtype=wp.vec4),
    out_feature: wp.array(dtype=wp.vec3),
):
    first = wp.tid()
    point = sorted_ids[first]
    if first > 0 and sorted_ids[first - 1] == point:
        return

    # Only the first entry in each run writes this point. Stable sorting keeps
    # the original (tile-major) reference order within each run.
    sum_xy = wp.vec2(0.0)
    sum_depth = float(0.0)
    sum_conic = wp.vec4(0.0)
    sum_feature = wp.vec3(0.0)
    index = int(first)
    while index < count:
        if sorted_ids[index] != point:
            break
        ref = reference_order[index]
        sum_xy += xy[ref]
        sum_depth += depth[ref]
        sum_conic += conic[ref]
        sum_feature += feature[ref]
        index += 1
    out_xy[point] = sum_xy
    out_depth[point] = sum_depth
    out_conic[point] = sum_conic
    out_feature[point] = sum_feature


def sum_reference_gradients(point_list, partials, outputs):
    count = point_list.numel()
    point_count = outputs[0].shape[0]
    # Warp radix sort requires two buffer halves. Keep the saved forward
    # point list immutable for other backward calls and retained graphs.
    keys = torch.empty(2 * count, dtype=torch.int32, device=point_list.device)
    order = torch.empty_like(keys)
    keys[:count].copy_(point_list)
    torch.arange(count, out=order[:count])
    sorted_ids = torch_launch_array(keys, wp.int32)
    reference_order = torch_launch_array(order, wp.int32)
    if point_count > 1:
        _warp_radix_sort_pairs_in_place(
            keys, order, count, sorted_ids, reference_order,
            end_bit=(point_count - 1).bit_length(),
        )
    types = (wp.vec2, wp.float32, wp.vec4, wp.vec3)
    wp.launch(
        _sum_references,
        dim=count,
        inputs=[sorted_ids, reference_order, count] +
               [torch_launch_array(value, dtype) for value, dtype in zip(partials, types)],
        outputs=[torch_launch_array(value, dtype) for value, dtype in zip(outputs, types)],
        device=str(point_list.device),
    )
