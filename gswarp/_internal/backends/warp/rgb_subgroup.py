"""Warp-local collectives for CUDA blocks containing multiple RGB pixel groups."""
import warp as wp


_GROUP_MAX = """
#ifdef __CUDA_ARCH__
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2)
        value = max(value, __shfl_xor_sync(0xffffffffu, value, delta));
#endif
    return value;
"""

_GROUP_SUM = """
#ifdef __CUDA_ARCH__
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2)
        value += __shfl_down_sync(0xffffffffu, value, delta);
#endif
    return value;
"""


@wp.func_native(_GROUP_MAX)
def group_max(value: wp.int32) -> wp.int32:
    ...


@wp.func_native(_GROUP_SUM)
def _group_sum(value: wp.float32) -> wp.float32:
    ...


@wp.func
def add_rgb_gradients(lane: int, point: int, feature: wp.vec3, xy: wp.vec2, conic: wp.vec4,
                      grad_feature: wp.array(dtype=wp.vec3), grad_xy: wp.array(dtype=wp.vec2),
                      grad_conic: wp.array(dtype=wp.vec4)):
    # All 32 lanes reach the shuffles. Only the leader holds the complete sum.
    f = wp.vec3(_group_sum(feature[0]), _group_sum(feature[1]), _group_sum(feature[2]))
    p = wp.vec2(_group_sum(xy[0]), _group_sum(xy[1]))
    q = wp.vec4(_group_sum(conic[0]), _group_sum(conic[1]), _group_sum(conic[2]), _group_sum(conic[3]))
    if lane == 0:
        wp.atomic_add(grad_feature, point, f)
        wp.atomic_add(grad_xy, point, p)
        wp.atomic_add(grad_conic, point, q)
