"""Caller-side density statistics for Graphdeco's FP32 dense-Adam trainer."""

import torch
import warp as wp


@wp.kernel
def _update_stats(
    radii: wp.array(dtype=wp.int32),
    screen_grad: wp.array(dtype=wp.vec3),
    max_radius: wp.array(dtype=wp.float32),
    grad_sum: wp.array(dtype=wp.float32),
    count: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    r = radii[i]
    if r > 0:
        if wp.float32(r) > max_radius[i]:
            max_radius[i] = wp.float32(r)
        g = screen_grad[i]
        grad_sum[i] = grad_sum[i] + wp.sqrt(g[0] * g[0] + g[1] * g[1])
        count[i] = count[i] + 1.0


def update_stats(radii, screen_grad, max_radius, grad_sum, count):
    """Update caller-owned buffers on the current Torch stream, one thread per point."""
    n = radii.numel()
    if not radii.is_cuda or radii.ndim != 1 or radii.dtype != torch.int32:
        raise ValueError("Expected a CUDA int32 vector of pixel radii")
    if screen_grad.shape != (n, 3):
        raise ValueError("Expected one screen-space gradient vector per radius")
    if any(t.shape not in ((n,), (n, 1)) for t in (max_radius, grad_sum, count)):
        raise ValueError("Expected one statistic per radius")
    if any(
        t.device != radii.device or t.dtype != torch.float32
        for t in (screen_grad, max_radius, grad_sum, count)
    ):
        raise ValueError("Gradients and statistics must be FP32 tensors on the radii device")
    if not n:
        return
    tensors = (radii, screen_grad, max_radius.view(-1), grad_sum.view(-1), count.view(-1))
    types = (wp.int32, wp.vec3, wp.float32, wp.float32, wp.float32)
    wp.launch(
        _update_stats,
        dim=n,
        inputs=[
            wp.from_torch(t, dtype=d, requires_grad=False, return_ctype=True)
            for t, d in zip(tensors, types)
        ],
        stream=wp.stream_from_torch(torch.cuda.current_stream(radii.device)),
    )
