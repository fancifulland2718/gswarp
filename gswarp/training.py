"""Training statistics on caller-owned PyTorch tensors."""

import torch


@torch.no_grad()
def update_densification_stats(radii, screen_grad, max_radii2D, xyz_gradient_accum, denom, *, visible=None):
    """Update Graphdeco's three FP32 density-control buffers in place after backward.

    Supply the renderer's boolean visibility mask to reuse it. By default a point
    is visible when its pixel radius is positive. All work stays on the input
    device and uses the caller's current Torch stream.
    """
    n = radii.numel()
    if radii.shape != (n,) or radii.dtype != torch.int32:
        raise ValueError("Expected a vector of int32 pixel radii")
    if screen_grad.shape != (n, 3):
        raise ValueError("Expected an (N, 3) screen-space gradient")
    stats = (max_radii2D, xyz_gradient_accum, denom)
    if any(t.shape not in ((n,), (n, 1)) for t in stats):
        raise ValueError("Each statistic must have shape (N,) or (N, 1)")
    if any(t.device != radii.device or t.dtype != torch.float32 for t in (screen_grad, *stats)):
        raise ValueError("Expected FP32 gradients and statistics on the radii device")
    if visible is None:
        visible = radii > 0
    elif visible.shape != (n,) or visible.dtype != torch.bool or visible.device != radii.device:
        raise ValueError("Expected a boolean visibility vector on the radii device")

    maximum, gradient_sum, count = (t.view(n) for t in stats)
    torch.where(visible, torch.maximum(maximum, radii), maximum, out=maximum)
    magnitude = torch.linalg.vector_norm(screen_grad[:, :2], dim=1)
    torch.where(visible, gradient_sum + magnitude, gradient_sum, out=gradient_sum)
    torch.where(visible, count + 1, count, out=count)
