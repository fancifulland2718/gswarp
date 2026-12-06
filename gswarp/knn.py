"""Public exact three-nearest-neighbour operator."""

import torch

from ._internal.backends.dsl import selected_dsl

__all__ = ["distCUDA2"]


def distCUDA2(points: torch.Tensor) -> torch.Tensor:
    """Compute mean squared distance to 3 nearest neighbours for each point.

    Drop-in replacement for ``simple_knn._C.distCUDA2``.

    Parameters
    ----------
    points : torch.Tensor
        Shape ``(P, 3)``, dtype ``float32``, on CPU or CUDA.

    Returns
    -------
    torch.Tensor
        Shape ``(P,)``, dtype ``float32``, on the same device.
    """
    if not isinstance(points, torch.Tensor):
        raise ValueError("points must be a torch.Tensor")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected (P, 3) tensor, got {tuple(points.shape)}")

    P = points.shape[0]
    device = points.device

    if P == 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    if P == 1:
        return torch.zeros((1,), dtype=torch.float32, device=device)
    if P < 4:
        raise ValueError("distCUDA2 requires at least 4 points to compute 3 nearest neighbours")
    if points.device.type not in ("cpu", "cuda"):
        raise ValueError("points must be on CPU or CUDA")
    if points.dtype != torch.float32:
        raise ValueError(f"points must have dtype torch.float32, got {points.dtype}")
    if not bool(torch.isfinite(points).all()):
        raise ValueError("points contains NaN or Inf values")

    if selected_dsl() == "forge":
        from ._internal.backends.forge.knn import distances
    else:
        from ._internal.backends.warp.knn import distances
    return distances(points)
