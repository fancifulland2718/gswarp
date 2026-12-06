"""Public SSIM interface for the selected DSL."""

import torch

from ._internal.backends.dsl import selected_dsl

__all__ = ["fused_ssim"]

_ALLOWED_PADDING = ("same", "valid")


def _validate_fused_ssim_inputs(img1, img2, padding, train) -> None:
    if not isinstance(img1, torch.Tensor) or not isinstance(img2, torch.Tensor):
        raise ValueError("img1 and img2 must be torch.Tensor instances")
    if img1.ndim != 4 or img2.ndim != 4:
        raise ValueError("img1 and img2 must have shape (B, C, H, W)")
    if img1.shape != img2.shape:
        raise ValueError(f"img1 and img2 must have the same shape, got {tuple(img1.shape)} and {tuple(img2.shape)}")
    if img1.device != img2.device or img1.device.type not in ("cpu", "cuda"):
        raise ValueError("img1 and img2 must share a device supported by the selected DSL")
    if img1.dtype != torch.float32 or img2.dtype != torch.float32:
        raise ValueError("img1 and img2 must have dtype torch.float32")
    if padding not in _ALLOWED_PADDING:
        raise ValueError(f"padding must be one of {_ALLOWED_PADDING}, got {padding!r}")
    if padding == "valid" and (img1.shape[2] < 11 or img1.shape[3] < 11):
        raise ValueError("padding='valid' requires image height and width of at least 11")
    if not isinstance(train, bool):
        raise ValueError("train must be a bool")


def fused_ssim(img1, img2, padding="same", train=True):
    """Compute mean SSIM between *img1* and *img2*.

    Drop-in replacement for ``fused_ssim.fused_ssim`` (CUDA version).

    Parameters
    ----------
    img1, img2 : torch.Tensor
        Shape ``(B, C, H, W)``, dtype ``float32``, on the same CPU or CUDA device.
    padding : str
        ``"same"`` (default) or ``"valid"``.
    train : bool
        If True, saves intermediate tensors needed for backward.

    Returns
    -------
    torch.Tensor
        Scalar - mean SSIM across all pixels.
    """
    _validate_fused_ssim_inputs(img1, img2, padding, train)
    if selected_dsl() == "forge":
        from ._internal.backends.forge.ssim import fused_ssim as compute
    else:
        from ._internal.backends.warp.ssim import fused_ssim as compute
    return compute(img1, img2, padding, train)


def clear_fused_ssim_caches(device=None):
    """Clear existing Warp SSIM workspaces without initializing a backend."""
    import sys

    impl = sys.modules.get("gswarp._internal.backends.warp.ssim")
    if impl is not None:
        impl.clear_fused_ssim_caches(device)
