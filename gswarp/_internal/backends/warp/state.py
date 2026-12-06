from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ...methods.results import BinningState, ForwardResult, RenderStageResult

if TYPE_CHECKING:
    from ...._stream import TransientLaunchArrayScope


@dataclass(slots=True)
class RenderBackwardInterop:
    """Forward-created Warp views reused by the standard render backward."""

    ranges: Any
    point_list: Any
    points_xy: Any
    features: Any
    depths: Any
    conic_opacity: Any
    background: Any
    out_alpha: Any
    n_contrib: Any


@dataclass(slots=True)
class PreprocessBackwardInterop:
    """Forward-created Warp views reused by preprocess and SH backward."""

    means3d: Any | None = None
    scales: Any | None = None
    rotations: Any | None = None
    viewmatrix: Any | None = None
    projmatrix: Any | None = None
    radii: Any | None = None
    cov3d: Any | None = None
    campos: Any | None = None
    clamped: Any | None = None
    projection_owners: TransientLaunchArrayScope | None = None


@dataclass(slots=True)
class StandardBackwardInterop:
    """Owned non-autograd views retained by one standard forward graph."""

    render: RenderBackwardInterop | None = None
    preprocess: PreprocessBackwardInterop | None = None


@dataclass(slots=True)
class PreprocessOutputs:
    visible: torch.Tensor
    depths: torch.Tensor
    radii: torch.Tensor
    proj_2d: torch.Tensor
    conic_2d: torch.Tensor
    conic_2d_inv: torch.Tensor
    points_xy_image: torch.Tensor
    tiles_touched: torch.Tensor
    rgb: torch.Tensor
    clamped: torch.Tensor
    conic_opacity: torch.Tensor
    cov3d_all: torch.Tensor
    backward_interop: PreprocessBackwardInterop | None = None
    cov2d_filter_variance: float = 0.0


@dataclass(slots=True)
class ForwardState:
    """Typed tensors retained by one normal frontend forward/backward pair."""

    preprocess: PreprocessOutputs
    binning: BinningState
    n_contrib: torch.Tensor
    backward_interop: StandardBackwardInterop | None = None


def save_autograd_state(ctx, state):
    # These launch descriptors own tensor views. Detach public outputs so they
    # cannot form a cycle through their grad_fn back to this context.
    ctx.forward_state = state
    return (), state is not None


@contextmanager
def backward_state(ctx, saved, has_points, replay):
    state = ctx.forward_state
    try:
        if state is None and has_points and (
            ctx.plan.spec.filtering == "mip" or ctx.execution_options.backward_mode == "deterministic"
        ):
            state = replay()
        yield state
    finally:
        ctx.forward_state = None


__all__ = [
    "RenderBackwardInterop",
    "PreprocessBackwardInterop",
    "StandardBackwardInterop",
    "PreprocessOutputs",
    "BinningState",
    "ForwardState",
    "RenderStageResult",
    "ForwardResult",
]
