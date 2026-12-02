"""Shared tensor outputs of the staged rasterizer."""

from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

StateT = TypeVar("StateT")
InteropT = TypeVar("InteropT")


@dataclass(slots=True)
class BinningState:
    grid_x: int
    grid_y: int
    point_list: torch.Tensor
    ranges: torch.Tensor
    num_rendered: int


@dataclass(slots=True)
class RenderStageResult(Generic[InteropT]):
    """Normalized render output consumed by the shared method pipeline."""

    color: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor
    n_contrib: torch.Tensor
    backward_interop: InteropT | None = None
    aux: tuple[torch.Tensor, ...] = ()


@dataclass(slots=True)
class ForwardResult(Generic[StateT]):
    """Normal frontend result that avoids raw compatibility-buffer packing."""

    num_rendered: int
    color: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor
    radii: torch.Tensor
    proj_2d: torch.Tensor
    conic_2d: torch.Tensor
    conic_2d_inv: torch.Tensor
    state: StateT | None
    aux: tuple[torch.Tensor, ...] = ()
