"""Immutable per-call options shared by raster frontends and backends."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class ExecutionTarget:
    """Compute architecture and the Torch storage a provider can bind directly."""

    arch: str
    device: torch.device


@dataclass(frozen=True, slots=True)
class ExecutionOptions:
    """Immutable runtime choices owned by one frontend invocation."""

    target: ExecutionTarget
    backward_mode: str
    binning_sort_mode: str
    tile_coverage_mode: str
    depth_mode: int
    auto_tune: bool
    auto_tune_verbose: bool
    compute_flow_aux: bool | None = None
    flow_topk: int | None = None

    @property
    def compute_depth(self) -> bool:
        return bool(self.depth_mode)


active_execution_options: ContextVar[ExecutionOptions | None] = ContextVar(
    "gswarp_active_execution_options", default=None
)


@contextmanager
def execution_options(options: ExecutionOptions):
    token = active_execution_options.set(options)
    try:
        yield options
    finally:
        active_execution_options.reset(token)


_COMPUTE_DEPTH = os.environ.get("GSWARP_COMPUTE_DEPTH", "1") != "0"
_COMPUTE_FLOW_AUX = os.environ.get("GSWARP_COMPUTE_FLOW_AUX", "1") != "0"
_FLOW_TOPK = int(os.environ.get("GSWARP_FLOW_TOPK", "20"))


def get_compute_flow_aux() -> bool:
    return _COMPUTE_FLOW_AUX


def set_compute_flow_aux(enabled: bool) -> None:
    global _COMPUTE_FLOW_AUX
    _COMPUTE_FLOW_AUX = bool(enabled)


def get_flow_topk() -> int:
    return _FLOW_TOPK


def set_flow_topk(k: int) -> None:
    global _FLOW_TOPK
    if int(k) <= 0:
        raise ValueError("flow_topk must be positive")
    _FLOW_TOPK = int(k)


def get_compute_depth() -> bool:
    """Return whether per-pixel depth is computed in the render kernels."""
    return _COMPUTE_DEPTH


def set_compute_depth(enabled: bool) -> None:
    """Enable or disable per-pixel depth computation.

    Sets the default for calls without an explicit depth_mode. When disabled,
    those calls skip per-pixel depth accumulation and its adjoint.
    Can also be set via GSWARP_COMPUTE_DEPTH=0.
    """
    global _COMPUTE_DEPTH
    _COMPUTE_DEPTH = bool(enabled)


def get_active_compute_depth() -> bool:
    options = active_execution_options.get()
    return _COMPUTE_DEPTH if options is None else options.compute_depth


def get_active_depth_mode() -> int:
    options = active_execution_options.get()
    return int(_COMPUTE_DEPTH) if options is None else options.depth_mode


def get_active_compute_flow_aux(default: bool) -> bool:
    options = active_execution_options.get()
    if options is None or options.compute_flow_aux is None:
        return default
    return options.compute_flow_aux


def get_active_flow_topk() -> int:
    options = active_execution_options.get()
    return get_flow_topk() if options is None or options.flow_topk is None else options.flow_topk
