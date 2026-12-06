"""Immutable per-call options shared by raster frontends and backends."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExecutionOptions:
    """Immutable runtime choices owned by one frontend invocation."""

    backward_mode: str
    binning_sort_mode: str
    tile_coverage_mode: str
    depth_mode: int
    auto_tune: bool
    auto_tune_verbose: bool
    compute_flow_aux: bool | None = None
    execution_arch: str | None = None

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
