"""Call-scoped runtime option helpers."""

from __future__ import annotations

from contextlib import contextmanager

from gswarp._stream import execution_context
from gswarp._internal.api.execution_options import ExecutionOptions, execution_options
from gswarp._internal.coverage import CoverageContract, resolve_tile_coverage_mode
from gswarp._internal.depth import resolve_depth_mode


def resolve_execution_options(
    backend,
    raster_settings,
    *,
    flow: bool = False,
    coverage_contract: CoverageContract,
) -> ExecutionOptions:
    """Merge public defaults and per-call settings into an immutable snapshot."""
    backward_mode = getattr(raster_settings, "backward_mode", None)
    binning_sort_mode = getattr(raster_settings, "binning_sort_mode", None)
    validate = getattr(backend, "validate_execution_modes", None)
    if validate is not None:
        validate(backward_mode, binning_sort_mode)
        if backward_mode == "auto":
            backward_mode = None
    if backward_mode is None:
        backward_mode = backend.get_backward_mode()
    if backward_mode not in ("manual", "deterministic"):
        raise ValueError("backward_mode must be manual or deterministic")
    device = raster_settings.bg.device
    select_arch = getattr(backend, "select_execution_arch", None)
    arch = select_arch(device) if select_arch else device.type
    if backward_mode == "deterministic" and (
        arch != "cuda" or "deterministic_backward" not in getattr(backend, "BACKEND_CAPABILITIES", ())
    ):
        raise ValueError(
            "backward_mode='deterministic' requires GSWARP_WARP_BACKEND=advanced "
            "with standard 3DGS on Warp CUDA 1.20+"
        )
    tile_coverage_mode = resolve_tile_coverage_mode(
        backend.get_tile_coverage_mode(), coverage_contract
    )
    compute_flow_aux = getattr(raster_settings, "compute_flow_aux", None) if flow else None
    return ExecutionOptions(
        execution_arch=arch,
        backward_mode=backward_mode,
        binning_sort_mode=backend.get_binning_sort_mode() if binning_sort_mode is None else binning_sort_mode,
        tile_coverage_mode=tile_coverage_mode,
        depth_mode=resolve_depth_mode(getattr(raster_settings, "depth_mode", None), backend.get_compute_depth()),
        auto_tune=bool(getattr(raster_settings, "auto_tune", True)),
        auto_tune_verbose=bool(getattr(raster_settings, "auto_tune_verbose", True)),
        compute_flow_aux=(backend.get_compute_flow_aux() if compute_flow_aux is None else bool(compute_flow_aux))
        if flow
        else None,
    )


@contextmanager
def runtime_overrides(
    backend,
    raster_settings,
    *,
    flow: bool = False,
    coverage_contract: CoverageContract | None = None,
    options: ExecutionOptions | None = None,
):
    """Bind one immutable option snapshot and the matching CUDA stream."""
    if options is None:
        if coverage_contract is None:
            raise ValueError("coverage_contract is required when options are not pre-resolved")
        options = resolve_execution_options(
            backend,
            raster_settings,
            flow=flow,
            coverage_contract=coverage_contract,
        )
    scope = getattr(backend, "execution_context", None)
    device = raster_settings.bg.device
    with scope(device, execution_arch=options.execution_arch) if scope else execution_context(device):
        with execution_options(options):
            yield options


def run_with_runtime_overrides(
    backend,
    raster_settings,
    fn,
    *,
    flow: bool = False,
    coverage_contract: CoverageContract | None = None,
    options: ExecutionOptions | None = None,
):
    with runtime_overrides(
        backend,
        raster_settings,
        flow=flow,
        coverage_contract=coverage_contract,
        options=options,
    ):
        return fn()


__all__ = [
    "ExecutionOptions",
    "resolve_execution_options",
    "runtime_overrides",
    "run_with_runtime_overrides",
]
