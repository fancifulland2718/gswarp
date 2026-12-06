"""Bind registered raster methods to one selected DSL provider."""

from __future__ import annotations

from functools import lru_cache
import importlib
import os
from collections.abc import Callable, Mapping
from typing import Any

from gswarp._internal.api.outputs import pack_flow_outputs, pack_standard_outputs
from gswarp._internal.backends.dsl import selected_dsl
from gswarp._internal.methods.registry import METHODS, get_method
from gswarp._internal.methods.contracts import resolve_input_adapter
from gswarp._internal.methods.spec import MethodPlan, MethodSpec, MethodStages


_PROVIDERS = {
    "warp": {
        "baseline_3dgs": "backend_3dgs",
        "flow_aux": "backend_3dgs_flow",
        "generated_3dgs": "backend_generated_3dgs",
        "mip_3dgs": "backend_mip_3dgs",
        "twodgs": "backend_2dgs",
    },
    "forge": {
        "baseline_3dgs": "standard",
        "flow_aux": "flow",
        "generated_3dgs": "standard",
        "mip_3dgs": "mip",
        "twodgs": "backend_2dgs",
    },
}


def _standard_output_adapter(outputs: tuple[Any, ...], meta_type: type[Any]):
    return pack_standard_outputs(outputs, meta_type)


def _flow_output_adapter(outputs: tuple[Any, ...], _meta_type: type[Any] | None = None):
    return pack_flow_outputs(outputs)


def _backend_mode() -> str:
    mode = os.environ.get("GSWARP_WARP_BACKEND", "auto").strip().lower()
    if mode not in {"auto", "stable", "advanced"}:
        raise RuntimeError("GSWARP_WARP_BACKEND must be one of 'auto', 'stable', or 'advanced'")
    return mode


def _validate_stage_contract(spec: MethodSpec):
    """Check custom stage combinations against the implemented method contracts."""
    fields = ("output_mode", "primitive", "projection", "filtering", "appearance", "pre_adapter")
    registered = METHODS.get(spec.name)
    candidates = (registered,) if registered is not None else METHODS.values()
    if any(all(getattr(spec, field) == getattr(method, field) for field in fields) for method in candidates):
        return
    raise RuntimeError(f"Method {spec.name!r} has no matching stage implementation")


def _required_capabilities(spec: MethodSpec) -> frozenset[str]:
    required = spec.required_capabilities
    if spec.requires_advanced_warp:
        required = required | frozenset({"advanced_warp"})
    return required


def build_method_plan(
    spec: MethodSpec,
    backend: Any,
    *,
    stage_overrides: Mapping[str, Callable[..., Any]] | None = None,
) -> MethodPlan:
    """Compose one immutable plan from an implemented backend protocol.

    ``stage_overrides`` is internal and test-oriented: future method builders can
    replace one compatible stage while retaining the remaining bindings.
    """
    _validate_stage_contract(spec)
    flow = spec.output_mode == "flow_flat"
    capabilities = frozenset(getattr(backend, "BACKEND_CAPABILITIES", ()))
    missing = _required_capabilities(spec) - capabilities
    if missing:
        raise RuntimeError(
            f"Backend for method {spec.name!r} lacks required capabilities: {sorted(missing)!r}"
        )

    defaults = {
        "empty_forward": backend.empty_forward_stage,
        "preprocess": backend.preprocess_stage,
        "features": backend.feature_stage,
        "binning": backend._build_binning_state,
        "render": backend.render_stage,
        "build_state": backend.build_state_stage,
        "backward": backend.rasterize_gaussians_flow_backward_typed if flow else backend.rasterize_gaussians_backward_typed,
        "mark_visible": backend.mark_visible,
    }
    if stage_overrides is not None:
        unknown = set(stage_overrides) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown method-stage overrides: {sorted(unknown)!r}")
        defaults.update(stage_overrides)

    return MethodPlan(
        spec=spec,
        backend=backend,
        input_adapter=resolve_input_adapter(spec.pre_adapter),
        stages=MethodStages(**defaults),
        output_adapter=_flow_output_adapter if flow else _standard_output_adapter,
        capabilities=capabilities,
        flow=flow,
    )


@lru_cache(maxsize=None)
def _resolve_registered_plan(method_name: str, mode: str, dsl: str) -> MethodPlan:
    method = get_method(method_name)
    module_name = _PROVIDERS[dsl].get(method.name)
    if module_name is None:
        raise NotImplementedError(f"{dsl} does not implement {method.name!r}")
    stable = importlib.import_module(f"gswarp._internal.backends.{dsl}.{module_name}")
    if dsl == "forge" or mode == "stable":
        return build_method_plan(method, stable)

    from gswarp._internal.backends.warp.advanced import resolve_advanced_backend

    advanced, unavailable_reason = resolve_advanced_backend(method, automatic=mode == "auto")
    if advanced is not None:
        try:
            return build_method_plan(method, advanced)
        except RuntimeError as exc:
            unavailable_reason = str(exc)
            if mode == "advanced":
                raise
    if mode == "advanced":
        raise RuntimeError(
            f"Advanced Warp backend unavailable for method {method.name!r}: "
            f"{unavailable_reason or 'unknown reason'}"
        )
    return build_method_plan(method, stable)


def resolve_backend(method: str | MethodSpec) -> MethodPlan:
    """Resolve a registered method to one cached immutable execution plan."""
    registered = get_method(method)
    dsl = selected_dsl()
    return _resolve_registered_plan(registered.name, _backend_mode() if dsl == "warp" else "", dsl)


def clear_method_plan_cache() -> None:
    _resolve_registered_plan.cache_clear()


__all__ = ["build_method_plan", "clear_method_plan_cache", "resolve_backend"]
