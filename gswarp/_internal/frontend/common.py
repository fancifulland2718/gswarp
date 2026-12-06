"""Shared frontend helpers."""

from __future__ import annotations

from copy import copy
from dataclasses import is_dataclass, replace

from gswarp._stream import execution_context
from gswarp._internal.backends.dsl import warp_storage_device
from gswarp._internal.backends.select import resolve_backend
from gswarp._internal.api.runtime_context import resolve_execution_options, run_with_runtime_overrides
from gswarp._internal.methods.pipeline import execute_typed_forward


def plan_for(method):
    return resolve_backend(method)


def backend_for(method):
    """Compatibility helper for public runtime-control accessors."""
    return plan_for(method).backend


def apply_raster(function, plan, *inputs, settings):
    """Transfer at the operator boundary so autograd owns the copies and their adjoints."""
    source = inputs[0].device
    target = getattr(plan.backend, "eager_storage_device", warp_storage_device)(source)
    if target == source:
        return function.apply(plan, *inputs, settings)
    camera = {name: getattr(settings, name).to(target) for name in ("bg", "viewmatrix", "projmatrix", "campos")}
    if hasattr(settings, "_replace"):
        settings = settings._replace(**camera)
    elif is_dataclass(settings):
        settings = replace(settings, **camera)
    else:
        settings = copy(settings)
        for name, value in camera.items():
            setattr(settings, name, value)
    outputs = function.apply(plan, *(t.to(target) for t in inputs), settings)
    return tuple(t.to(source) for t in outputs)


def raster_forward_args(raster_settings, means3D, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, sh):
    return (
        raster_settings.bg, means3D, colors_precomp, opacities, scales, rotations,
        raster_settings.scale_modifier, cov3Ds_precomp, raster_settings.viewmatrix,
        raster_settings.projmatrix, raster_settings.tanfovx, raster_settings.tanfovy,
        raster_settings.image_height, raster_settings.image_width, sh, raster_settings.sh_degree,
        raster_settings.campos, raster_settings.prefiltered,
    )


def run_typed_forward(plan, raster_settings, args, *, options=None):
    if options is None:
        options = resolve_execution_options(
            plan.backend,
            raster_settings,
            flow=plan.flow,
            coverage_contract=plan.spec.coverage,
        )
    result = run_with_runtime_overrides(
        plan.backend,
        raster_settings,
        lambda: execute_typed_forward(plan, args),
        flow=plan.flow,
        options=options,
    )
    return result, options


def run_typed_backward(plan, raster_settings, args, options, forward_state, *, input_grads=None):
    kwargs = {"forward_state": forward_state}
    if input_grads is not None and getattr(plan.stages.backward, "accepts_input_grad_mask", False):
        kwargs["input_grads"] = input_grads
    return run_with_runtime_overrides(
        plan.backend,
        raster_settings,
        lambda: plan.stages.backward(*args, **kwargs),
        flow=plan.flow,
        options=options,
    )


def raster_autograd_outputs(result, *, owns_outputs):
    values = (result.color, result.depth, result.alpha, result.proj_2d,
              result.conic_2d, result.conic_2d_inv, *result.aux)
    if owns_outputs:
        # An opaque forward state or launch descriptor can own Tensor objects.
        # Return views over the same storage to avoid ctx -> output -> ctx.
        values = tuple(value.detach() for value in values)
    return (values[0], result.radii, *values[1:])


def adapt_outputs(plan, outputs, meta_type=None):
    return plan.output_adapter(outputs, meta_type)


def mark_visible(plan, positions, raster_settings):
    source = positions.device
    target = getattr(plan.backend, "eager_storage_device", warp_storage_device)(source)
    view, proj = raster_settings.viewmatrix, raster_settings.projmatrix
    if target != source:
        positions, view, proj = (t.to(target) for t in (positions, view, proj))
    with getattr(plan.backend, "execution_context", execution_context)(target):
        visible = plan.stages.mark_visible(positions, view, proj)
        return visible if source == target else visible.to(source)


__all__ = [
    "adapt_outputs",
    "backend_for",
    "mark_visible",
    "plan_for",
    "raster_autograd_outputs",
    "raster_forward_args",
    "run_typed_backward",
    "run_typed_forward",
]
