"""Shared frontend helpers."""

from __future__ import annotations

from gswarp._stream import execution_context
from gswarp._internal.backends.select import resolve_backend
from gswarp._internal.api.runtime_context import resolve_execution_options, run_with_runtime_overrides
from gswarp._internal.methods.pipeline import execute_typed_forward


def plan_for(method):
    return resolve_backend(method)


def backend_for(method):
    """Compatibility helper for public runtime-control accessors."""
    return plan_for(method).backend


def raster_forward_args(raster_settings, means3D, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, sh):
    return (
        raster_settings.bg,
        means3D,
        colors_precomp,
        opacities,
        scales,
        rotations,
        raster_settings.scale_modifier,
        cov3Ds_precomp,
        raster_settings.viewmatrix,
        raster_settings.projmatrix,
        raster_settings.tanfovx,
        raster_settings.tanfovy,
        raster_settings.image_height,
        raster_settings.image_width,
        sh,
        raster_settings.sh_degree,
        raster_settings.campos,
        raster_settings.prefiltered,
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


def raster_autograd_outputs(result):
    # PyTorch attaches the custom grad_fn to the returned Tensor objects.
    # State and Warp descriptors own the original tensors. Give the graph
    # separate Tensor objects over the same storage to avoid ctx -> output -> ctx.
    return (
        result.color.detach(),
        result.radii,
        result.depth.detach(),
        result.alpha.detach(),
        result.proj_2d.detach(),
        result.conic_2d.detach(),
        result.conic_2d_inv.detach(),
    )


def adapt_outputs(plan, outputs, meta_type=None):
    return plan.output_adapter(outputs, meta_type)


def mark_visible(plan, positions, raster_settings):
    with execution_context(positions.device):
        return plan.stages.mark_visible(
            positions,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
        )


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
