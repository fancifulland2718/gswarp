"""Shared typed forward pipeline for registered Gaussian methods."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

from gswarp._internal.methods.results import ForwardResult, RenderStageResult
from gswarp._internal.methods.contracts import RasterPipelineInputs


def execute_typed_forward(plan, args: tuple[Any, ...]) -> ForwardResult:
    """Execute one method plan without bypassing its replaceable stages."""

    inputs = plan.input_adapter(args)
    if inputs.means3d.ndim != 2 or inputs.means3d.shape[1] != 3:
        raise ValueError("means3D must have dimensions (num_points, 3)")
    if inputs.means3d.shape[0] == 0:
        return plan.stages.empty_forward(inputs)

    prepare_scope = getattr(plan.backend, "forward_scope", None)
    with prepare_scope(plan, inputs) if prepare_scope is not None else nullcontext() as scope:
        result = _execute_stages(plan, inputs)
        return scope.finish(result) if scope is not None else result


def _execute_stages(plan, inputs):
    preprocess, binning = plan.stages.preprocess, plan.stages.binning
    pair = getattr(plan.backend, "PROJECT_AND_BIN", None)
    if pair is not None and preprocess is pair[0] and binning is pair[1]:
        preprocess_outputs, binning_state = pair[2](inputs)
    else:
        preprocess_outputs = preprocess(inputs)
        binning_state = binning(preprocess_outputs, inputs.image_height, inputs.image_width)
    render_result = plan.stages.render(
        inputs,
        preprocess_outputs,
        binning_state,
        plan.stages.features(inputs, preprocess_outputs),
    )
    if not isinstance(render_result, RenderStageResult):
        raise TypeError("method render stage must return RenderStageResult")

    state = plan.stages.build_state(preprocess_outputs, binning_state, render_result)
    return ForwardResult(
        num_rendered=binning_state.num_rendered,
        color=render_result.color,
        depth=render_result.depth,
        alpha=render_result.alpha,
        radii=preprocess_outputs.radii,
        proj_2d=preprocess_outputs.proj_2d,
        conic_2d=preprocess_outputs.conic_2d,
        conic_2d_inv=preprocess_outputs.conic_2d_inv,
        state=state,
        aux=render_result.aux,
    )


__all__ = ["RasterPipelineInputs", "execute_typed_forward"]
