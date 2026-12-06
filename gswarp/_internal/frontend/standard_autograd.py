"""Autograd bridge for the Gaussian methods with manual backward stages."""

from __future__ import annotations

import torch

from gswarp._internal.frontend import common


def rasterize_gaussians(
    plan,
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
):
    return common.apply_raster(
        _RasterizeGaussians,
        plan,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        settings=raster_settings,
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        plan,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        execution_options,
    ):
        args = common.raster_forward_args(
            raster_settings, means3D, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, sh
        )

        if plan.spec.filtering == "mip":
            args += (raster_settings.filter_variance,)

        result = common.run_typed_forward(plan, raster_settings, args, options=execution_options)

        if getattr(plan.stages.backward, "accepts_missing_grads", False) or (
            execution_options.target.arch == "cuda" and "optional_output_grads" in plan.capabilities
        ):
            ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.raster_settings = raster_settings
        ctx.execution_options = execution_options
        ctx.num_rendered = result.num_rendered
        # Save Torch values through autograd. A backend may also own private
        # device buffers for this forward (or supply all tensors for pack hooks).
        tensor_state = getattr(plan.backend, "TENSOR_FORWARD_STATE", False)
        state_tensors = result.state if tensor_state and result.state is not None else ()
        checkpoint = getattr(state_tensors, "device_checkpoint", None)
        if checkpoint is not None:
            ctx.device_checkpoint = checkpoint
            state_tensors = state_tensors._replace(device_checkpoint=None)
        ctx.forward_state = None if tensor_state else result.state
        ctx.save_for_backward(
            colors_precomp,
            opacities,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            result.radii,
            sh,
            result.alpha,
            *state_tensors,
        )
        return common.raster_autograd_outputs(result, owns_outputs=ctx.forward_state is not None)

    @staticmethod
    def backward(
        ctx,
        grad_color,
        grad_radii,
        grad_depth,
        grad_alpha,
        grad_proj_2D,
        grad_conic_2D,
        grad_conic_2D_inv,
        *grad_aux,
    ):
        plan = ctx.plan
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        (
            colors_precomp,
            opacities,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            radii,
            sh,
            alpha,
            *state_tensors,
        ) = ctx.saved_tensors

        empty_buffer = torch.empty((0,), dtype=torch.uint8, device=means3D.device)

        args = (
            raster_settings.bg,
            means3D,
            radii,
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
            grad_color,
            grad_depth,
            grad_alpha,
            grad_proj_2D,
            grad_conic_2D,
            grad_conic_2D_inv,
            *grad_aux,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            empty_buffer,
            num_rendered,
            empty_buffer,
            empty_buffer,
            alpha,
        )

        if plan.flow:
            args += (raster_settings.enable_flow_grad,)

        state = plan.state_schema(*state_tensors) if state_tensors else ctx.forward_state
        checkpoint = getattr(ctx, "device_checkpoint", None)
        if checkpoint is not None:
            state = state._replace(device_checkpoint=checkpoint)
        mip = plan.spec.filtering == "mip"
        if state is None and means3D.shape[0] and (mip or ctx.execution_options.backward_mode == "deterministic"):
            # Rebuild released Warp state with the same projection and reduction order.
            replay_args = common.raster_forward_args(
                raster_settings, means3D, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, sh
            )
            if mip:
                replay_args += (raster_settings.filter_variance,)
            replay = common.run_typed_forward(plan, raster_settings, replay_args, options=ctx.execution_options)
            state = replay.state
            del replay
        try:
            grads = common.run_typed_backward(
                plan, raster_settings, args, ctx.execution_options,
                state, input_grads=ctx.needs_input_grad[1:9],
            )
        finally:
            # Arbitrary autograd context attributes are not released by PyTorch.
            ctx.forward_state = None
        if checkpoint is not None and not torch._C._autograd._get_current_graph_task_keep_graph():
            ctx.device_checkpoint = None

        (
            grad_means2D,
            grad_colors_precomp,
            grad_opacities,
            grad_means3D,
            grad_cov3Ds_precomp,
            grad_sh,
            grad_scales,
            grad_rotations,
        ) = grads

        return (
            None,
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
            None,
        )


__all__ = ["rasterize_gaussians"]
