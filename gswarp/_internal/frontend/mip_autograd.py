"""Autograd surface for the Mip-Splatting rasterizer provider."""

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
    return _MipWarpRasterizeGaussians.apply(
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
    )


class _MipWarpRasterizeGaussians(torch.autograd.Function):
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
    ):
        args = common.raster_forward_args(
            raster_settings, means3D, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, sh
        ) + (raster_settings.filter_variance,)
        result, execution_options = common.run_typed_forward(plan, raster_settings, args)
        if getattr(plan.stages.backward, "accepts_missing_grads", False):
            ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.raster_settings = raster_settings
        ctx.execution_options = execution_options
        ctx.num_rendered = result.num_rendered
        ctx.forward_state = result.state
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
        )
        return common.raster_autograd_outputs(result)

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
    ):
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
        ) = ctx.saved_tensors
        raster_settings = ctx.raster_settings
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
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            empty_buffer,
            ctx.num_rendered,
            empty_buffer,
            empty_buffer,
            alpha,
        )
        state = ctx.forward_state
        if state is None and means3D.shape[0]:
            # A retained graph has released its typed state. The raw fallback
            # rebuilds unfiltered geometry; replay this graph's Mip plan instead.
            replay_args = common.raster_forward_args(
                raster_settings, means3D, colors_precomp, opacities, scales, rotations, cov3Ds_precomp, sh
            ) + (raster_settings.filter_variance,)
            result, _ = common.run_typed_forward(
                ctx.plan, raster_settings, replay_args, options=ctx.execution_options
            )
            state = result.state
            del result

        try:
            grads = common.run_typed_backward(
                ctx.plan,
                raster_settings,
                args,
                ctx.execution_options,
                state,
                input_grads=ctx.needs_input_grad[1:9],
            )
        finally:
            ctx.forward_state = None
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
        )


__all__ = ["rasterize_gaussians"]
