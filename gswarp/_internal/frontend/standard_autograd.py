"""Autograd bridge for the Gaussian methods with manual backward stages."""

from __future__ import annotations

import torch

from gswarp._internal.api.validation import SplitSH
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
    sh_dc = None
    if isinstance(sh, SplitSH):
        sh_dc, sh = sh
        if raster_settings.sh_degree == 0:
            # Keep the zero-gradient edge on the caller device. A cross-device
            # boundary or saved-tensor hook only needs an empty view of this leaf.
            sh = sh[:, :0]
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
        sh_dc,
        settings=raster_settings,
    )


def _active_sh(dc, harmonics, degree):
    if dc is None:
        return harmonics
    # Keep the DC storage contract at degree zero too. The higher leaf is already
    # an empty view; treating DC as a combined table would add an index axis and
    # break native shared views whose allocation has shape (N,) of vec3.
    return SplitSH(dc, harmonics)


def _forward(plan, settings, options, means, colors, opacities, scales, rotations, cov, sh):
    args = common.raster_forward_args(settings, means, colors, opacities, scales, rotations, cov, sh)
    if plan.spec.filtering == "mip":
        args += (settings.filter_variance,)
    return common.run_typed_forward(plan, args, options)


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
        sh_dc,
        raster_settings,
        execution_options,
    ):
        active_sh = _active_sh(sh_dc, sh, raster_settings.sh_degree)
        result = _forward(
            plan, raster_settings, execution_options, means3D, colors_precomp, opacities, scales, rotations,
            cov3Ds_precomp, active_sh,
        )
        if getattr(plan.stages.backward, "accepts_missing_grads", False) or (
            execution_options.target.arch == "cuda" and "optional_output_grads" in plan.capabilities
        ):
            ctx.set_materialize_grads(False)
        backward = plan.stages.backward
        ctx.input_grads = None
        if getattr(backward, "accepts_input_grad_mask", False):
            ctx.input_grads = ctx.needs_input_grad[1:9]
            prepare = getattr(backward, "prepare_input_grads", None)
            if prepare is not None:
                ctx.input_grads = prepare(ctx.input_grads, active_sh, colors_precomp, scales, cov3Ds_precomp,
                                          raster_settings.sh_degree)
        ctx.plan = plan
        ctx.raster_settings = raster_settings
        ctx.execution_options = execution_options
        ctx.num_rendered = result.num_rendered
        state_tensors, owns_outputs = plan.backend.save_autograd_state(ctx, result.state)
        ctx.save_for_backward(
            colors_precomp,
            opacities,
            means3D,
            scales,
            rotations,
            cov3Ds_precomp,
            result.radii,
            sh,
            sh_dc,
            result.alpha,
            *state_tensors,
        )
        return common.raster_autograd_outputs(result, owns_outputs=owns_outputs)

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
            sh_dc,
            alpha,
            *state_tensors,
        ) = ctx.saved_tensors

        higher = sh
        sh = _active_sh(sh_dc, higher, raster_settings.sh_degree)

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

        def replay():
            return _forward(
                plan, raster_settings, ctx.execution_options, means3D, colors_precomp, opacities,
                scales, rotations, cov3Ds_precomp, sh,
            ).state

        with plan.backend.backward_state(ctx, state_tensors, means3D.shape[0] > 0, replay) as state:
            grads = common.run_typed_backward(
                plan, args, ctx.execution_options,
                state, input_grads=ctx.input_grads,
            )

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

        grad_dc = None
        if isinstance(grad_sh, SplitSH):
            grad_dc, grad_sh = grad_sh
        elif sh_dc is not None:
            # Degree zero depends only on DC. Materialize the higher leaf gradient on its owner.
            grad_dc = grad_sh
            grad_sh = torch.zeros_like(higher) if ctx.needs_input_grad[3] else None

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
            grad_dc,
            None,
            None,
        )


__all__ = ["rasterize_gaussians"]
