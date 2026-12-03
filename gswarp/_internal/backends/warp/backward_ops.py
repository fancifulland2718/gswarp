from __future__ import annotations

from typing import Any

import torch
import warp as wp

from ...._tuning import (
    normalize_device as _normalize_runtime_device,
    query_device_info as _query_runtime_device_info,
    query_sm_properties as _query_sm_properties,
    register_kernel_class as _register_kernel_class,
    get_tuned_block_dim,
    initialize_tuning as _tuning_initialize,
    FAMILY_COMPUTE,
    FAMILY_WARP_SPECIALIZED,
)
from ...._stream import (
    TransientLaunchArrayScope,
    set_launch_params,
    torch_launch_array,
)

from .constants import BLOCK_X, BLOCK_Y, NUM_CHANNELS
from . import runtime as _runtime
from .memory import (
    _C4_LAUNCH_CACHE_ACCUM,
    _C4_LAUNCH_CACHE_BWD_FUSED_PREPROCESS,
    _C4_LAUNCH_CACHE_COV2D,
    _C4_LAUNCH_CACHE_COV3D,
    _C4_LAUNCH_CACHE_PROJ_MEANS,
    _C4_LAUNCH_CACHE_RENDER_BWD,
    _C4_LAUNCH_CACHE_SH,
    _C4_LAUNCH_CACHE_SH_V3,
)
from .packing import _unpack_forward_aux_buffers
from .preprocess_ops import _compute_cov3d_from_scale_rotation_warp, _compute_rgb_from_sh_warp, preprocess_gaussians
from .binning_ops import _build_binning_state
from .render_ops import _render_tiles_warp
from .backward_kernels import (
    _backward_cov2d_warp_kernel,
    _backward_cov3d_from_scale_rotation_warp_kernel,
    _backward_projected_means_warp_kernel,
    _backward_render_tiles_warp32_kernel,
    _backward_rgb_from_sh_v3_warp_kernel,
    _backward_rgb_from_sh_warp_kernel,
    _fused_backward_accumulate_warp_kernel,
    _fused_backward_preprocess_accumulate_warp_kernel,
)


def _saved_launch_array(cached, tensor, dtype):
    """Reuse a contiguous Warp view when it still describes the unpacked tensor."""
    if tensor.is_contiguous() and tensor.data_ptr() == cached.ptr:
        return cached
    return torch_launch_array(tensor.contiguous(), dtype=dtype)


def _backward_rgb_from_sh_warp(
    means3D,
    campos,
    shs,
    degree,
    clamped,
    grad_color,
    radii,
    backward_interop=None,
):
    point_count = means3D.shape[0]
    # Culled points and coefficients above the active degree keep zero gradients.
    # Allocate a contiguous output even when the input is a strided SH view.
    grad_sh = shs.new_zeros(shs.shape)
    if point_count == 0 or shs.numel() == 0:
        return torch.zeros_like(means3D), grad_sh

    coeff_count = shs.shape[1]
    # L2: skip conversion when clamped already int32 (from geom_buffer unpack or SH forward)
    clamped_i32 = clamped.contiguous() if clamped.dtype == torch.int32 else clamped.to(torch.int32).contiguous()
    _dev = str(means3D.device)

    if backward_interop is None:
        _w_means = torch_launch_array(means3D.contiguous(), dtype=wp.vec3)
        _w_campos = torch_launch_array(
            campos.contiguous().reshape(-1), dtype=wp.float32
        )
        _w_clamped_forward = None
    else:
        _w_means = _saved_launch_array(backward_interop.means3d, means3D, wp.vec3)
        _w_campos = backward_interop.campos
        _w_clamped_forward = backward_interop.clamped
    _dynamic_scope = (
        TransientLaunchArrayScope() if backward_interop is not None else None
    )
    _dynamic_array = (
        _dynamic_scope.array
        if _dynamic_scope is not None
        else torch_launch_array
    )
    grad_means = torch.empty_like(means3D, memory_format=torch.contiguous_format)
    _w_grad_means = _dynamic_array(grad_means, dtype=wp.vec3)

    if degree <= 1:
        # degree 0-1: use monolithic kernel (scalar arrays, no deg 2-3 work)
        _w_shs = _dynamic_array(shs.contiguous().reshape(-1), dtype=wp.float32)
        _w_clamped = (
            _w_clamped_forward
            if _w_clamped_forward is not None
            else torch_launch_array(clamped_i32.reshape(-1), dtype=wp.int32)
        )
        _w_grad_color = _dynamic_array(
            grad_color.contiguous().reshape(-1), dtype=wp.float32
        )
        _w_grad_sh = _dynamic_array(grad_sh.reshape(-1), dtype=wp.float32)
        _inp = [_w_means, _w_campos, _w_shs, int(degree), int(coeff_count), _w_clamped, _w_grad_color]
        _out = [_w_grad_means, _w_grad_sh]
        _key = (_dev, point_count)
        _cmd = _C4_LAUNCH_CACHE_SH.get(_key)
        if _cmd is None:
            _cmd = wp.launch(kernel=_backward_rgb_from_sh_warp_kernel, dim=point_count,
                             inputs=_inp, outputs=_out, device=_dev, record_cmd=True)
            _C4_LAUNCH_CACHE_SH[_key] = _cmd
        else:
            set_launch_params(_cmd, _inp + _out)
        _cmd.launch()
    else:
        _w_shs_v3 = _dynamic_array(shs.contiguous().view(-1, 3), dtype=wp.vec3)
        _w_grad_sh_v3 = _dynamic_array(grad_sh.view(-1, 3), dtype=wp.vec3)
        _w_radii = _dynamic_array(radii.contiguous(), dtype=wp.int32)
        # M2: pass grad_color + clamped directly to kernel (avoids _masked_grad allocation)
        _w_grad_color_v3 = _dynamic_array(
            grad_color.contiguous().reshape(-1, 3), dtype=wp.vec3
        )
        _w_clamped_i32 = (
            _w_clamped_forward
            if _w_clamped_forward is not None
            else torch_launch_array(clamped_i32.reshape(-1), dtype=wp.int32)
        )
        _key = (_dev, point_count)

        _inp = [_w_means, _w_campos, _w_shs_v3, int(degree), int(coeff_count), _w_radii, _w_grad_color_v3, _w_clamped_i32]
        _out = [_w_grad_means, _w_grad_sh_v3]
        _cmd = _C4_LAUNCH_CACHE_SH_V3.get(_key)
        if _cmd is None:
            _cmd = wp.launch(kernel=_backward_rgb_from_sh_v3_warp_kernel, dim=point_count,
                             inputs=_inp, outputs=_out, device=_dev, record_cmd=True)
            _C4_LAUNCH_CACHE_SH_V3[_key] = _cmd
        else:
            set_launch_params(_cmd, _inp + _out)
        _cmd.launch()

    return grad_means, grad_sh


def _backward_cov3d_from_scale_rotation_warp(scales, scale_modifier, rotations, grad_cov3d):
    if scales.numel() == 0 or rotations.numel() == 0:
        return torch.zeros_like(scales), torch.zeros_like(rotations)

    grad_scales = torch.empty(scales.shape, dtype=scales.dtype, device=scales.device)
    grad_rot = torch.empty(rotations.shape, dtype=rotations.dtype, device=rotations.device)
    N = scales.shape[0]
    # C4: cache launch objects; tensor wrappers do not attach Warp gradients.
    _inp = [
        # C5: skip redundant .detach().contiguous()
        torch_launch_array(scales.contiguous(), dtype=wp.vec3),
        torch_launch_array(rotations.contiguous(), dtype=wp.vec4),
        float(scale_modifier),
        torch_launch_array(grad_cov3d.contiguous().reshape(-1), dtype=wp.float32),
    ]
    _out = [
        torch_launch_array(grad_scales, dtype=wp.vec3),
        torch_launch_array(grad_rot, dtype=wp.vec4),
    ]
    _key = (str(scales.device), N)
    _cmd = _C4_LAUNCH_CACHE_COV3D.get(_key)
    if _cmd is None:
        _cmd = wp.launch(kernel=_backward_cov3d_from_scale_rotation_warp_kernel, dim=N,
                         inputs=_inp, outputs=_out, device=str(scales.device), record_cmd=True)
        _C4_LAUNCH_CACHE_COV3D[_key] = _cmd
    else:
        set_launch_params(_cmd, _inp + _out)
    _cmd.launch()
    return grad_scales, grad_rot


def _render_gradient_buffers(count, device):
    widths = (2, 1, 4, NUM_CHANNELS)
    flat = torch.zeros(count * sum(widths), device=device, dtype=torch.float32)
    xy, depth, conic, feature = flat.split([count * width for width in widths])
    return xy.view(count, 2), depth, conic.view(count, 4), feature.view(count, NUM_CHANNELS)


def _backward_render_tiles_warp(
    preprocess_outputs,
    binning_state,
    feature_ptr,
    background,
    image_height,
    image_width,
    out_alpha,
    n_contrib,
    grad_color,
    grad_depth,
    grad_alpha,
    backward_interop=None,
):
    device = feature_ptr.device
    point_count = feature_ptr.shape[0]

    outputs = _render_gradient_buffers(point_count, device)
    if binning_state.num_rendered == 0:
        return outputs
    deterministic = _runtime.get_active_backward_mode() == "deterministic"
    destinations = _render_gradient_buffers(binning_state.num_rendered, device) if deterministic else outputs
    grad_points_xy, grad_depths, grad_conic_opacity, grad_feature = destinations

    # C5: preprocess outputs are already contiguous (torch.empty/zeros); skip .detach().contiguous()
    points_xy_image = preprocess_outputs.points_xy_image
    conic_opacity = preprocess_outputs.conic_opacity
    depths = preprocess_outputs.depths
    feature_ptr = feature_ptr.contiguous()
    background = background.to(dtype=torch.float32, device=device)
    ranges = binning_state.ranges.reshape(-1)
    point_list = binning_state.point_list
    out_alpha = out_alpha.reshape(-1)
    n_contrib = n_contrib.to(dtype=torch.int32, device=device).reshape(-1)

    if grad_color is None:
        grad_color = out_alpha.new_zeros((NUM_CHANNELS, image_height, image_width))
    grad_color = grad_color.contiguous().reshape(-1)

    _grid_x = int(binning_state.grid_x)
    _grid_y = (image_height + BLOCK_Y - 1) // BLOCK_Y
    _num_tiles = _grid_x * _grid_y
    _num_rendered = int(binning_state.num_rendered)

    if backward_interop is None:
        _wp_ranges = torch_launch_array(ranges, dtype=wp.int32)
        _wp_point_list = torch_launch_array(point_list, dtype=wp.int32)
        _wp_points_xy = torch_launch_array(points_xy_image, dtype=wp.vec2)
        _wp_features = torch_launch_array(feature_ptr.reshape(-1), dtype=wp.float32)
        _wp_depths = torch_launch_array(depths, dtype=wp.float32)
        _wp_conic_opacity = torch_launch_array(conic_opacity, dtype=wp.vec4)
        _wp_bg = torch_launch_array(background.reshape(-1), dtype=wp.float32)
        _wp_out_alpha = torch_launch_array(out_alpha, dtype=wp.float32)
        _wp_n_contrib = torch_launch_array(n_contrib, dtype=wp.int32)
    else:
        _wp_ranges = backward_interop.ranges
        _wp_point_list = backward_interop.point_list
        _wp_points_xy = backward_interop.points_xy
        _wp_features = _saved_launch_array(backward_interop.features, feature_ptr.view(-1), wp.float32)
        _wp_depths = backward_interop.depths
        _wp_conic_opacity = backward_interop.conic_opacity
        _wp_bg = backward_interop.background
        _wp_out_alpha = _saved_launch_array(backward_interop.out_alpha, out_alpha, wp.float32)
        _wp_n_contrib = backward_interop.n_contrib
    _dynamic_scope = (
        TransientLaunchArrayScope() if backward_interop is not None else None
    )
    _dynamic_array = (
        _dynamic_scope.array
        if _dynamic_scope is not None
        else torch_launch_array
    )
    _wp_grad_color = _dynamic_array(grad_color, dtype=wp.float32)
    compute_depth = grad_depth is not None and _runtime.get_active_compute_depth()
    # Disabled branches never read these inputs. Bind an existing descriptor
    # so neither a zero image nor another Warp wrapper is needed.
    _wp_grad_depth = (
        _dynamic_array(grad_depth.contiguous().view(-1), dtype=wp.float32)
        if compute_depth else _wp_out_alpha
    )
    _wp_grad_alpha = (
        _dynamic_array(grad_alpha.contiguous().view(-1), dtype=wp.float32)
        if grad_alpha is not None else _wp_out_alpha
    )
    _wp_grad_xy = _dynamic_array(grad_points_xy, dtype=wp.vec2)
    _wp_grad_d = _dynamic_array(grad_depths, dtype=wp.float32)
    _wp_grad_co = _dynamic_array(grad_conic_opacity, dtype=wp.vec4)
    _wp_grad_f = _dynamic_array(grad_feature, dtype=wp.vec3)

    _dim = _num_tiles * (BLOCK_X * BLOCK_Y)
    # A full tile block owns each reference slot in deterministic mode.
    _inp = [_wp_ranges, _wp_point_list, _wp_points_xy, _wp_features, _wp_depths,
            _wp_conic_opacity, _wp_bg, _wp_out_alpha, _wp_n_contrib,
            _wp_grad_color, _wp_grad_depth, _wp_grad_alpha,
            int(image_width), int(image_height), _grid_x, _num_tiles,
            int(compute_depth), int(grad_alpha is not None), int(deterministic)]
    _out = [_wp_grad_xy, _wp_grad_d, _wp_grad_co, _wp_grad_f]
    block_dim = BLOCK_X * BLOCK_Y if deterministic else 32
    _key = (block_dim, str(device), _dim)
    _cmd = _C4_LAUNCH_CACHE_RENDER_BWD.get(_key)
    if _cmd is None:
        _cmd = wp.launch(kernel=_backward_render_tiles_warp32_kernel, dim=_dim,
                         inputs=_inp, outputs=_out, device=str(device), record_cmd=True,
                         block_dim=block_dim)
        _C4_LAUNCH_CACHE_RENDER_BWD[_key] = _cmd
    else:
        set_launch_params(_cmd, _inp + _out)
    _cmd.launch()
    if deterministic:
        from .deterministic import sum_reference_gradients

        sum_reference_gradients(binning_state.point_list, destinations, outputs)
    return outputs


def _backward_projected_means_warp(means3D, radii, projmatrix, viewmatrix,       grad_mean2d, grad_proj_2d, grad_depths):
    if means3D.numel() == 0:
        return torch.zeros_like(means3D)

    out = torch.empty(means3D.shape, dtype=means3D.dtype, device=means3D.device)
    N = means3D.shape[0]
    # C4: cache launch objects; tensor wrappers do not attach Warp gradients.
    _inp = [
        # C5: skip redundant .detach().contiguous()
        torch_launch_array(means3D.contiguous(), dtype=wp.vec3),
        torch_launch_array(radii.contiguous(), dtype=wp.int32),
        torch_launch_array(projmatrix.contiguous().reshape(-1), dtype=wp.float32),
        torch_launch_array(viewmatrix.contiguous().reshape(-1), dtype=wp.float32),
        torch_launch_array(grad_mean2d.contiguous(), dtype=wp.vec2),
        torch_launch_array(grad_proj_2d.contiguous(), dtype=wp.vec2),
        torch_launch_array(grad_depths.contiguous(), dtype=wp.float32),
    ]
    _out = [torch_launch_array(out, dtype=wp.vec3)]
    _key = (str(means3D.device), N)
    _cmd = _C4_LAUNCH_CACHE_PROJ_MEANS.get(_key)
    if _cmd is None:
        _cmd = wp.launch(kernel=_backward_projected_means_warp_kernel, dim=N,
                         inputs=_inp, outputs=_out, device=str(means3D.device), record_cmd=True)
        _C4_LAUNCH_CACHE_PROJ_MEANS[_key] = _cmd
    else:
        set_launch_params(_cmd, _inp + _out)
    _cmd.launch()
    return out


def _backward_cov2d_warp(
    means3D,
    radii,
    cov3D,
    viewmatrix,
    tanfovx,
    tanfovy,
    focal_x,
    focal_y,
    grad_conic,
    grad_conic_2d,
    grad_conic_2d_inv,
    cov2d_filter_variance=0.0,
):
    grad_means = torch.zeros(means3D.shape, dtype=means3D.dtype, device=means3D.device)
    grad_cov = torch.zeros(cov3D.shape, dtype=cov3D.dtype, device=cov3D.device)
    if means3D.numel() == 0:
        return grad_means, grad_cov

    N = means3D.shape[0]
    viewmatrix = viewmatrix.contiguous()
    # C4: cache launch objects; tensor wrappers do not attach Warp gradients.
    _inp = [
        # C5: skip redundant .detach().contiguous()
        torch_launch_array(means3D.contiguous(), dtype=wp.vec3),
        torch_launch_array(radii.contiguous(), dtype=wp.int32),
        torch_launch_array(cov3D.contiguous().reshape(-1), dtype=wp.float32),
        torch_launch_array(viewmatrix.reshape(-1), dtype=wp.float32),
        float(tanfovx),
        float(tanfovy),
        float(focal_x),
        float(focal_y),
        float(cov2d_filter_variance),
        torch_launch_array(grad_conic.contiguous().reshape(-1), dtype=wp.float32),
        torch_launch_array(grad_conic_2d.contiguous().reshape(-1), dtype=wp.float32),
        torch_launch_array(grad_conic_2d_inv.contiguous().reshape(-1), dtype=wp.float32),
    ]
    _out = [
        torch_launch_array(grad_means, dtype=wp.vec3),
        torch_launch_array(grad_cov.reshape(-1), dtype=wp.float32),
    ]
    _key = (str(means3D.device), N)
    _cmd = _C4_LAUNCH_CACHE_COV2D.get(_key)
    if _cmd is None:
        _cmd = wp.launch(kernel=_backward_cov2d_warp_kernel, dim=N,
                         inputs=_inp, outputs=_out, device=str(means3D.device), record_cmd=True)
        _C4_LAUNCH_CACHE_COV2D[_key] = _cmd
    else:
        set_launch_params(_cmd, _inp + _out)
    _cmd.launch()
    return grad_means, grad_cov


def _rasterize_gaussians_backward_python(*args: Any, forward_state=None):
        (
            _background,
            means3D,
            _radii,
            _colors,
            _opacities,
            _scales,
            _rotations,
            _scale_modifier,
            _cov3D_precomp,
            _viewmatrix,
            _projmatrix,
            _tan_fovx,
            _tan_fovy,
            grad_color,
            grad_depth,
            grad_alpha,
            grad_proj_2D,
            grad_conic_2D,
            grad_conic_2D_inv,
            _sh,
            _degree,
            _campos,
            _geomBuffer,
            _num_rendered,
            _binningBuffer,
            _imgBuffer,
            _alphas,
        ) = args

        point_count = means3D.shape[0]
        device = means3D.device
        # C3: grad_means2D and grad_means3D allocated later by fused accumulation kernel
        # O3: empty_like for grads that are always overwritten before return
        grad_colors = torch.empty_like(_colors)
        grad_opacities = torch.empty_like(_opacities)
        grad_cov3D = torch.empty_like(_cov3D_precomp)
        # L1: grad_scales/grad_rotations deferred to branch interiors (saves ~7 MB @262K on fused path)
        if point_count == 0:
            grad_means2D = torch.zeros((point_count, 3), dtype=torch.float32, device=device)
            grad_means3D = torch.zeros_like(means3D)
            grad_sh = torch.empty_like(_sh)
            grad_scales = torch.zeros_like(_scales)
            grad_rotations = torch.zeros_like(_rotations)
            return grad_means2D, grad_colors, grad_opacities, grad_means3D, grad_cov3D, grad_sh, grad_scales, grad_rotations

        image_height, image_width = (_alphas if grad_color is None else grad_color).shape[-2:]
        if forward_state is None:
            cached_forward_state = _unpack_forward_aux_buffers(
                _geomBuffer, _binningBuffer, _imgBuffer, _num_rendered, image_height, image_width
            )
        else:
            cached_forward_state = (
                forward_state.preprocess,
                forward_state.binning,
                forward_state.n_contrib,
            )
        backward_interop = (
            None if forward_state is None else forward_state.backward_interop
        )
        render_backward_interop = (
            None if backward_interop is None else backward_interop.render
        )
        preprocess_backward_interop = (
            None if backward_interop is None else backward_interop.preprocess
        )

        if cached_forward_state is not None:
            preprocess_outputs, binning_state, n_contrib = cached_forward_state
            backward_radii = _radii
            cov3d_all = (
                _cov3D_precomp if forward_state is not None and _cov3D_precomp.numel()
                else preprocess_outputs.cov3d_all
            )
        else:
            # Only the cov3d source differs between precomp and scale/rotation paths
            if _cov3D_precomp.numel() != 0:
                cov3d_all = _cov3D_precomp
            else:
                cov3d_all = _compute_cov3d_from_scale_rotation_warp(_scales, _scale_modifier, _rotations)
            preprocess_outputs = preprocess_gaussians(
                    means3D,
                    _viewmatrix,
                    _projmatrix,
                    image_height,
                    image_width,
                    _tan_fovx,
                    _tan_fovy,
                    cov3D_precomp=cov3d_all,
                    shs=_sh.reshape(point_count, -1, NUM_CHANNELS) if _sh.numel() != 0 else None,
                    degree=_degree,
                    campos=_campos,
                    colors_precomp=_colors if _colors.numel() != 0 else None,
                    opacities=_opacities,
                    prefiltered=False,
                )
            # Build binning unconditionally 鈥?num_rendered (Python int) avoids
            # the host sync that bool((radii > 0).any()) would trigger.
            backward_radii = preprocess_outputs.radii
            binning_state = _build_binning_state(preprocess_outputs, image_height, image_width)
            # Recover n_contrib from the saved img buffer instead of re-running
            # the full forward render (which allocates unused per-pixel outputs).
            _expected_img_bytes = image_height * image_width * 4  # int32 element_size
            if _imgBuffer.numel() == _expected_img_bytes:
                n_contrib = _imgBuffer.view(torch.int32).reshape(image_height, image_width)
            else:
                n_contrib = None
        cov2d_filter_variance = float(getattr(preprocess_outputs, "cov2d_filter_variance", 0.0))

        # Precomputed RGB is a user input that saved tensor hooks may have moved.
        feature_ptr = _colors if forward_state is not None and _colors.numel() else preprocess_outputs.rgb
        # Always use the saved alpha tensor from forward.
        render_alpha = _alphas
        background_float = _background.to(dtype=torch.float32)
        # num_rendered is a Python int 鈥?no device sync.
        has_active_points = binning_state.num_rendered != 0

        has_image_grad = grad_color is not None or grad_alpha is not None or (
            grad_depth is not None and _runtime.get_active_compute_depth()
        )
        if has_active_points and has_image_grad:
            # Fallback: if n_contrib could not be recovered, re-render.
            if n_contrib is None:
                _, _, _, n_contrib, _ = _render_tiles_warp(
                        preprocess_outputs,
                        binning_state,
                        feature_ptr,
                        background_float,
                        image_height,
                        image_width,
                    )
            render_grad_points, render_grad_depths, render_grad_conic_opacity, render_grad_feature = _backward_render_tiles_warp(
                preprocess_outputs,
                binning_state,
                feature_ptr,
                background_float,
                image_height,
                image_width,
                render_alpha,
                n_contrib.reshape(image_height, image_width),
                grad_color,
                grad_depth,
                grad_alpha,
                render_backward_interop,
            )
        else:
            render_grad_points, render_grad_depths, render_grad_conic_opacity, render_grad_feature = _render_gradient_buffers(point_count, device)

        grad_proj_2d_active = grad_proj_2D
        grad_conic_2d_active = grad_conic_2D
        grad_conic_2d_inv_active = grad_conic_2D_inv
        # The geometry kernels only read these cotangents. Missing outputs can
        # share contiguous zero storage for the duration of this backward.
        if grad_conic_2D is None or grad_conic_2D_inv is None:
            zero_conic = means3D.new_zeros((point_count, 3))
            if grad_conic_2D is None:
                grad_conic_2d_active = zero_conic
            if grad_conic_2D_inv is None:
                grad_conic_2d_inv_active = zero_conic
            if grad_proj_2D is None:
                grad_proj_2d_active = zero_conic.view(-1)[:2 * point_count].view(point_count, 2)
        elif grad_proj_2D is None:
            grad_proj_2d_active = means3D.new_zeros((point_count, 2))

        focal_x = image_width / (2.0 * _tan_fovx)
        focal_y = image_height / (2.0 * _tan_fovy)

        # C6: Fuse cov2d + cov3d into single kernel when scales/rotations are available
        _use_fused_cov = (_cov3D_precomp.numel() == 0
                          and _scales.numel() != 0
                          and _rotations.numel() != 0)

        # opacity / color grads (independent of preprocess backward)
        if grad_opacities.numel() != 0:
            grad_opacities = render_grad_conic_opacity[:, 3:4]
        if grad_colors.numel() != 0:
            grad_colors = render_grad_feature.reshape_as(_colors)
        # SH backward (must run before E2 fused kernel)
        _has_sh = _sh.numel() != 0
        sh_backward_interop = preprocess_backward_interop
        if (
            sh_backward_interop is not None
            and (
                sh_backward_interop.means3d is None
                or sh_backward_interop.campos is None
                or sh_backward_interop.clamped is None
            )
        ):
            sh_backward_interop = None
        if _has_sh:
                _grad_mean_sh, grad_sh_local = _backward_rgb_from_sh_warp(
                    means3D,
                    _campos.to(device=device, dtype=torch.float32),
                    _sh.reshape(point_count, -1, NUM_CHANNELS),
                    _degree,
                    preprocess_outputs.clamped,
                    render_grad_feature,
                    _radii,
                    sh_backward_interop,
                )
                grad_sh = grad_sh_local.reshape_as(_sh)
        else:
                grad_sh = torch.empty_like(_sh)

        if _use_fused_cov:
                grad_means3D = torch.empty(means3D.shape, dtype=means3D.dtype, device=device)
                grad_means2D = torch.empty((point_count, 3), dtype=torch.float32, device=device)
                grad_scales = torch.empty(_scales.shape, dtype=_scales.dtype, device=device)
                grad_rotations = torch.empty(_rotations.shape, dtype=_rotations.dtype, device=device)
                # L3: when has_sh=False the kernel never reads grad_sh_means 鈥?reuse means3D to avoid zero alloc
                _sh_grad = _grad_mean_sh if _has_sh else means3D
                _proj_flat = _projmatrix.contiguous().reshape(-1)
                _view_flat = _viewmatrix.contiguous().reshape(-1)
                _grad_conic_2d_flat = grad_conic_2d_active.contiguous().reshape(-1)
                _grad_conic_2d_inv_flat = grad_conic_2d_inv_active.contiguous().reshape(-1)
                _cov3d_flat = cov3d_all.contiguous().reshape(-1)
                fused_preprocess_interop = preprocess_backward_interop
                if (
                    fused_preprocess_interop is not None
                    and any(
                        value is None
                        for value in (
                            fused_preprocess_interop.means3d,
                            fused_preprocess_interop.radii,
                            fused_preprocess_interop.projmatrix,
                            fused_preprocess_interop.viewmatrix,
                            fused_preprocess_interop.cov3d,
                            fused_preprocess_interop.scales,
                            fused_preprocess_interop.rotations,
                        )
                    )
                ):
                    fused_preprocess_interop = None
                if fused_preprocess_interop is None:
                    _w_means3d = torch_launch_array(
                        means3D.contiguous(), dtype=wp.vec3
                    )
                    _w_radii = torch_launch_array(
                        backward_radii.contiguous(), dtype=wp.int32
                    )
                    _w_projmatrix = torch_launch_array(
                        _proj_flat, dtype=wp.float32
                    )
                    _w_viewmatrix = torch_launch_array(
                        _view_flat, dtype=wp.float32
                    )
                    _w_cov3d = torch_launch_array(
                        _cov3d_flat, dtype=wp.float32
                    )
                    _w_scales = torch_launch_array(
                        _scales.contiguous(), dtype=wp.vec3
                    )
                    _w_rotations = torch_launch_array(
                        _rotations.contiguous(), dtype=wp.vec4
                    )
                else:
                    _w_means3d = _saved_launch_array(fused_preprocess_interop.means3d, means3D, wp.vec3)
                    _w_radii = _saved_launch_array(fused_preprocess_interop.radii, _radii, wp.int32)
                    _w_projmatrix = fused_preprocess_interop.projmatrix
                    _w_viewmatrix = fused_preprocess_interop.viewmatrix
                    _w_cov3d = fused_preprocess_interop.cov3d
                    _w_scales = _saved_launch_array(fused_preprocess_interop.scales, _scales, wp.vec3)
                    _w_rotations = _saved_launch_array(fused_preprocess_interop.rotations, _rotations, wp.vec4)
                _dynamic_scope = (
                    TransientLaunchArrayScope()
                    if fused_preprocess_interop is not None
                    else None
                )
                _dynamic_array = (
                    _dynamic_scope.array
                    if _dynamic_scope is not None
                    else torch_launch_array
                )
                _e2_inp = [
                    _w_means3d,
                    _w_radii,
                    _w_projmatrix,
                    _w_viewmatrix,
                    _dynamic_array(render_grad_points, dtype=wp.vec2),
                    _dynamic_array(
                        grad_proj_2d_active.contiguous(), dtype=wp.vec2
                    ),
                    _dynamic_array(render_grad_depths, dtype=wp.float32),
                    _w_cov3d,
                    float(_tan_fovx),
                    float(_tan_fovy),
                    float(focal_x),
                    float(focal_y),
                    float(cov2d_filter_variance),
                    _dynamic_array(render_grad_conic_opacity, dtype=wp.vec4),
                    _dynamic_array(_grad_conic_2d_flat, dtype=wp.float32),
                    _dynamic_array(_grad_conic_2d_inv_flat, dtype=wp.float32),
                    _w_scales,
                    _w_rotations,
                    float(_scale_modifier),
                    _dynamic_array(_sh_grad, dtype=wp.vec3),
                    int(_has_sh),
                    _dynamic_array(render_grad_points, dtype=wp.vec2),
                ]
                _e2_out = [
                    _dynamic_array(grad_means3D, dtype=wp.vec3),
                    _dynamic_array(grad_means2D, dtype=wp.vec3),
                    _dynamic_array(grad_scales, dtype=wp.vec3),
                    _dynamic_array(grad_rotations, dtype=wp.vec4),
                ]
                _e2_key = (str(device), point_count, int(_has_sh))
                _e2_cmd = _C4_LAUNCH_CACHE_BWD_FUSED_PREPROCESS.get(_e2_key)
                if _e2_cmd is None:
                    _e2_cmd = wp.launch(kernel=_fused_backward_preprocess_accumulate_warp_kernel, dim=point_count,
                                        inputs=_e2_inp, outputs=_e2_out, device=str(device), record_cmd=True,
                                        block_dim=get_tuned_block_dim("backward_preprocess", device))
                    _C4_LAUNCH_CACHE_BWD_FUSED_PREPROCESS[_e2_key] = _e2_cmd
                else:
                    set_launch_params(_e2_cmd, _e2_inp + _e2_out)
                _e2_cmd.launch()
        else:
                _grad_projected = _backward_projected_means_warp(
                    means3D,
                    backward_radii,
                    _projmatrix,
                    _viewmatrix,
                    render_grad_points,
                    grad_proj_2d_active,
                    render_grad_depths,
                )
                _grad_means_cov, grad_cov_from_cov2d = _backward_cov2d_warp(
                    means3D,
                    backward_radii,
                    cov3d_all,
                    _viewmatrix,
                    _tan_fovx,
                    _tan_fovy,
                    focal_x,
                    focal_y,
                    render_grad_conic_opacity[:, :3],
                    grad_conic_2d_active,
                    grad_conic_2d_inv_active,
                    cov2d_filter_variance,
                )

                # C3: Fused accumulation 鈥?replaces 2 torch.zeros + 3 torch.add + 1 slice-assign
                grad_means3D = torch.empty(means3D.shape, dtype=means3D.dtype, device=device)
                grad_means2D = torch.empty((point_count, 3), dtype=torch.float32, device=device)
                _sh_grad_input = _grad_mean_sh if _has_sh else _grad_projected
                # C4: cache launch objects; tensor wrappers remain call-scoped.
                _acc_inp = [
                    torch_launch_array(_grad_projected, dtype=wp.vec3),
                    torch_launch_array(_grad_means_cov, dtype=wp.vec3),
                    torch_launch_array(_sh_grad_input, dtype=wp.vec3),
                    int(_has_sh),
                    torch_launch_array(render_grad_points, dtype=wp.vec2),
                ]
                _acc_out = [
                    torch_launch_array(grad_means3D, dtype=wp.vec3),
                    torch_launch_array(grad_means2D, dtype=wp.vec3),
                ]
                _acc_key = (str(device), point_count, int(_has_sh))
                _acc_cmd = _C4_LAUNCH_CACHE_ACCUM.get(_acc_key)
                if _acc_cmd is None:
                    _acc_cmd = wp.launch(kernel=_fused_backward_accumulate_warp_kernel, dim=point_count,
                                         inputs=_acc_inp, outputs=_acc_out, device=str(device), record_cmd=True)
                    _C4_LAUNCH_CACHE_ACCUM[_acc_key] = _acc_cmd
                else:
                    set_launch_params(_acc_cmd, _acc_inp + _acc_out)
                _acc_cmd.launch()

                # L1: allocate grad_scales/grad_rotations per-branch
                if _cov3D_precomp.numel() != 0:
                    grad_cov3D = grad_cov_from_cov2d
                    grad_scales = torch.zeros_like(_scales)
                    grad_rotations = torch.zeros_like(_rotations)
                elif _scales.numel() != 0 and _rotations.numel() != 0:
                    grad_scales, grad_rotations = _backward_cov3d_from_scale_rotation_warp(
                        _scales,
                        _scale_modifier,
                        _rotations,
                        grad_cov_from_cov2d,
                    )
                else:
                    grad_scales = torch.zeros_like(_scales)
                    grad_rotations = torch.zeros_like(_rotations)

        return grad_means2D, grad_colors, grad_opacities, grad_means3D, grad_cov3D, grad_sh, grad_scales, grad_rotations


def rasterize_gaussians_backward(*args: Any):
    _runtime._require_warp()
    return _rasterize_gaussians_backward_python(*args)


def rasterize_gaussians_backward_typed(*args: Any, forward_state):
    _runtime._require_warp()
    return _rasterize_gaussians_backward_python(*args, forward_state=forward_state)


# An overridden backward stage retains PyTorch's dense-zero input convention
# unless that callable also supports absent output gradients.
rasterize_gaussians_backward_typed.accepts_missing_grads = True

__all__ = [
    "rasterize_gaussians_backward",
    "rasterize_gaussians_backward_typed",
    "_rasterize_gaussians_backward_python",
]
