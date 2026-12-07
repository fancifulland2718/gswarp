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
from .rgb_schedule import select_rgb_launch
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
from ...api.validation import SplitSH
from .preprocess_ops import _compute_cov3d_from_scale_rotation_warp, _compute_rgb_from_sh_warp, _sh_rows, preprocess_gaussians
from .binning_ops import _build_binning_state
from .render_ops import _render_tiles_warp
from .backward_kernels import (
    _backward_cov2d_warp_kernel,
    _backward_cov3d_from_scale_rotation_warp_kernel,
    _backward_projected_means_warp_kernel,
    _backward_render_tiles_warp32_kernel,
    _backward_render_rgb_packed_kernel,
    _backward_render_tiles_rgb_kernel,
    _backward_rgb_from_sh_warp_kernel,
    _render_adjoint_kernel,
    _sh_adjoint_kernel,
    _fused_backward_accumulate_warp_kernel,
    _fused_backward_preprocess_accumulate_warp_kernel,
)


def _saved_launch_array(cached, tensor, dtype):
    """Reuse a contiguous Warp view when it still describes the unpacked tensor."""
    # A Warp array exposes ptr, its packed launch descriptor exposes data.
    ptr = cached.ptr if isinstance(cached, wp.array) else cached.data
    if tensor.is_contiguous() and tensor.data_ptr() == ptr:
        return cached
    return torch_launch_array(tensor.contiguous(), dtype=dtype)


def _zero_sh_grad(sh):
    if isinstance(sh, SplitSH):
        return SplitSH(torch.zeros_like(sh.dc), torch.zeros_like(sh.rest))
    return torch.zeros_like(sh)


def _backward_rgb_from_sh_warp(
    means3D,
    campos,
    shs,
    degree,
    clamped,
    grad_color,
    radii,
    backward_interop=None,
    *,
    need_coefficients=True,
    need_position=True,
):
    point_count = means3D.shape[0]
    # Culled points and coefficients above the active degree keep zero gradients.
    # Allocate a contiguous output even when the input is a strided SH view.
    split = isinstance(shs, SplitSH)
    harmonics = shs.rest if split else shs
    grad_sh = harmonics.new_zeros(harmonics.shape) if need_coefficients else harmonics.new_empty((0, 3))
    grad_dc = shs.dc.new_zeros(shs.dc.shape) if split and need_coefficients else None
    if point_count == 0 or (not split and harmonics.numel() == 0):
        result = SplitSH(grad_dc, grad_sh) if grad_dc is not None else grad_sh
        return torch.zeros_like(means3D), result

    coeff_count = harmonics.shape[1] + int(split)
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
    grad_means = (torch.empty_like(means3D, memory_format=torch.contiguous_format)
                  if need_position else means3D.new_empty((0, 3)))
    _w_grad_means = _dynamic_array(grad_means, dtype=wp.vec3)

    if not split and degree <= 1 and need_coefficients and need_position:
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
        _w_grad_sh_v3 = _dynamic_array(grad_sh.view(-1, 3), dtype=wp.vec3)
        # Only the view-direction derivative reads the input coefficients.
        _w_shs_v3 = (_dynamic_array(harmonics.contiguous().view(-1, 3), dtype=wp.vec3)
                     if need_position else _w_grad_sh_v3)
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
        _key = (_dev, point_count, need_position, need_coefficients, split)
        _inp = [_w_means, _w_campos, _w_shs_v3, int(degree), int(coeff_count), _w_radii,
                _w_grad_color_v3, _w_clamped_i32]
        dc_output = _dynamic_array(grad_dc.view(-1, 3), dtype=wp.vec3) if grad_dc is not None else _w_grad_sh_v3
        _out = [_w_grad_means, _w_grad_sh_v3, dc_output]
        _cmd = _C4_LAUNCH_CACHE_SH_V3.get(_key)
        if _cmd is None:
            kernel = _sh_adjoint_kernel(need_position, need_coefficients, split)
            _cmd = wp.launch(kernel=kernel, dim=point_count,
                             inputs=_inp, outputs=_out, device=_dev, record_cmd=True)
            _C4_LAUNCH_CACHE_SH_V3[_key] = _cmd
        else:
            set_launch_params(_cmd, _inp + _out)
        _cmd.launch()

    return grad_means, SplitSH(grad_dc, grad_sh) if grad_dc is not None else grad_sh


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


def _render_gradient_buffers(count, device, *, write_footprint=True, write_features=True):
    footprint_count = count if write_footprint else 0
    sizes = (2 * footprint_count, footprint_count, 4 * footprint_count,
             count * NUM_CHANNELS if write_features else 0)
    flat = torch.zeros(sum(sizes), device=device, dtype=torch.float32)
    xy, depth, conic, feature = flat.split(sizes)
    return xy.view(-1, 2), depth, conic.view(-1, 4), feature.view(-1, NUM_CHANNELS)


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
    *,
    write_footprint=True,
    write_features=True,
):
    device = feature_ptr.device
    point_count = feature_ptr.shape[0]

    deterministic = _runtime.get_active_backward_mode() == "deterministic"
    # The deterministic reduction consumes all four zero-initialized partials.
    outputs = _render_gradient_buffers(point_count, device, write_footprint=write_footprint or deterministic,
                                       write_features=write_features or deterministic)
    if binning_state.num_rendered == 0:
        return outputs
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
    depth_mode = _runtime.get_active_depth_mode() if write_footprint and grad_depth is not None else 0
    # Disabled branches never read these inputs. Bind an existing descriptor
    # so neither a zero image nor another Warp wrapper is needed.
    _wp_grad_depth = (
        _dynamic_array(grad_depth.contiguous().view(-1), dtype=wp.float32)
        if depth_mode else _wp_out_alpha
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
            depth_mode, int(grad_alpha is not None and write_footprint)]
    _out = [_wp_grad_xy, _wp_grad_d, _wp_grad_co, _wp_grad_f]
    block_dim = BLOCK_X * BLOCK_Y if deterministic else 32
    rgb_only = (device.type == "cuda" and write_footprint and write_features and not deterministic
                and not depth_mode and grad_alpha is None)
    ticket = None
    if rgb_only:
        enabled, _ = _runtime.get_active_auto_tuning_config()
        block_dim, ticket = select_rgb_launch(device, _num_tiles, point_count, _num_rendered, enabled=enabled)
    if device.type == "cpu":
        _dim = image_width * image_height
        _inp.extend((int(write_footprint), int(write_features)))
    else:
        _inp.append(int(deterministic))
    _key = (block_dim, str(device), _dim, write_footprint, write_features, rgb_only)
    _cmd = _C4_LAUNCH_CACHE_RENDER_BWD.get(_key)
    if _cmd is None:
        if device.type == "cpu":
            from .pixel_kernels import backward_pixels

            kernel = backward_pixels
        elif rgb_only:
            kernel = _backward_render_rgb_packed_kernel if block_dim == 128 else _backward_render_tiles_rgb_kernel
        elif write_footprint and write_features:
            kernel = _backward_render_tiles_warp32_kernel
        else:
            kernel = _render_adjoint_kernel(write_footprint, write_features)
        _cmd = wp.launch(kernel=kernel, dim=_dim,
                         inputs=_inp, outputs=_out, device=str(device), record_cmd=True,
                         block_dim=block_dim)
        _C4_LAUNCH_CACHE_RENDER_BWD[_key] = _cmd
    else:
        set_launch_params(_cmd, _inp + _out)
    if ticket is None:
        _cmd.launch()
    else:
        trial, stream = ticket
        trial.launch_sample(_cmd, stream)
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


def _rasterize_gaussians_backward_python(*args: Any, forward_state=None, input_grads=None):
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
        # Order of the eight Tensor arguments to the custom autograd Function.
        need_position, need_screen, need_sh, need_color, need_opacity, need_scale, need_rotation, need_cov = (
            (True,) * 8 if input_grads is None else input_grads
        )
        need_geometry = need_position or (need_cov and _cov3D_precomp.numel() != 0) or (
            (need_scale or need_rotation) and _scales.numel() != 0
        )
        # C3: grad_means2D and grad_means3D allocated later by fused accumulation kernel
        # O3: empty_like for grads that are always overwritten before return
        # L1: grad_scales/grad_rotations deferred to branch interiors (saves ~7 MB @262K on fused path)
        split_sh = isinstance(_sh, SplitSH)

        if point_count == 0:
            grad_cov3D = torch.empty_like(_cov3D_precomp)
            grad_colors = torch.empty_like(_colors)
            grad_opacities = torch.empty_like(_opacities)
            grad_means2D = torch.zeros((point_count, 3), dtype=torch.float32, device=device)
            grad_means3D = torch.zeros_like(means3D)
            grad_sh = _zero_sh_grad(_sh)
            grad_scales = torch.zeros_like(_scales)
            grad_rotations = torch.zeros_like(_rotations)
            return grad_means2D, grad_colors, grad_opacities, grad_means3D, grad_cov3D, grad_sh, grad_scales, grad_rotations

        has_image_grad = grad_color is not None or grad_alpha is not None or (
            grad_depth is not None and _runtime.get_active_compute_depth()
        )
        need_footprint = need_geometry or need_screen or need_opacity
        sh_position = need_position and _degree > 0
        need_sh_adjoint = (split_sh or bool(_sh.numel())) and grad_color is not None and (need_sh or sh_position)
        need_feature = need_sh_adjoint or (need_color and _colors.numel() != 0)
        if not need_geometry and (not has_image_grad or (grad_color is None and not need_footprint)):
            # Preserve zero gradients for trainable inputs disconnected from this loss.
            return (
                torch.zeros_like(means3D) if need_screen else None,
                torch.zeros_like(_colors) if need_color else None,
                torch.zeros_like(_opacities) if need_opacity else None,
                None, torch.zeros_like(_cov3D_precomp) if need_cov else None,
                _zero_sh_grad(_sh) if need_sh else None,
                torch.zeros_like(_scales) if need_scale else None,
                torch.zeros_like(_rotations) if need_rotation else None,
            )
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
                    shs=_sh_rows(_sh, point_count),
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
                write_footprint=need_footprint, write_features=need_feature,
            )
        else:
            render_grad_points, render_grad_depths, render_grad_conic_opacity, render_grad_feature = _render_gradient_buffers(point_count, device)

        grad_colors = None
        if need_color:
            grad_colors = render_grad_feature.reshape_as(_colors) if _colors.numel() else torch.empty_like(_colors)
        grad_opacities = None
        if need_opacity:
            grad_opacities = render_grad_conic_opacity[:, 3:4] if _opacities.numel() else torch.empty_like(_opacities)
        # Frozen SH coefficients still affect d(color)/d(position) through the
        # viewing direction. Degree zero has no such derivative.
        if need_sh_adjoint:
            sh_interop = preprocess_backward_interop
            if sh_interop is not None and any(v is None for v in (sh_interop.means3d, sh_interop.campos, sh_interop.clamped)):
                sh_interop = None
            _grad_mean_sh, coefficients = _backward_rgb_from_sh_warp(
                means3D, _campos.to(device=device, dtype=torch.float32),
                _sh_rows(_sh, point_count), _degree,
                preprocess_outputs.clamped, render_grad_feature, _radii, sh_interop,
                need_coefficients=need_sh, need_position=need_position,
            )
            grad_sh = None
            if need_sh:
                grad_sh = coefficients if split_sh else coefficients.reshape_as(_sh)
        else:
            grad_sh = _zero_sh_grad(_sh) if need_sh else None
        if not need_geometry:
            grad_screen = torch.nn.functional.pad(render_grad_points, (0, 1)) if need_screen else None
            return (grad_screen, grad_colors, grad_opacities, None,
                    torch.empty_like(_cov3D_precomp) if need_cov else None, grad_sh,
                    torch.empty_like(_scales) if need_scale else None,
                    torch.empty_like(_rotations) if need_rotation else None)

        _has_sh = need_sh_adjoint and need_position
        grad_cov3D = torch.empty_like(_cov3D_precomp)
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

        # The geometry kernels still consume pixel-space derivatives for xyz.
        # Only materialize their separate Nx3 screen output for a trainable input.
        grad_means2D = means3D.new_empty((point_count if need_screen else 0, 3), dtype=torch.float32)
        if _use_fused_cov:
                grad_means3D = torch.empty(means3D.shape, dtype=means3D.dtype, device=device)
                grad_scales = torch.empty(_scales.shape, dtype=_scales.dtype, device=device)
                grad_rotations = torch.empty(_rotations.shape, dtype=_rotations.dtype, device=device)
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
                    # The kernel skips this slot for precomputed color.
                    _dynamic_array(_grad_mean_sh, dtype=wp.vec3) if _has_sh else _w_means3d,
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

        return (grad_means2D if need_screen else None, grad_colors, grad_opacities, grad_means3D,
                grad_cov3D, grad_sh, grad_scales, grad_rotations)


def rasterize_gaussians_backward(*args: Any):
    _runtime._require_warp(args[0].device)
    return _rasterize_gaussians_backward_python(*args)


def rasterize_gaussians_backward_typed(*args: Any, forward_state, input_grads=None):
    _runtime._require_warp(args[0].device)
    return _rasterize_gaussians_backward_python(*args, forward_state=forward_state, input_grads=input_grads)


# An overridden backward stage retains PyTorch's dense-zero input convention
# unless that callable also supports absent output gradients.
rasterize_gaussians_backward_typed.accepts_missing_grads = True
rasterize_gaussians_backward_typed.accepts_input_grad_mask = True
rasterize_gaussians_backward_typed.accepts_split_sh = True

__all__ = [
    "rasterize_gaussians_backward",
    "rasterize_gaussians_backward_typed",
    "_rasterize_gaussians_backward_python",
]
