"""Flow contributors share the standard tile traversal and differentiable state."""

import torch

from ...api.execution_options import (
    get_active_compute_flow_aux, get_active_flow_topk, get_compute_flow_aux, get_flow_topk,
    set_compute_flow_aux, set_flow_topk,
)
from . import standard

BACKEND_CAPABILITIES = standard.BACKEND_CAPABILITIES | {"flow_aux"}


def _buffers(inputs):
    m, h, w = inputs.means3d, inputs.image_height, inputs.image_width
    if get_active_compute_flow_aux(get_compute_flow_aux()):
        shape = (get_active_flow_topk(), h, w)
        return (
            m.new_full(shape, -1, dtype=torch.int32),
            m.new_zeros(shape),
            m.new_zeros((2, *shape)),
        )
    return m.new_empty(0, dtype=torch.int32), m.new_empty(0), m.new_empty(0)


def empty_forward_stage(inputs):
    result = standard.empty_forward_stage(inputs)
    result.aux = _buffers(inputs)
    return result


def render_stage(inputs, projected, bins, features):
    return standard.render_stage(inputs, projected, bins, features, _buffers(inputs))


def rasterize_gaussians_flow_backward_typed(
    bg,
    means,
    radii,
    colors,
    opacity,
    scales,
    rotations,
    modifier,
    cov,
    view,
    proj,
    tanx,
    tany,
    gc,
    gz,
    ga,
    gxy,
    gconic,
    gfoot,
    _g_ids,
    _g_weights,
    _g_offsets,
    sh,
    degree,
    camera,
    geom,
    count,
    bins,
    img,
    alpha,
    enable_flow_grad,
    *,
    forward_state,
    input_grads=None,
):
    # The reference exposes aux buffers for correspondence lookup; their incoming
    # adjoints are ignored. enable_flow_grad changes the projection/conic adjoint.
    return standard.rasterize_gaussians_backward_typed(
        bg,
        means,
        radii,
        colors,
        opacity,
        scales,
        rotations,
        modifier,
        cov,
        view,
        proj,
        tanx,
        tany,
        gc,
        gz,
        ga,
        gxy,
        gconic,
        gfoot,
        sh,
        degree,
        camera,
        geom,
        count,
        bins,
        img,
        alpha,
        forward_state=forward_state,
        flow_grad=enable_flow_grad,
        input_grads=input_grads,
    )


rasterize_gaussians_flow_backward_typed.prepare_input_grads = standard.prepare_input_grads
rasterize_gaussians_flow_backward_typed.accepts_missing_grads = True
rasterize_gaussians_flow_backward_typed.accepts_input_grad_mask = True


def __getattr__(name):
    return getattr(standard, name)


__all__ = [
    "empty_forward_stage",
    "get_compute_flow_aux",
    "get_flow_topk",
    "rasterize_gaussians_flow_backward_typed",
    "render_stage",
    "set_compute_flow_aux",
    "set_flow_topk",
]
