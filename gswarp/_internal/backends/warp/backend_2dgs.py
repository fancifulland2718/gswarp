"""2DGS stage bindings for the warp runtime."""

from .. import surfel
from ..surfel import (
    _build_binning_state,
    build_state_stage,
    empty_forward_stage,
    feature_stage,
    preprocess_stage,
    rasterize_gaussians_backward_typed,
    render_stage,
)
from . import backend_3dgs as _base

BACKEND_CAPABILITIES = _base.BACKEND_CAPABILITIES | {"twodgs", "torch_autograd_geometry"}
ForwardState = surfel.TwoDForwardState
mark_visible = _base.mark_visible


def __getattr__(name):
    if hasattr(surfel, name):
        return getattr(surfel, name)
    return getattr(_base, name)


__all__ = [
    "BACKEND_CAPABILITIES",
    "ForwardState",
    "_build_binning_state",
    "build_state_stage",
    "empty_forward_stage",
    "feature_stage",
    "mark_visible",
    "preprocess_stage",
    "rasterize_gaussians_backward_typed",
    "render_stage",
]
