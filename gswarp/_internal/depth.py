"""Scalar depth-channel modes shared by the raster kernels."""

INVERSE_DEPTH = 2


def resolve_depth_mode(mode, default_enabled):
    if mode is None:
        return int(default_enabled)
    if mode == "none":
        return 0
    if mode == "accumulated":
        return 1
    if mode == "inverse":
        return INVERSE_DEPTH
    raise ValueError("depth_mode must be None, 'none', 'accumulated' or 'inverse'")
