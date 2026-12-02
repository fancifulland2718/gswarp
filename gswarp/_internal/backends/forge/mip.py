"""Mip filtering applies to the screen-space covariance of active splats."""

import math

from . import standard

BACKEND_CAPABILITIES = standard.BACKEND_CAPABILITIES | {"mip_3dgs"}


def preprocess_stage(inputs):
    variance = float(inputs.filter_variance)
    if not math.isfinite(variance) or variance < 0:
        raise ValueError("filter_variance must be finite and non-negative")
    return standard.preprocess_stage(inputs, variance=variance)


def __getattr__(name):
    return getattr(standard, name)
