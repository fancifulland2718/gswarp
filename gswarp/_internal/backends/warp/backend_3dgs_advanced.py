"""Opt-in bounded radix binning and repeatable standard 3DGS backward."""

from functools import partial

from . import backend_3dgs as _stable

BACKEND_AVAILABLE = True
AUTO_SELECT = False
MIN_WARP_VERSION = (1, 20, 0)
REQUIRED_WARP_CAPABILITIES = frozenset({"bounded_radix"})
BACKEND_CAPABILITIES = _stable.BACKEND_CAPABILITIES | {"advanced_warp", "bounded_radix", "deterministic_backward"}

_build_binning_state = partial(_stable._build_binning_state, bounded_tile_keys=True)


def __getattr__(name):
    return getattr(_stable, name)
