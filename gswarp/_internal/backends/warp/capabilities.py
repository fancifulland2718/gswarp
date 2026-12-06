"""Warp capabilities used by backend selection and CUDA utilities."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
import re
from types import ModuleType

import torch
import warp as wp

from gswarp._stream import current_execution_context


def parse_warp_version(value: str) -> tuple[int, int, int]:
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", value)
    if match is None:
        return 0, 0, 0
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


_LEGACY_CUDA_UTILS = parse_warp_version(wp.__version__) < (1, 20, 0)


def needs_torch_cuda_utils(device: torch.device) -> bool:
    # Older CUB utilities can free scratch on the NULL stream (GH-2094)
    # or use the ambient device and its stream (GH-2262). Old sort caches
    # can also share the NULL-stream key across devices.
    if not _LEGACY_CUDA_UTILS or device.type != "cuda":
        return False
    context = current_execution_context()
    handle = context.stream_handle if context else torch.cuda.current_stream(device).cuda_stream
    return handle != 0 or torch.cuda.device_count() > 1


@dataclass(frozen=True, slots=True)
class WarpFeatureSet:
    version: tuple[int, int, int]
    capabilities: frozenset[str]

    def missing(self, required) -> frozenset[str]:
        return frozenset(required) - self.capabilities


def detect_warp_features(module: ModuleType = wp) -> WarpFeatureSet:
    version = parse_warp_version(str(getattr(module, "__version__", "0.0.0")))
    capabilities = {"stable_warp"}

    if version >= (1, 11, 0):
        if hasattr(module, "launch_tiled") and hasattr(module, "tile_sum"):
            capabilities.add("tile_axis_reduce")
        if hasattr(module, "grad"):
            capabilities.add("inline_function_grad")
    if version >= (1, 12, 0):
        if hasattr(module, "div_approx") and hasattr(module, "inverse_approx"):
            capabilities.add("approx_math")
        if hasattr(module, "Texture2D"):
            capabilities.add("texture_sampling")
    if version >= (1, 20, 0):
        sort_pairs = getattr(getattr(module, "utils", None), "radix_sort_pairs", None)
        if sort_pairs is not None and "end_bit" in signature(sort_pairs).parameters:
            capabilities.add("bounded_radix")
    if hasattr(module, "capture_if") and hasattr(module, "is_conditional_graph_supported"):
        capabilities.add("conditional_graph")
    if hasattr(module, "compile_aot_module") and hasattr(module, "load_aot_module"):
        capabilities.add("aot_module")

    return WarpFeatureSet(version=version, capabilities=frozenset(capabilities))


__all__ = ["WarpFeatureSet", "detect_warp_features", "parse_warp_version"]
