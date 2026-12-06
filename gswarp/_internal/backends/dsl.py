"""Process-level DSL preference resolved at the public call boundary."""

import os

import torch


def selected_dsl():
    value = os.environ.get("GSWARP_DSL", "warp").strip().lower()
    if value not in ("warp", "forge"):
        raise ValueError("GSWARP_DSL must be 'warp' or 'forge'")
    return value


def requested_arch(dsl):
    value = os.environ.get("GSWARP_ARCH")
    if value is None and dsl == "forge":
        value = os.environ.get("GSWARP_FORGE_ARCH")
    if value is None:
        return None
    value = value.strip().lower()
    supported = ("cpu", "cuda", "vulkan") if dsl == "forge" else ("cpu", "cuda")
    if value not in supported:
        raise ValueError(f"{dsl} supports {', '.join(supported)}; requested {value!r}")
    return value


def warp_storage_device(source):
    arch = requested_arch("warp")
    if arch is None or arch == source.type:
        return source
    if arch == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")
