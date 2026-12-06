"""Process-level DSL preference resolved at the public call boundary."""

import os


def selected_dsl():
    value = os.environ.get("GSWARP_DSL", "warp").strip().lower()
    if value not in ("warp", "forge"):
        raise ValueError("GSWARP_DSL must be 'warp' or 'forge'")
    return value


def requested_arch(dsl):
    value = os.environ.get("GSWARP_ARCH")
    if value is None:
        return None
    value = value.strip().lower()
    supported = ("cpu", "cuda", "vulkan") if dsl == "forge" else ("cpu", "cuda")
    if value not in supported:
        raise ValueError(f"{dsl} supports {', '.join(supported)}; requested {value!r}")
    return value
