"""Process-level DSL preference resolved at the public call boundary."""

import os


def selected_dsl():
    value = os.environ.get("GSWARP_DSL", "warp").strip().lower()
    if value not in ("warp", "forge"):
        raise ValueError("GSWARP_DSL must be 'warp' or 'forge'")
    return value
