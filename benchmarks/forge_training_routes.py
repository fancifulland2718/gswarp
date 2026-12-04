"""Compare Forge forward or backward raster paths and stable Warp on fixed held-out views."""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
from fit_multiview import activated, load_views, render


def check_load(arch, views, model, *, forward_only=False):
    import taichi_forge as ti
    from gswarp._internal.backends.forge import tiles
    from gswarp.forge import VulkanRGBTraining, tile_sort_workspace
    from gswarp.rasterizer import set_compute_depth

    base = "device" if forward_only else ("warp32" if arch == "cuda" else "pixel")
    candidate = "shared" if forward_only else "subgroup"
    scope = VulkanRGBTraining(131072) if arch == "vulkan" else tile_sort_workspace(131072, provider="prefix")

    def evaluate(route, camera, target, *, collect_image=False):
        os.environ["GSWARP_DSL"] = "warp" if route == "warp" else "forge"
        mode = "auto" if route == "warp" else route
        os.environ["GSWARP_FORGE_RASTER"] = "auto" if forward_only else mode
        os.environ["GSWARP_FORGE_FORWARD"] = mode if forward_only else "device"
        set_compute_depth(False)
        if arch == "vulkan" and route != "warp":
            image = None
            if collect_image:
                with torch.no_grad():
                    image = scope.render([camera], *model)[0]
            loss = scope.l1_loss([camera], [target], *model)
        else:
            image = render(model, camera)
            loss = (image - target).abs().mean()
        grads = torch.autograd.grad(loss, model)
        ti.sync()
        torch.cuda.synchronize()
        return image, loss, *grads

    selection, errors, samples = [], {}, {base: [], candidate: []}
    names = ("image", "loss", "position", "color", "opacity", "scale", "rotation")
    with scope:
        for camera, target in views:
            reference = evaluate(base, camera, target, collect_image=True)
            for route in (candidate, "auto", "warp"):
                values = evaluate(route, camera, target, collect_image=True)
                if route == "auto":
                    selection.append(tiles.last_raster_selection())
                by_tensor = errors.setdefault(route, {})
                for name, value, ref in zip(names, values, reference, strict=True):
                    ref = ref.detach().double()
                    diff = value.detach().double() - ref
                    absolute = diff.abs().max().item()
                    relative = (diff.norm() / ref.norm().clamp_min(1e-30)).item()
                    prev_abs, prev_rel = by_tensor.get(name, (0, 0))
                    by_tensor[name] = [max(absolute, prev_abs), max(relative, prev_rel)]
        for route in (base, candidate, candidate, base):
            times = []
            for camera, target in views:
                start = time.perf_counter_ns()
                evaluate(route, camera, target)
                times.append((time.perf_counter_ns() - start) / 1e6)
            samples[route].append(times)
    return dict(points=len(model[0]), samples_ms=samples, selection=selection, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--arch", choices=("cuda", "vulkan"), required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[160, 320, 512, 800])
    parser.add_argument("--strides", type=int, nargs="+", default=[16, 1])
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--forward-only", action="store_true",
                        help="Compare forward implementations with the same automatic adjoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.widths + args.strides + [args.views]) < 1:
        parser.error("widths, strides and views must be positive")
    os.environ.update(GSWARP_DSL="forge", GSWARP_FORGE_ARCH=args.arch, GSWARP_WARP_BACKEND="stable")
    import taichi_forge as ti

    torch.set_num_threads(4)
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    params = torch.load(args.checkpoint, map_location="cuda", weights_only=True)["model"]
    out = []
    for width in args.widths:
        views, digest = load_views(args.scene, "test", args.views, width, "cuda")
        for stride in args.strides:
            model = tuple(t[::stride].detach().contiguous().requires_grad_() for t in activated(params))
            row = check_load(args.arch, views, model, forward_only=args.forward_only)
            out.append(dict(width=width, stride=stride, test_data_sha256=digest, **row))
            print(width, row["points"], {k: list(map(statistics.median, v)) for k, v in row["samples_ms"].items()})
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
