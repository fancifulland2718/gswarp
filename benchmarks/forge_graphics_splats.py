"""Time completed CUDA RGB snapshots and compare the two graphics proxies to tiled Vulkan."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from examples.fit_multiview import activated, load_views, render as render_cuda, ssim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--mode", choices=("paired", "warp-cuda", "forge-cuda", "ssim"), default="paired")
    args = parser.parse_args()
    if min(args.views, args.width, args.repeats) < 1:
        parser.error("Counts and dimensions must be positive")
    cuda = args.mode.endswith("-cuda")
    os.environ.update(GSWARP_DSL="warp" if args.mode == "warp-cuda" else "forge",
                      GSWARP_FORGE_ARCH="cuda" if cuda else "vulkan")
    from gswarp.rasterizer import set_compute_depth
    set_compute_depth(False)
    torch.set_num_threads(4)
    uuid = str(torch.cuda.get_device_properties(0).uuid).replace("-", "")
    if not cuda:
        import taichi_forge as ti
        from gswarp.forge import VulkanGraphicsRGB, VulkanRGBTraining, VulkanTextureSSIM
        ti.init(arch=ti.vulkan, enable_fallback=False)
        vk = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
        if vk["device_uuid"] != uuid:
            parser.error("Select the same CUDA and Vulkan device")
    views, digest = load_views(args.scene, "test", args.views, args.width, "cuda")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = activated({k: v.cuda() for k, v in state["model"].items()})
    rng = random.Random(args.seed)
    report = {"scene": args.scene.name, "checkpoint": args.checkpoint.parent.name, "step": state["step"],
              "points": len(model[0]), "width": args.width, "views": len(views), "data_sha256": digest,
              "uuid": uuid, "order_seed": args.seed, "repeats": args.repeats, "mode": args.mode}
    with ExitStack() as owners, torch.no_grad():
        if args.mode == "ssim":
            renderer = owners.enter_context(VulkanGraphicsRGB(4))
            h, w = views[0][1].shape[-2:]
            metric = owners.enter_context(VulkanTextureSSIM(h, w, "cuda"))
            times = {"torch": [], "texture": []}
            errors = []
            for camera, target in views:
                x = renderer.render([camera], *model)[0][None]
                y = target[None]
                errors.append(abs(metric(x, y).item() - ssim(x, y).item()))
                for _ in range(args.repeats):
                    for name in rng.sample(list(times), 2):
                        ti.sync()
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        (metric if name == "texture" else ssim)(x, y).item()
                        times[name].append((time.perf_counter_ns() - start) / 1e6)
            report["abs_ssim_error"] = errors
        else:
            if cuda:
                routes = {args.mode: lambda view: render_cuda(model, view)}
            else:
                renderers = {"tiled": VulkanRGBTraining(131072),
                             "quad": VulkanGraphicsRGB(4), "octagon": VulkanGraphicsRGB(8)}
                routes = {name: owners.enter_context(route).render for name, route in renderers.items()}

            def render(name, camera):
                return routes[name](camera) if cuda else routes[name]([camera], *model)[0]

            times = {name: [] for name in routes}
            errors = {name: [] for name in routes if name in ("quad", "octagon")}
            for camera, _ in views:
                ref = render(args.mode if cuda else "tiled", camera)
                for name in errors:
                    diff = (render(name, camera) - ref).abs()
                    errors[name].append({"max": diff.max().item(), "mae": diff.mean().item(),
                                         "rmse": diff.square().mean().sqrt().item()})
            for _ in range(args.repeats):
                for camera, _ in views:
                    for name in rng.sample(list(routes), len(routes)):
                        torch.cuda.synchronize()
                        if not cuda:
                            ti.sync()
                        start = time.perf_counter_ns()
                        image = render(name, camera)
                        torch.cuda.synchronize()
                        if not cuda:
                            ti.sync()
                        times[name].append((time.perf_counter_ns() - start) / 1e6)
                        del image
            if errors:
                report["vs_tiled"] = errors
    report.update(median_ms={k: statistics.median(v) for k, v in times.items()}, samples_ms=times)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
