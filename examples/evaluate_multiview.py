"""Evaluate trained checkpoints on identical held-out views with a selected RGB renderer."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import torch
from PIL import Image

from fit_multiview import evaluate, load_views, ssim


def save_rgb(image, path):
    pixels = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path, help="Training directories containing model.pt")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--test-views", type=int, default=200)
    parser.add_argument("--renderer", choices=("warp-cuda", "forge-cuda", "vulkan-tiled", "vulkan-quad", "vulkan-octagon"),
                        default="warp-cuda")
    parser.add_argument("--ssim", choices=("torch", "vulkan-texture"), default="torch")
    args = parser.parse_args()
    if min(args.width, args.test_views) < 1 or len({p.name for p in args.runs}) != len(args.runs):
        parser.error("positive dimensions and distinct run names are required")
    vulkan = args.renderer.startswith("vulkan-")
    if args.renderer == "forge-cuda" and args.ssim == "vulkan-texture":
        parser.error("Forge selects one architecture per process. Select Torch SSIM with Forge CUDA rendering.")
    os.environ["GSWARP_DSL"] = "warp" if args.renderer == "warp-cuda" else "forge"
    if args.renderer != "warp-cuda":
        os.environ["GSWARP_FORGE_ARCH"] = "vulkan" if vulkan else "cuda"
    if vulkan or args.ssim == "vulkan-texture":
        import taichi_forge as ti
        ti.init(arch=ti.vulkan, enable_fallback=False)
        vk = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
        if vk["device_uuid"] != str(torch.cuda.get_device_properties(0).uuid).replace("-", ""):
            parser.error("Select the same physical Vulkan and CUDA device")
    from gswarp.rasterizer import set_compute_depth
    set_compute_depth(False)
    torch.set_num_threads(4)
    masks = []
    views, digest = load_views(args.scene, "test", args.test_views, args.width, "cuda", foreground=masks)
    args.output.mkdir(parents=True, exist_ok=False)
    save_rgb(views[0][1], args.output / "reference.png")
    report = {"scene": args.scene.name, "renderer": args.renderer, "ssim": args.ssim,
              "width": args.width, "views": len(views),
              "test_data_sha256": digest, "device_uuid": str(torch.cuda.get_device_properties(0).uuid), "runs": {}}
    for run in args.runs:
        checkpoint = torch.load(run / "model.pt", weights_only=True, map_location="cpu")
        model = {k: v.cuda() for k, v in checkpoint["model"].items()}
        per_view = []
        metric_views = {"torch": len(views), "vulkan-texture": 0}
        with ExitStack() as owners:
            renderer = None
            if vulkan:
                from gswarp.forge import VulkanGraphicsRGB, VulkanRGBTraining
                renderer = owners.enter_context(VulkanRGBTraining(131072) if args.renderer == "vulkan-tiled"
                                                else VulkanGraphicsRGB(4 if args.renderer == "vulkan-quad" else 8))
            metric = ssim
            if args.ssim == "vulkan-texture":
                from gswarp.forge import VulkanTextureSSIM
                metric_scope = owners.enter_context(ExitStack())
                texture_metric = None

                def metric(x, y):
                    nonlocal texture_metric
                    size = tuple(x.shape[-2:])
                    if min(size) < 11:
                        return ssim(x, y)
                    if texture_metric is None or size != texture_metric.shape[-2:]:
                        metric_scope.close()
                        texture_metric = metric_scope.enter_context(VulkanTextureSSIM(*size, x.device))
                    metric_views["torch"] -= 1
                    metric_views["vulkan-texture"] += 1
                    return texture_metric(x, y)
            scores, preview = evaluate(model, views, renderer, masks, 1, per_view=per_view, ssim_fn=metric)
        report["runs"][run.name] = {"steps": checkpoint["step"], "gaussians": len(model["position"]),
                                    "mean": scores, "ssim_views": metric_views, "per_view": per_view}
        save_rgb(preview, args.output / (run.name + ".png"))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
