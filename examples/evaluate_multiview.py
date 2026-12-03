"""Compare trained checkpoints on the same held-out views with one Warp CUDA renderer."""
import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image

from fit_multiview import evaluate, load_views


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
    args = parser.parse_args()
    if min(args.width, args.test_views) < 1 or len({p.name for p in args.runs}) != len(args.runs):
        parser.error("positive dimensions and distinct run names are required")
    os.environ["GSWARP_DSL"] = "warp"
    from gswarp.rasterizer import set_compute_depth
    set_compute_depth(False)
    torch.set_num_threads(4)
    masks = []
    views, digest = load_views(args.scene, "test", args.test_views, args.width, "cuda", foreground=masks)
    args.output.mkdir(parents=True, exist_ok=False)
    save_rgb(views[0][1], args.output / "reference.png")
    report = {"scene": args.scene.name, "renderer": "warp-cuda", "width": args.width, "views": len(views),
              "test_data_sha256": digest, "device_uuid": str(torch.cuda.get_device_properties(0).uuid), "runs": {}}
    for run in args.runs:
        checkpoint = torch.load(run / "model.pt", weights_only=True, map_location="cpu")
        model = {k: v.cuda() for k, v in checkpoint["model"].items()}
        per_view = []
        scores, preview = evaluate(model, views, None, masks, 1, per_view=per_view)
        report["runs"][run.name] = {"steps": checkpoint["step"], "gaussians": len(model["position"]),
                                    "mean": scores, "per_view": per_view}
        save_rgb(preview, args.output / (run.name + ".png"))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
