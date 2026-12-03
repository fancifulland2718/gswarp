"""Time paired Forge Vulkan training updates from two fixed-budget Adam checkpoints."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from examples.fit_multiview import activated, load_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("uniform", type=Path, help="Uniform model.pt")
    parser.add_argument("silhouette", type=Path, help="Silhouette model.pt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=int, default=1, help="Seed for the within-batch execution order")
    args = parser.parse_args()
    os.environ.update(GSWARP_DSL="forge", GSWARP_FORGE_ARCH="vulkan")
    import taichi_forge as ti
    from gswarp.forge import VulkanRGBTraining
    from gswarp.rasterizer import set_compute_depth

    set_compute_depth(False)
    torch.set_num_threads(4)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    device = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
    if device["device_uuid"] != str(torch.cuda.get_device_properties(0).uuid).replace("-", ""):
        parser.error("Select the same device for Vulkan and CUDA")
    checkpoints = {name: torch.load(path, map_location="cpu", weights_only=True)
                   for name, path in (("all", args.uniform), ("silhouette", args.silhouette))}
    ref = checkpoints["all"]
    cfg = ref["config"]
    other = checkpoints["silhouette"]
    if cfg.get("seed_selection", "all") != "all" or other["config"].get("seed_selection") != "silhouette":
        parser.error("Supply the uniform checkpoint first and the silhouette checkpoint second")
    keys = ("width", "seed", "batch", "train_views", "train_data_sha256", "points", "seed_cap")
    if (ref["step"] != other["step"] or any(cfg.get(k) != other["config"].get(k) for k in keys)
            or len(ref["model"]["position"]) != len(other["model"]["position"])):
        parser.error("Both checkpoints must have the same budget, data, seed, batch and step")
    if [g["lr"] for g in ref["optimizer"]["param_groups"]] != [g["lr"] for g in other["optimizer"]["param_groups"]]:
        parser.error("Both checkpoints must use matching learning rates")
    train, digest = load_views(args.scene, "train", cfg["train_views"], cfg["width"], "cuda")
    if digest != cfg["train_data_sha256"]:
        parser.error("Training images or camera manifest differ from the saved data")
    models = {}
    samples = {name: [] for name in checkpoints}
    rng = np.random.default_rng(170 + args.trial)
    batch_size = cfg["batch"]
    with ExitStack() as scope:
        for name, ckpt in checkpoints.items():
            params = {k: torch.nn.Parameter(v.cuda()) for k, v in ckpt["model"].items()}
            optimizer = torch.optim.Adam([{"params": [p]} for p in params.values()], eps=1e-8)
            optimizer.load_state_dict(ckpt["optimizer"])
            models[name] = params, optimizer, scope.enter_context(VulkanRGBTraining(131072))
        for i in range(200):
            step = ref["step"] + i
            batch = [train[(step + j * len(train) // batch_size) % len(train)] for j in range(batch_size)]
            cameras, targets = zip(*batch, strict=True)
            for name in rng.permutation(list(models)):
                params, optimizer, renderer = models[name]
                ti.sync()
                torch.cuda.synchronize()
                tick = time.perf_counter_ns()
                optimizer.zero_grad(set_to_none=True)
                loss = renderer.l1_loss(cameras, targets, *activated(params))
                loss.backward()
                optimizer.step()
                ti.sync()
                torch.cuda.synchronize()
                if i >= 8:
                    samples[name].append((time.perf_counter_ns() - tick) / 1e6)
    result = {"device_uuid": device["device_uuid"], "start_step": ref["step"], "seed": cfg["seed"],
              "views_per_update": batch_size, "trial": args.trial, "warmups": 8, "samples": samples,
              "median_ms": {k: statistics.median(v) for k, v in samples.items()}}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
