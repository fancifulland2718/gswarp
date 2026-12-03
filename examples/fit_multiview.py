"""Fit fixed-topology Gaussians to posed NeRF Synthetic RGB(A) views."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_views(scene, split, limit, width, device):
    from gswarp import GaussianRasterizationSettings

    manifest_bytes = (scene / f"transforms_{split}.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes)
    frames = manifest["frames"]
    count = min(len(frames), limit)
    if not count:
        raise ValueError(f"No views in {split}")
    views = []
    for i in range(count):
        frame = frames[i * len(frames) // count]
        path = scene / frame["file_path"]
        with Image.open(path if path.suffix else path.with_suffix(".png")) as image:
            height = max(1, round(width * image.height / image.width))
            rgba = image.convert("RGBA")
            rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
            pixels = np.array(rgb.resize((width, height), Image.Resampling.LANCZOS))
        digest.update(pixels)
        target = torch.from_numpy(pixels).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255
        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
        c2w[:3, 1:3] *= -1  # Blender camera to the rasterizer's positive-Z camera.
        view = c2w.inverse().T.contiguous()
        tanx = math.tan(manifest["camera_angle_x"] / 2)
        tany = tanx * height / width
        near, far = 0.01, 100.0
        projection = torch.tensor([[1 / tanx, 0, 0, 0], [0, 1 / tany, 0, 0],
                                   [0, 0, far / (far - near), 1], [0, 0, -far * near / (far - near), 0]])
        settings = GaussianRasterizationSettings(
            image_height=height, image_width=width, tanfovx=tanx, tanfovy=tany,
            bg=torch.ones(3, device=device), scale_modifier=1.0, viewmatrix=view.to(device),
            projmatrix=(view @ projection).to(device), sh_degree=0, campos=c2w[:3, 3].contiguous().to(device),
            prefiltered=False, auto_tune=False, auto_tune_verbose=False, binning_sort_mode="warp_radix",
        )
        views.append((settings, target))
    return views, digest.hexdigest()


def initialize(points, seed):
    rng = torch.Generator().manual_seed(seed)
    rotation = torch.zeros(points, 4)
    rotation[:, 0] = 1
    return {
        "position": 2 * torch.rand(points, 3, generator=rng) - 1,
        "color": torch.randn(points, 3, generator=rng) * 0.5,
        "log_scale": torch.full((points, 3), math.log(0.035)),
        "rotation": rotation,
        "opacity": torch.full((points, 1), -1.7),
    }


def activated(params):
    return (params["position"], params["color"].sigmoid(), params["opacity"].sigmoid(),
            params["log_scale"].exp(), F.normalize(params["rotation"], dim=1))


def render(model, camera):
    from gswarp import rasterize_gaussians

    xyz, colors, opacity, scales, rotations = model
    empty = xyz.new_empty(0)
    color, _, _ = rasterize_gaussians(
        means3D=xyz, means2D=torch.zeros_like(xyz), colors_precomp=colors,
        opacities=opacity, scales=scales, rotations=rotations, sh=empty, cov3Ds_precomp=empty,
        raster_settings=camera,
    )
    return color


@torch.no_grad()
def evaluate(params, views, interop):
    model = activated(params)
    images = ([render(model, camera) for camera, _ in views] if interop is None else
              interop.render([c for c, _ in views], *model))
    psnr = torch.stack([-10 * torch.log10(F.mse_loss(image, target).clamp_min(1e-12))
                        for image, (_, target) in zip(images, views, strict=True)])
    return psnr.mean().item(), images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path, help="Fresh output directory for this run")
    parser.add_argument("--backend", choices=("forge-vulkan", "forge-vulkan-cuda", "forge-cuda", "warp-cuda"), required=True)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--train-views", type=int, default=16)
    parser.add_argument("--test-views", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64, help="Additional optimizer updates")
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--pair-capacity", type=int, default=131072)
    parser.add_argument("--resume", type=Path, help="Restore model, Adam moments and camera cursor")
    parser.add_argument("--profile-step", type=int, help="Capture this one-based update with Nsight Systems")
    args = parser.parse_args()
    if min(args.points, args.width, args.train_views, args.test_views, args.batch, args.steps,
           args.pair_capacity) < 1:
        parser.error("counts and dimensions must be positive")
    if args.profile_step is not None and not 1 <= args.profile_step <= args.steps:
        parser.error("profile-step must select an update in this run")
    shared = args.backend == "forge-vulkan-cuda"
    dsl, arch = args.backend.split("-")[:2]
    os.environ.update(GSWARP_DSL=dsl, GSWARP_FORGE_ARCH=arch)
    from gswarp.rasterizer import set_compute_depth

    torch.set_num_threads(4)
    device = torch.device("cuda:0" if arch == "cuda" or shared else "cpu")
    scope = nullcontext()
    interop = None
    identity = {}
    if dsl == "forge":
        import taichi_forge as ti
        from gswarp.forge import tile_sort_workspace

        ti.init(arch=getattr(ti, arch), enable_fallback=False)
        provider = "device_prefix" if arch == "vulkan" else "prefix"
        if shared:
            from gswarp.forge import VulkanRGBTraining

            interop = scope = VulkanRGBTraining(args.pair_capacity)
        else:
            scope = tile_sort_workspace(args.pair_capacity, provider=provider)
        if arch == "vulkan":
            diag = ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()
            hardware = json.loads(diag["device_json"])
            identity = {"name": hardware["device_name"], "uuid": hardware["device_uuid"]}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        cuda_uuid = str(props.uuid).replace("-", "")
        if shared and identity["uuid"] != cuda_uuid:
            raise RuntimeError("Vulkan and CUDA selected different physical devices")
        identity = {"name": props.name, "uuid": cuda_uuid}

    def fence():
        if dsl == "forge":
            ti.sync()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    set_compute_depth(False)
    train, train_digest = load_views(args.scene, "train", args.train_views, args.width, device)
    test, _ = load_views(args.scene, "test", args.test_views, args.width, device)
    if args.batch > len(train):
        parser.error("batch exceeds the available training views")
    config = {"points": args.points, "width": args.width, "batch": args.batch,
              "train_views": args.train_views, "seed": args.seed, "train_data_sha256": train_digest}
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if saved and config != saved["config"]:
        parser.error("resume requires the saved training configuration")
    initial = saved["model"] if saved else initialize(args.points, args.seed)
    params = {k: torch.nn.Parameter(v.to(device)) for k, v in initial.items()}
    rates = {"position": 0.002, "color": 0.035, "log_scale": 0.012, "rotation": 0.002, "opacity": 0.02}
    optimizer = torch.optim.Adam([{"params": [p], "lr": rates[k]} for k, p in params.items()], eps=1e-8)
    start = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
    args.output.mkdir(exist_ok=False, parents=True)
    samples, history = [], []
    with scope:
        before, _ = evaluate(params, test, interop)
        for step in range(start, start + args.steps):
            fence()
            capture = step - start + 1 == args.profile_step
            if capture:
                torch.cuda.cudart().cudaProfilerStart()
            tick = time.perf_counter_ns()
            optimizer.zero_grad(set_to_none=True)
            batch = [train[(step + j * len(train) // args.batch) % len(train)] for j in range(args.batch)]
            model = activated(params)
            if interop is None:
                loss = torch.stack([F.l1_loss(render(model, camera), target) for camera, target in batch]).mean()
            else:
                cameras, targets = zip(*batch, strict=True)
                loss = interop.l1_loss(cameras, targets, *model)
            loss.backward()
            optimizer.step()
            fence()
            samples.append((time.perf_counter_ns() - tick) / 1e6)
            if capture:
                torch.cuda.cudart().cudaProfilerStop()
            history.append(loss.detach().item())
        after, image = evaluate(params, test, interop)
    torch.save({"config": config, "step": start + args.steps, "model": {k: p.detach() for k, p in params.items()},
                "optimizer": optimizer.state_dict()}, args.output / "model.pt")
    preview = image.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(preview).save(args.output / "heldout.png")
    steady = samples[min(5, len(samples) - 1):]
    report = {"backend": args.backend, "device": identity, "config": config, "start_step": start,
              "train_views_used": len(train), "test_views_used": len(test), "heldout_psnr_before": before,
              "heldout_psnr_after": after, "step_ms": samples, "steady_median_ms": statistics.median(steady),
              "train_l1": history}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.backend}: {before:.2f} -> {after:.2f} dB, {statistics.median(steady):.2f} ms/update")


if __name__ == "__main__":
    main()
