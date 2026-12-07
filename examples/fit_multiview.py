"""Fit fixed-topology Gaussians to posed NeRF Synthetic RGB(A) views."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_views(scene, split, limit, width, device, *, silhouettes=None, foreground=None, require_alpha=True, auto_tune=False):
    from gswarp import GaussianRasterizationSettings

    manifest_bytes = (scene / f"transforms_{split}.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes)
    frames = manifest["frames"]
    count = min(len(frames), limit)
    if not count:
        raise ValueError(f"No views in {split}")
    def decode(frame):
        path = scene / frame["file_path"]
        with Image.open(path if path.suffix else path.with_suffix(".png")) as image:
            height = max(1, round(width * image.height / image.width))
            rgba = image.convert("RGBA")
            alpha = mask = None
            if silhouettes is not None:
                has_alpha = "A" in image.getbands() or "transparency" in image.info
                if require_alpha and not has_alpha:
                    raise ValueError(f"Seed selection requires explicit training alpha in {path}")
                alpha = np.array(rgba.getchannel("A")) if has_alpha else None
            if foreground is not None:
                mask = np.array(rgba.getchannel("A").resize((width, height), Image.Resampling.BOX))
            rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
            pixels = np.array(rgb.resize((width, height), Image.Resampling.LANCZOS))
        return frame, height, pixels, alpha, mask

    def decoded_frames():
        # Bound native-resolution RGBA and mask storage while yielding in manifest order.
        selected = (frames[i * len(frames) // count] for i in range(count))
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = deque(pool.submit(decode, frame) for frame in islice(selected, 8))
            for frame in selected:
                yield pending.popleft().result()
                pending.append(pool.submit(decode, frame))
            for future in pending:
                yield future.result()

    views = []
    for frame, height, pixels, alpha, mask in decoded_frames():
        if foreground is not None:
            foreground.append(torch.from_numpy(mask > 0).to(device))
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
            prefiltered=False, auto_tune=auto_tune, auto_tune_verbose=False, binning_sort_mode="warp_radix",
        )
        views.append((settings, target))
        if silhouettes is not None:
            silhouettes.append(((view @ projection).numpy(), alpha))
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


def has_object_masks(views):
    return (all(alpha is not None and alpha.any() for _, alpha in views)
            and any(alpha.min() == 0 for _, alpha in views))


def budget_seed_ids(count, keep, cap, mode, seed, *, preserve_budget):
    ids = np.arange(count) if keep is None else np.flatnonzero(keep)
    admitted = len(ids)
    stats = {"admitted_before_cap": admitted, "candidates": count}
    if preserve_budget and cap is not None and admitted < cap:
        mode = "all"
        stats["fallback"] = "insufficient_survivors"
        ids = np.arange(count)
    if not len(ids):
        raise ValueError("The training silhouettes excluded all initial seeds")
    budget = min(len(ids), cap or len(ids))
    if mode == "matched-random":
        ids = np.sort(np.random.default_rng(seed).choice(count, budget, replace=False))
    else:
        ids = ids[:budget]
    stats.update(mode=mode, kept=len(ids), ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest())
    return ids, stats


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


def ssim(images, targets):
    # Gaussian-window RGB SSIM on valid windows, with data range one.
    k = min(11, *images.shape[-2:])
    if k % 2 == 0:
        k -= 1
    x = torch.arange(k, device=images.device, dtype=images.dtype) - k // 2
    g = torch.softmax(-x.square() / (2 * 1.5**2), dim=0)
    window = (g[:, None] * g[None, :]).expand(3, 1, k, k).contiguous()
    moments = torch.cat((images, targets, images.square(), targets.square(), images * targets))
    a, b, aa, bb, ab = F.conv2d(moments, window, groups=3).chunk(5)
    score = ((2 * a * b + .01**2) * (2 * (ab - a*b) + .03**2) /
             ((a.square() + b.square() + .01**2) * (aa - a.square() + bb - b.square() + .03**2)))
    return score.mean((1, 2, 3))


@torch.no_grad()
def evaluate(params, views, rgb_training, foreground, batch_size, *, per_view=None, ssim_fn=ssim):
    model = activated(params)
    rows, preview = [], None
    for start in range(0, len(views), batch_size):
        group = views[start:start + batch_size]
        images = ([render(model, c) for c, _ in group] if rgb_training is None else
                  rgb_training.render([c for c, _ in group], *model))
        if preview is None:
            preview = images[0]
        for j, (image, (_, target)) in enumerate(zip(images, group, strict=True)):
            sq = (image - target).square()
            mask = foreground[start + j]
            masked_mse = (sq * mask).sum() / (3 * mask.sum())
            row = [-10 * sq.mean().clamp_min(1e-12).log10(), ssim_fn(image[None], target[None])[0],
                   -10 * masked_mse.clamp_min(1e-12).log10(), (image - target).abs().mean()]
            if per_view is not None:
                m = mask[None, None].float()
                band = (F.max_pool2d(m, 5, 1, 2) + F.max_pool2d(-m, 5, 1, 2))[0, 0]
                band_mse = (sq * band).sum() / (3 * band.sum())
                row.append(-10 * band_mse.clamp_min(1e-12).log10())
            rows.append(torch.stack(row))
    values = torch.stack(rows).cpu()
    keys = ("psnr", "ssim", "foreground_psnr", "mae")
    if per_view is not None:
        keys += ("silhouette_edge_psnr",)
        per_view.extend({k: v.item() if v.isfinite() else None for k, v in zip(keys, row)} for row in values)
    return {k: v.nanmean().item() if v.isfinite().any() else None for k, v in zip(keys, values.T)}, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path, help="Fresh output directory for this run")
    parser.add_argument(
        "--backend", choices=("warp-cpu", "warp-cuda", "forge-cpu", "forge-cuda", "forge-vulkan", "forge-vulkan-cuda"),
        help="Override GSWARP_DSL and GSWARP_ARCH. By default use Warp on CUDA when available, otherwise CPU.",
    )
    parser.add_argument("--auto-tune", action="store_true", help="Enable gswarp runtime tuning for these views")
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--train-views", type=int, default=16)
    parser.add_argument("--test-views", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64, help="Additional optimizer updates")
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--pair-capacity", type=int, default=131072)
    parser.add_argument("--forge-sort", choices=("native", "prefix"),
                        help="Forge tile sorting provider (default: native radix)")
    parser.add_argument("--vulkan-sort-dxc", type=Path,
                        help="Use a FidelityFX sort Graph for single-view Vulkan CUDA training (SPIR-V DXC path)")
    parser.add_argument("--rgb-adjoint-graph", "--vulkan-adjoint-graph", action="store_true",
                        help="Replay the batched Forge RGB L1 backward pass on CUDA or Vulkan")
    parser.add_argument("--cuda-rgb-batch", action="store_true",
                        help="Use the Forge CUDA multi-view RGB workspace for evaluation and L1 training")
    parser.add_argument("--cuda-device-count", action="store_true",
                        help="Overlap pair-count readback with Forge CUDA sorting when --pair-capacity fits the view")
    parser.add_argument("--resume", type=Path, help="Restore model, Adam moments and camera cursor")
    parser.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=True,
                        help="Use fused Adam on Torch CUDA parameters (default: enabled)")
    parser.add_argument("--resume-lr-factor", type=float,
                        help="Multiply restored Adam learning rates once at the start of this segment")
    parser.add_argument("--profile-step", type=int, help="Capture this one-based update with Nsight Systems")
    parser.add_argument("--time-phases", action="store_true",
                        help="Measure completed first, warmup and steady update groups at their boundaries")
    parser.add_argument("--fence-steps", action="store_true",
                        help="Measure isolated completed updates by waiting for the device after each step")
    parser.add_argument("--seed-selection", choices=("auto", "all", "silhouette", "matched-random"), default="auto",
                        help="Auto selects silhouettes for an oversampled fixed budget with usable training alpha")
    parser.add_argument("--seed-cap", type=int, help="Keep at most this many seeds, in original candidate order")
    parser.add_argument("--mask-provider", choices=("auto", "vulkan-spd", "torch-integral"), default="auto",
                        help="Auto uses Vulkan SPD on Vulkan with explicit compiler inputs, otherwise Torch integral")
    parser.add_argument("--seed-half-extent", type=float, default=0.09, help="World-space half-width of each seed box")
    parser.add_argument("--spd-source", type=Path)
    parser.add_argument("--glslang", type=Path)
    args = parser.parse_args()
    if min(args.points, args.width, args.train_views, args.test_views, args.batch, args.steps,
           args.pair_capacity) < 1:
        parser.error("counts and dimensions must be positive")
    if args.profile_step is not None and not 1 <= args.profile_step <= args.steps:
        parser.error("profile-step must select an update in this run")
    if args.seed_cap is not None and not 1 <= args.seed_cap <= args.points:
        parser.error("seed-cap must be between one and the number of candidate points")
    if args.resume_lr_factor is not None and (args.resume is None or not math.isfinite(args.resume_lr_factor)
                                               or args.resume_lr_factor <= 0):
        parser.error("resume-lr-factor requires --resume and a positive finite factor")
    if args.backend is None:
        from gswarp._internal.backends.dsl import requested_arch, selected_dsl

        dsl = selected_dsl()
        arch = requested_arch(dsl)
        if arch is None:
            arch = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
        args.backend = f"{dsl}-{arch}"
    shared = args.backend == "forge-vulkan-cuda"
    if args.forge_sort and (args.backend not in ("forge-cuda", "forge-vulkan", "forge-vulkan-cuda") or args.vulkan_sort_dxc):
        parser.error("--forge-sort requires a Forge GPU backend and is exclusive with --vulkan-sort-dxc")
    if args.vulkan_sort_dxc and not shared:
        parser.error("--vulkan-sort-dxc requires --backend forge-vulkan-cuda")
    if args.rgb_adjoint_graph and not (shared or args.cuda_rgb_batch):
        parser.error("--rgb-adjoint-graph requires forge-vulkan-cuda or forge-cuda with --cuda-rgb-batch")
    if (args.cuda_rgb_batch or args.cuda_device_count) and args.backend != "forge-cuda":
        parser.error("--cuda-rgb-batch and --cuda-device-count are available on --backend forge-cuda")
    dsl, arch = args.backend.split("-")[:2]
    if arch == "cpu" and args.profile_step is not None:
        parser.error("--profile-step uses the GPU profiler and requires GPU execution")
    os.environ.update(GSWARP_DSL=dsl, GSWARP_ARCH=arch)
    from gswarp.rasterizer import set_compute_depth

    torch.set_num_threads(4)
    device = torch.device("cuda:0" if arch == "cuda" or shared else "cpu")
    scope = nullcontext()
    rgb_training = None
    identity = {}
    if dsl == "forge":
        import taichi_forge as ti
        from gswarp.forge import tile_sort_workspace

        ti.init(arch=getattr(ti, arch), enable_fallback=False)
        if shared or args.cuda_rgb_batch:
            from gswarp.forge import RGBTraining

            rgb_training = scope = RGBTraining(args.pair_capacity, sort_compiler_path=args.vulkan_sort_dxc,
                                               adjoint_graph=args.rgb_adjoint_graph, sort_provider=args.forge_sort)
        elif arch != "cpu":
            provider = args.forge_sort or "native"
            if arch == "vulkan" or args.cuda_device_count:
                provider = "device_" + provider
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
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        elif dsl == "forge":
            ti.sync()

    set_compute_depth(False)
    begin = time.perf_counter()
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    mode = args.seed_selection
    if mode == "auto":
        if saved:
            mode = saved["config"].get("seed_selection", "all")
        elif args.seed_cap is None or args.seed_cap == args.points:
            mode = "all"
    silhouettes = [] if mode != "all" else None
    train, train_digest = load_views(args.scene, "train", args.train_views, args.width, device,
                                    silhouettes=silhouettes, require_alpha=mode != "auto", auto_tune=args.auto_tune)
    if mode == "auto":
        mode = "silhouette" if has_object_masks(silhouettes) else "all"
        if mode == "all":
            silhouettes = None
    foreground = []
    test, test_digest = load_views(args.scene, "test", args.test_views, args.width, device, foreground=foreground, auto_tune=args.auto_tune)
    if args.batch > len(train):
        parser.error("batch exceeds the available training views")
    config = {"points": args.points, "width": args.width, "batch": args.batch,
              "train_views": args.train_views, "seed": args.seed, "train_data_sha256": train_digest}
    if args.seed_cap is not None:
        config["seed_cap"] = args.seed_cap
    if silhouettes is not None:
        digest = hashlib.sha256()
        for _, alpha in silhouettes:
            digest.update(np.asarray(alpha.shape, dtype="<i4").tobytes())
            digest.update(alpha)
        config.update(seed_selection=mode, seed_half_extent=args.seed_half_extent,
                      train_alpha_sha256=digest.hexdigest())
    if saved and config != saved["config"]:
        parser.error("resume requires the saved training configuration")
    initial = saved["model"] if saved else initialize(args.points, args.seed)
    fence()
    mask_start = time.perf_counter()
    selection = saved.get("selection", {}) if saved else {}
    keep = None
    provider = args.mask_provider
    if silhouettes is not None and not saved:
        xyz = initial["position"].numpy()
        spd_inputs = arch == "vulkan" and args.spd_source and args.glslang
        if provider == "auto":
            provider = "vulkan-spd" if spd_inputs else "torch-integral"
        if provider == "vulkan-spd":
            if not spd_inputs:
                parser.error("vulkan-spd requires a Vulkan backend, --spd-source and --glslang")
            from gswarp.forge import silhouette_seed_mask
            keep = silhouette_seed_mask(xyz, silhouettes, half_extent=args.seed_half_extent,
                                        source_path=args.spd_source, compiler_path=args.glslang)
        else:
            from gswarp._internal.silhouette import integral_seed_mask
            keep = integral_seed_mask(xyz, silhouettes, half_extent=args.seed_half_extent, device=device)
    if not saved and (keep is not None or args.seed_cap is not None):
        ids, selection = budget_seed_ids(args.points, keep, args.seed_cap, mode, args.seed,
                                         preserve_budget=args.seed_selection == "auto")
        if selection["mode"] != mode:
            # Resume this uniformly initialized model with its effective configuration.
            for key in ("seed_selection", "seed_half_extent", "train_alpha_sha256"):
                del config[key]
        selection["provider"] = provider if keep is not None else None
        initial = {k: v[torch.from_numpy(ids)] for k, v in initial.items()}
    del silhouettes
    fence()
    selection_ms = (time.perf_counter() - mask_start) * 1000
    params = {k: torch.nn.Parameter(v.to(device)) for k, v in initial.items()}
    rates = {"position": 0.002, "color": 0.035, "log_scale": 0.012, "rotation": 0.002, "opacity": 0.02}
    fused_adam = True if device.type == "cuda" and args.fused_adam else None
    foreach = False if fused_adam or device.type == "cpu" else None
    optimizer = torch.optim.Adam([{"params": [p], "lr": rates[k]} for k, p in params.items()],
                                 eps=1e-8, fused=fused_adam, foreach=foreach)
    start = 0
    if saved:
        # Adam chooses the step counter device from the incoming group at restore time.
        state = saved["optimizer"]
        groups = [dict(group, fused=fused_adam, foreach=foreach) for group in state["param_groups"]]
        optimizer.load_state_dict(dict(state, param_groups=groups))
        if args.resume_lr_factor is not None:
            for group in optimizer.param_groups:
                group["lr"] *= args.resume_lr_factor
        start = saved["step"]
    args.output.mkdir(exist_ok=False, parents=True)
    samples, history, loss_blocks = [], [], []
    stream_timing = device.type == "cuda" and not args.fence_steps
    boundaries = []
    event_blocks = deque()
    with scope:
        before, _ = evaluate(params, test, rgb_training, foreground, args.batch)
        if stream_timing:
            boundaries.append(torch.cuda.Event(enable_timing=True))
            boundaries[0].record()
        phase_ends = {}
        warmup_end = min(5, args.steps)
        phase_steps = {1, warmup_end, args.steps} if args.time_phases else set()
        if phase_steps:
            fence()
        train_start = time.perf_counter()
        for step in range(start, start + args.steps):
            capture = step - start + 1 == args.profile_step
            if capture:
                fence()
                torch.cuda.cudart().cudaProfilerStart()
            tick = time.perf_counter_ns()
            optimizer.zero_grad(set_to_none=True)
            batch = [train[(step + j * len(train) // args.batch) % len(train)] for j in range(args.batch)]
            model = activated(params)
            if rgb_training is None:
                loss = torch.stack([F.l1_loss(render(model, camera), target) for camera, target in batch]).mean()
            else:
                cameras, targets = zip(*batch, strict=True)
                loss = rgb_training.l1_loss(cameras, targets, *model)
            loss.backward()
            optimizer.step()
            if stream_timing:
                boundary = torch.cuda.Event(enable_timing=True)
                boundary.record()
                boundaries.append(boundary)
                if len(boundaries) == 1025:
                    event_blocks.append(boundaries)
                    boundaries = [boundary]
                    while event_blocks and event_blocks[0][-1].query():
                        completed = event_blocks.popleft()
                        samples.extend(a.elapsed_time(b) for a, b in zip(completed, completed[1:]))
            update = step - start + 1
            if args.fence_steps or capture or update in phase_steps:
                fence()
                if update in phase_steps:
                    phase_ends[update] = time.perf_counter()
            if not stream_timing:
                samples.append((time.perf_counter_ns() - tick) / 1e6)
            if capture:
                torch.cuda.cudart().cudaProfilerStop()
            history.append(loss.detach())
            if len(history) == 1024:
                loss_blocks.append(torch.stack(history))
                history.clear()
        # The one loss transfer also completes the CUDA stream events, including
        # Vulkan work handed back to Torch via the interop semaphore.
        if history:
            loss_blocks.append(torch.stack(history))
        losses = loss_blocks[0] if len(loss_blocks) == 1 else torch.cat(loss_blocks)
        history = losses.cpu().tolist()
        train_wall_s = time.perf_counter() - train_start
        if stream_timing:
            event_blocks.append(boundaries)
            while event_blocks:
                completed = event_blocks.popleft()
                samples.extend(a.elapsed_time(b) for a, b in zip(completed, completed[1:]))
        after, image = evaluate(params, test, rgb_training, foreground, args.batch)
    torch.save({"config": config, "step": start + args.steps, "model": {k: p.detach() for k, p in params.items()},
                "optimizer": optimizer.state_dict(), "selection": selection}, args.output / "model.pt")
    preview = image.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(preview).save(args.output / "heldout.png")
    steady = samples[min(5, len(samples) - 1):]
    report = {"backend": args.backend, "rgb_batch": rgb_training is not None, "auto_tune": args.auto_tune, "device": identity, "config": config, "start_step": start,
              "rgb_adjoint_graph": args.rgb_adjoint_graph, "fused_adam": bool(fused_adam),
              "train_views_used": len(train), "test_views_used": len(test), "test_data_sha256": test_digest,
              "heldout_psnr_before": before["psnr"], "heldout_psnr_after": after["psnr"],
              "heldout_before": before, "heldout_after": after, "selection": selection,
              "gaussians": len(params["position"]), "selection_ms": selection_ms,
              "learning_rates": {k: group["lr"] for k, group in zip(params, optimizer.param_groups, strict=True)},
              "load_train_eval_save_s": time.perf_counter() - begin,
              "step_timing": "cuda_stream_interval" if stream_timing else "host_completed_update",
              "train_wall_s": train_wall_s, "step_ms": samples, "steady_median_ms": statistics.median(steady),
              "train_l1": history}
    if args.time_phases:
        report["completed_update_phases"] = {
            "first_ms": 1000 * (phase_ends[1] - train_start),
            "warmup_steps": warmup_end - 1,
            "warmup_mean_ms": (1000 * (phase_ends[warmup_end] - phase_ends[1]) / (warmup_end - 1)
                               if warmup_end > 1 else None),
            "steady_steps": args.steps - warmup_end,
            "steady_mean_ms": (1000 * (phase_ends[args.steps] - phase_ends[warmup_end]) / (args.steps - warmup_end)
                               if args.steps > warmup_end else None),
        }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.backend}: {before['psnr']:.2f} -> {after['psnr']:.2f} dB, {statistics.median(steady):.2f} ms/update")


if __name__ == "__main__":
    main()
