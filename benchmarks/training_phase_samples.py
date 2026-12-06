"""Sample ordinary training steps, photometric intervals and density updates on Truck.

Use a 10-step and a trained PLY, the original COLMAP cameras, and a per-step
training CSV. Use --ordinary-steps to include dense Adam and density statistics.
"""

import argparse
import cProfile
import csv
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import pstats
import random
from statistics import mean
import sys
from time import perf_counter

import numpy as np
from plyfile import PlyData

from checkpoint_replay import load_views
from estimate_training_schedule import PHASES
from gswarp.fused_ssim import clear_fused_ssim_caches, fused_ssim
from warp_versions import rasterizer, torch, wp


def parameters(points, ids, scale_factor):
    def columns(names):
        values = np.stack([points[name][ids] for name in names], axis=1)
        return torch.from_numpy(values).cuda()

    def fields(prefix, count):
        return columns([prefix + str(i) for i in range(count)])

    count = len(ids)
    return [
        value.detach().requires_grad_()
        for value in (
            columns(("x", "y", "z")),
            fields("f_dc_", 3).reshape(count, 1, 3),
            fields("f_rest_", 45).reshape(count, 3, 15).transpose(1, 2).contiguous(),
            fields("scale_", 3) + float(np.log(scale_factor)),
            fields("rot_", 4),
            columns(["opacity"]),
        )
    ]


def photometric_loss(image, target, ssim=fused_ssim):
    return 0.8 * (image - target).abs().mean() + 0.2 * (1 - ssim(image.unsqueeze(0), target.unsqueeze(0)))


def profile_dispatch(step, order, mode, start):
    # cProfile changes Python timing and queue depth. Always use extra calls.
    torch.cuda.synchronize()
    with cProfile.Profile() as prof:
        for j, i in enumerate(order):
            step(i, mode, start + j)
    torch.cuda.synchronize()
    calls = []
    for (_, _, name), (_, count, _, cumulative, callers) in pstats.Stats(prof).stats.items():
        if name in ("from_torch", "torch_launch_array", "set_launch_params") or "'item' of" in name:
            calls.append(
                dict(
                    name=name,
                    count=count,
                    cumulative_ms=1000 * cumulative,
                    callers=[
                        dict(file=Path(file).name, name=caller, count=nc, cumulative_ms=1000 * ct)
                        for (file, _, caller), (_, nc, _, ct) in callers.items()
                    ],
                )
            )
    return calls


def measure_preprocess_host(preprocess_module, step, order, mode, start):
    from unittest.mock import patch

    preprocess = preprocess_module.preprocess_gaussians
    samples = []

    def timed(*args, **kwargs):
        t = perf_counter()
        outputs = preprocess(*args, **kwargs)
        samples.append(1000 * (perf_counter() - t))
        return outputs

    torch.cuda.synchronize()
    with patch.object(preprocess_module, "preprocess_gaussians", timed):
        for j, i in enumerate(order * 4):
            step(i, mode, start + j)
    torch.cuda.synchronize()
    return samples


def sample(args, projection_modes=None):
    sys.path.insert(0, str(args.cuda_package.resolve()))
    sys.path.insert(0, str(args.cuda_ssim.resolve()))
    import diff_gaussian_rasterization as native
    from fused_ssim import fused_ssim as native_ssim
    import fused_ssim_cuda

    binaries = [Path(module.__file__).resolve() for module in (native._C, fused_ssim_cuda)]
    assert all(
        path.is_relative_to(base.resolve())
        for path, base in zip(binaries, (args.cuda_package, args.cuda_ssim))
    )
    views = load_views(args, colmap_holdout=8, offset=args.view_offset)
    targets = [v.target[0].cpu() for v in views]
    masks = [torch.ones_like(t[:1]) for t in targets] if args.upload_opaque_mask else None
    for v in views:
        v.target = None
    with args.scalars.open(encoding="utf-8-sig") as f:
        counts = [int(float(row["total_points"])) for row in csv.DictReader(f)]
    early = PlyData.read(args.early_ply)["vertex"].data
    final = PlyData.read(args.checkpoint / "point_cloud/iteration_30000/point_cloud.ply")["vertex"].data
    perm = np.random.default_rng(533).permutation(len(final))
    empty = torch.empty(0, device="cuda")
    result = dict(
        warp=wp.__version__,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        native_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries],
        views=[v.name for v in views],
        block_count=args.blocks,
        seed=args.seed,
        ordinary_steps=args.ordinary_steps,
        isolated_allocator=args.isolate_allocator,
        upload_opaque_mask=args.upload_opaque_mask,
        consecutive=args.consecutive,
        point_limit=args.point_limit,
        rows=[],
    )
    if projection_modes:
        result["projection_base"] = args.projection_base
        result["projection_alternative"] = args.projection_alternative
    if args.event_source:
        sys.path.insert(0, str(args.event_source.resolve()))
        spec = importlib.util.spec_from_file_location(
            "training_model_probe", args.event_source / "scene/gaussian_model.py"
        )
        model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_module)
        result["event_source_sha256"] = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
        result["events"] = []
    cameras = sorted(
        json.loads((args.checkpoint / "cameras.json").read_text()), key=lambda v: v["img_name"]
    )
    centers = np.asarray([v["position"] for i, v in enumerate(cameras) if i % 8])
    extent = 1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()
    phases = PHASES if not args.sensitivity else PHASES[1:7]
    if args.compare_adam_graph:
        from adam_graph import PersistentAdam, compare_updates

        result["adam_correctness"] = compare_updates()
    if args.compare_density:
        from densification_stats import update_stats
    if args.compare_loss_graph:
        t = perf_counter()
        rgb = torch.zeros_like(targets[0], device="cuda", requires_grad=True)
        target = torch.zeros_like(rgb, requires_grad=False)
        if any(x.shape != target.shape for x in targets):
            raise ValueError("Loss capture requires equally sized training images")
        captured_loss = torch.cuda.make_graphed_callables(photometric_loss, (rgb, target))
        torch.cuda.synchronize()
        result["loss_capture_ms"] = 1000 * (perf_counter() - t)
    if args.engine or args.compare_adam_graph or args.consecutive:
        result["queued_blocks"] = []
    for lo, hi, degree in phases:
        if args.phase_starts and lo not in args.phase_starts:
            continue
        sampled_events = {1: 600, 3000: 6000, 10000: 14900}
        if args.event_source and lo not in sampled_events:
            continue
        n = round(mean(counts[lo - 1 : hi]))
        points = early if lo == 1 else final
        ids = np.arange(len(points)) if lo == 1 else perm[:n]
        if args.point_limit and len(ids) > args.point_limit:
            ids = ids[: args.point_limit]
        if args.ordinary_steps:
            ids = np.sort(ids)  # Keep the original parameter order and locality.
        factor = (len(points) / len(ids)) ** (1 / 3) if args.sensitivity else 1.0
        raw = parameters(points, ids, factor)
        if args.ordinary_steps:
            initial = [v.detach().cpu() for v in raw]
            exposure = torch.zeros((len(centers), 3, 4), device="cuda", requires_grad=True)
            exposure_adam = torch.optim.Adam([exposure])
            radii_max = torch.zeros(len(ids), device="cuda")
            accum = torch.zeros((len(ids), 1), device="cuda")
            denom = torch.zeros_like(accum)
            if (args.compare_trainer or args.compare_density) and lo >= 15000:
                fixed_xy = torch.zeros_like(raw[0])
        settings = [v.settings._replace(sh_degree=degree) for v in views]
        cuda_settings = [
            native.GaussianRasterizationSettings(
                **{k: getattr(v, k) for k in native.GaussianRasterizationSettings._fields}
            )
            for v in settings
        ]

        def step(i, mode, iteration):
            if args.ordinary_steps:
                progress = min(iteration / 30000, 1.0)
                lr = extent * math.exp((1 - progress) * math.log(0.00016) + progress * math.log(0.0000016))
                if mode in ("adam_graph", "device_adam"):
                    persistent.lr.fill_(lr)
                else:
                    adam.param_groups[0]["lr"] = lr
            xyz, dc, rest, scale, rot, op = raw
            skip_screen_grad = iteration >= 15000 and mode in (
                "no_screen",
                "late_inputs",
                "fused_late",
                "cuda_fused_late",
                "cuda_late",
            )
            skip_ids = mode in ("mask_stats", "warp_stats", "cuda_stats") or (
                iteration >= 15000
                and mode in ("no_ids", "late_inputs", "fused_late", "cuda_fused_late", "cuda_late")
            )
            if skip_screen_grad:
                xy = fixed_xy
            else:
                xy = torch.zeros_like(xyz, requires_grad=True) + 0
                xy.retain_grad()
            values = dict(
                means3D=xyz,
                means2D=xy,
                sh=torch.cat((dc, rest), dim=1),
                opacities=op.sigmoid(),
                scales=scale.exp(),
                rotations=torch.nn.functional.normalize(rot),
                colors_precomp=empty,
                cov3Ds_precomp=empty,
            )
            if mode in ("cuda", "cuda_fused_late", "cuda_stats", "cuda_late"):
                out = native.rasterize_gaussians(**values, raster_settings=cuda_settings[i])
                ssim = native_ssim
            else:
                out = rasterizer.rasterize_gaussians(**values, raster_settings=settings[i])
                ssim = fused_ssim
            image = out[0].clamp(0, 1)
            visible = None if skip_ids else (out[1] > 0).nonzero()
            if masks is not None:
                image *= masks[i].cuda()  # Graphdeco's RGB camera owns an all-ones CPU alpha mask.
            target = targets[i].cuda()
            loss = (
                captured_loss(image, target)
                if mode == "loss_graph"
                else photometric_loss(image, target, ssim)
            )
            loss.backward()
            if args.ordinary_steps:
                loss.item()  # Training logger's scalar synchronization.
                with torch.no_grad():
                    if iteration < 15000:
                        if mode in ("warp_stats", "cuda_stats"):
                            update_stats(out[1], xy.grad, radii_max, accum, denom)
                        elif mode == "mask_stats":
                            positive = out[1] > 0
                            radii_max.copy_(
                                torch.where(positive, torch.maximum(radii_max, out[1]), radii_max)
                            )
                            accum.add_(
                                torch.where(
                                    positive[:, None], torch.norm(xy.grad[:, :2], dim=-1, keepdim=True), 0.0
                                )
                            )
                            denom.add_(positive[:, None])
                        else:
                            radii_max[visible] = torch.maximum(radii_max[visible], out[1][visible])
                            accum[visible] += torch.norm(xy.grad[visible, :2], dim=-1, keepdim=True)
                            denom[visible] += 1
                    exposure_adam.step()
                    exposure_adam.zero_grad(set_to_none=True)
                    if mode in ("adam_graph", "device_adam"):
                        persistent.step()
                    else:
                        adam.step()
                        adam.zero_grad(set_to_none=True)
            else:
                for p in raw:
                    p.grad = None
            return out[0].grad_fn.num_rendered, None if visible is None else len(visible), out[1].detach()

        for block in range(args.blocks):
            rng = random.Random(args.seed + lo + block // 2)
            order = list(range(len(views)))
            rng.shuffle(order)
            modes = [args.engine] if args.engine else ["cuda", "gswarp"]
            if args.event_source:
                modes = ["gswarp"]
            if args.compare_adam_graph:
                modes = ["gswarp", "aa", "device_adam", "adam_graph"]
            if args.compare_loss_graph:
                modes = ["gswarp", "aa", "loss_graph", "cuda"]
            if args.compare_trainer:
                modes = ["gswarp", "aa", "fused_adam", "cuda", "cuda_fused_late"]
                if lo >= 15000:
                    modes.extend(("late_inputs", "fused_late"))
            if args.compare_density:
                modes = ["gswarp", "aa", "cuda"]
                modes += (
                    ["mask_stats", "warp_stats", "cuda_stats"]
                    if lo < 15000
                    else ["no_ids", "no_screen", "late_inputs", "cuda_late"]
                )
            if projection_modes:
                modes = ["gswarp", "projection_base", "aa", "cuda"]
                if args.projection_alternative:
                    modes.append("projection_alternative")
            rng.shuffle(modes)
            if block % 2:
                modes.reverse()
                order.reverse()
            for mode in modes:
                if projection_modes:
                    preprocess_module, functions = projection_modes
                    preprocess_module.preprocess_gaussians = functions.get(mode, functions["gswarp"])
                if args.isolate_allocator:
                    # Separate runs of the two trainers normally own separate allocators.
                    torch.cuda.synchronize()
                    rasterizer.clear_warp_caches()
                    if not args.compare_loss_graph:
                        clear_fused_ssim_caches()
                    gc.collect()
                    torch.cuda.empty_cache()
                iteration = (lo + hi) // 2
                if args.ordinary_steps:
                    with torch.no_grad():
                        for v, base in zip(raw, initial):
                            v.copy_(base)
                        radii_max.zero_()
                        accum.zero_()
                        denom.zero_()
                    groups = [
                        dict(params=[v], lr=lr, name=name)
                        for v, lr, name in zip(
                            raw,
                            (0.0, 0.0025, 0.0025 / 20, 0.005, 0.001, 0.025),
                            ("xyz", "f_dc", "f_rest", "scaling", "rotation", "opacity"),
                        )
                    ]
                    torch.cuda.synchronize()
                    setup_start = perf_counter()
                    if mode in ("adam_graph", "device_adam"):
                        persistent = PersistentAdam(groups, capture=mode == "adam_graph")
                        adam = persistent.optimizer
                    else:
                        options = (
                            {"fused": True}
                            if mode in ("fused_adam", "fused_late", "cuda_fused_late")
                            else {}
                        )
                        adam = torch.optim.Adam(groups, eps=1e-15, **options)
                    torch.cuda.synchronize()
                    setup_ms = 1000 * (perf_counter() - setup_start)
                for idx in order if args.isolate_allocator else order[:2]:
                    step(idx, mode, iteration)
                torch.cuda.synchronize()
                free, capacity = torch.cuda.mem_get_info()
                for j, i in enumerate(order):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t = perf_counter()
                    start.record()
                    pairs, visible, last_radii = step(i, mode, iteration + j)
                    end.record()
                    end.synchronize()
                    wall_ms = 1000 * (perf_counter() - t)
                    result["rows"].append(
                        dict(
                            lo=lo,
                            hi=hi,
                            degree=degree,
                            n=len(ids),
                            footprint_factor=factor,
                            view=i,
                            block=block,
                            mode=mode,
                            event_ms=start.elapsed_time(end),
                            wall_ms=wall_ms,
                            visible=visible,
                            pairs=pairs,
                            free_at_start=free,
                            device_capacity=capacity,
                            torch_reserved=torch.cuda.memory_reserved(),
                            optimizer_setup_ms=setup_ms if args.ordinary_steps else None,
                        )
                    )
                if "queued_blocks" in result:
                    # The trainer synchronizes at the loss scalar before Adam, then
                    # can submit the next frame while the previous update is pending.
                    queued_order = order * args.queued_repeats
                    t = perf_counter()
                    for j, i in enumerate(queued_order):
                        step(i, mode, iteration + len(order) + j)
                    torch.cuda.synchronize()
                    result["queued_blocks"].append(
                        dict(
                            lo=lo,
                            block=block,
                            mode=mode,
                            steps=len(queued_order),
                            order=queued_order,
                            wall_ms=1000 * (perf_counter() - t),
                        )
                    )
                if args.event_source:
                    model = model_module.GaussianModel(3)
                    (
                        model._xyz,
                        model._features_dc,
                        model._features_rest,
                        model._scaling,
                        model._rotation,
                        model._opacity,
                    ) = raw
                    model.optimizer, model.max_radii2D, model.xyz_gradient_accum, model.denom = (
                        adam,
                        radii_max,
                        accum,
                        denom,
                    )
                    model.percent_dense = 0.01
                    event = sampled_events[lo]
                    t = perf_counter()
                    with torch.no_grad():
                        model.densify_and_prune(
                            0.0002, 0.005, extent, 20 if event > 3000 else None, last_radii
                        )
                        torch.cuda.synchronize()
                        update_ms = 1000 * (perf_counter() - t)
                        t = perf_counter()
                        if event % 3000 == 0:
                            model.reset_opacity()
                        torch.cuda.synchronize()
                    result["events"].append(
                        dict(
                            iteration=event,
                            before=len(ids),
                            after=len(model.get_xyz),
                            block=block,
                            update_ms=update_ms,
                            reset_ms=1000 * (perf_counter() - t) if event % 3000 == 0 else 0,
                        )
                    )
                    del model
                if args.ordinary_steps:
                    if (
                        args.profile_dispatch
                        and block == args.blocks - 1
                        and mode in ("gswarp", "cuda", "projection_base", "projection_alternative")
                    ):
                        profile_start = iteration + (1 + args.queued_repeats) * len(order)
                        calls = profile_dispatch(step, order, mode, profile_start)
                        result.setdefault("dispatch", []).append(
                            dict(lo=lo, mode=mode, steps=len(order), calls=calls)
                        )
                        if projection_modes and mode != "cuda":
                            durations = measure_preprocess_host(
                                preprocess_module, step, order, mode, profile_start + len(order)
                            )
                            result.setdefault("preprocess_host_ms", []).append(
                                dict(lo=lo, mode=mode, samples=durations)
                            )
                    if mode in ("adam_graph", "device_adam"):
                        del persistent
                        for p in raw:
                            p.grad = None
                    del adam
            args.output.write_text(json.dumps(result) + "\n", encoding="utf8")
        print(lo, hi, len(ids), flush=True)
        raw.clear()
    result["peak_torch_reserved"] = torch.cuda.max_memory_reserved()
    args.output.write_text(json.dumps(result) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "cuda-package", "cuda-ssim", "early-ply", "scalars", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--views", type=int, default=8)
    p.add_argument("--max-width", type=int, default=1600)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--seed", type=int, default=911)
    p.add_argument("--view-offset", type=int, default=0)
    p.add_argument(
        "--queued-repeats", type=int, default=1, help="Camera cycles per consecutive wall-clock block."
    )
    p.add_argument(
        "--projection-base", help="Compare the current projection host code with a compatible Git revision."
    )
    p.add_argument(
        "--projection-alternative", help="Include a second compatible Git revision in the same blocks."
    )
    p.add_argument(
        "--profile-dispatch", action="store_true", help="Profile extra ordinary steps after timing."
    )
    p.add_argument(
        "--compare-trainer",
        action="store_true",
        help="Compare fused Adam and late-stage density input removal on both rasterizers.",
    )
    p.add_argument(
        "--compare-density",
        action="store_true",
        help="Compare dense and indexed density statistics, then isolate the unused late inputs.",
    )
    p.add_argument(
        "--point-limit", type=int, help="Cap point selection on the CPU for small-object experiments."
    )
    p.add_argument(
        "--compare-loss-graph",
        action="store_true",
        help="Compare serialized automatic loss capture, eager, A/A and native CUDA in ordinary steps.",
    )
    p.add_argument(
        "--upload-opaque-mask",
        action="store_true",
        help="Include the RGB trainer's CPU alpha mask copy and multiply.",
    )
    p.add_argument(
        "--consecutive",
        action="store_true",
        help="Time additional consecutive camera blocks without per-step event fences.",
    )
    p.add_argument(
        "--engine",
        choices=("gswarp", "cuda"),
        help="Run one engine per process for a memory-isolation control.",
    )
    p.add_argument("--phase-starts", type=int, nargs="+", choices=[phase[0] for phase in PHASES])
    p.add_argument("--sensitivity", action="store_true")
    p.add_argument(
        "--ordinary-steps",
        action="store_true",
        help="Measure dense Adam, logging sync and density statistics as well.",
    )
    p.add_argument(
        "--event-source",
        type=Path,
        help="Run sampled density updates from this Graphdeco training checkout.",
    )
    p.add_argument(
        "--isolate-allocator",
        action="store_true",
        help="Release prior engine workspaces and warm all sample cameras before each block.",
    )
    p.add_argument(
        "--compare-adam-graph",
        action="store_true",
        help="Compare captured and eager Adam in the ordinary full step for fixed topology.",
    )
    args = p.parse_args()
    if args.queued_repeats < 1 or (args.queued_repeats > 1 and not args.consecutive):
        p.error("extra camera cycles require --consecutive and a positive repeat count")
    if args.projection_alternative and not args.projection_base:
        p.error("--projection-alternative requires --projection-base")
    if args.profile_dispatch and (not args.ordinary_steps or args.event_source):
        p.error("--profile-dispatch requires ordinary steps with fixed topology")
    if sum(map(bool, (args.compare_density, args.compare_trainer, args.projection_base))) > 1:
        p.error("select one ordinary-step comparison at a time")
    if (args.compare_trainer or args.compare_density or args.projection_base) and (
        not args.ordinary_steps
        or args.engine
        or args.event_source
        or args.compare_adam_graph
        or args.compare_loss_graph
        or not args.consecutive
    ):
        p.error("trainer comparisons require paired consecutive ordinary steps")
    if args.compare_adam_graph and (not args.ordinary_steps or args.event_source):
        p.error("--compare-adam-graph requires ordinary steps with fixed topology")
    if args.event_source and not args.ordinary_steps:
        p.error("--event-source requires --ordinary-steps")
    if args.compare_loss_graph and (
        not args.ordinary_steps or args.event_source or args.compare_adam_graph or args.engine
    ):
        p.error("--compare-loss-graph requires ordinary steps and owns the list of engines")
    if args.point_limit is not None and args.point_limit < 1:
        p.error("--point-limit must be positive")
    if args.projection_base:
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from small_raster_overhead import archive_module
        from gswarp._internal.backends.warp import preprocess_ops

        current = preprocess_ops.preprocess_gaussians
        with TemporaryDirectory() as folder, patch.object(preprocess_ops, "preprocess_gaussians", current):
            functions = {"gswarp": current}
            for name, revision in (
                ("projection_base", args.projection_base),
                ("projection_alternative", args.projection_alternative),
            ):
                if revision:
                    source_dir = Path(folder) / name
                    source_dir.mkdir()
                    mod = archive_module(source_dir, "preprocess_ops", revision)
                    if not args.isolate_allocator:
                        mod._C4_LAUNCH_CACHE_FWD_PREPROCESS = {}
                    functions[name] = mod.preprocess_gaussians
            sample(args, (preprocess_ops, functions))
    else:
        sample(args)
