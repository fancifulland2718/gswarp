"""Replay black-background, SH3 Graphdeco checkpoints on Warp and native CUDA.

Supply the training image directory and either Blender transforms_train.json or
the checkpoint's COLMAP cameras.json. All parameter activation precedes timing.
"""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData

from binning_readback import intervention, native_forward
from gswarp.fused_ssim import fused_ssim
from gswarp._internal.backends.warp import backward_kernels, backward_ops
from raster_visibility_cost import stage_markers
from pixel_group_trials import GROUP_TRIALS, pixel_group_trial, replace_full_adjoint
from sh_ablation.integration import clock_reader, timed_stage
from sparse_forward import backend_3dgs, load_module, render_ops, variant
from warp_versions import rasterizer, torch, wp


PIXEL_TRIALS = (*GROUP_TRIALS, "pixel_atomics", "rgb_tile_vote")


@dataclass
class View:
    name: str
    settings: object
    target: torch.Tensor


def inputs_from_ply(path, *, sample_points=None):
    points = PlyData.read(path)["vertex"].data
    if sum(name.startswith("f_rest_") for name in points.dtype.names) != 45:
        raise ValueError("This replay requires a degree-three SH checkpoint")
    if sample_points is not None:
        if not 0 < sample_points <= len(points):
            raise ValueError("sample_points must be positive and fit the checkpoint")
        ids = np.random.default_rng(533).permutation(len(points))[:sample_points]
        points = points[np.sort(ids)]

    def columns(names):
        return torch.from_numpy(np.stack([points[name] for name in names], axis=1)).cuda()

    def numbered(prefix, count):
        return columns([prefix + str(i) for i in range(count)])

    means = columns(("x", "y", "z"))
    dc = numbered("f_dc_", 3)[:, None, :]
    rest = numbered("f_rest_", 45).reshape(-1, 3, 15).transpose(1, 2)
    data = dict(means3D=means, means2D=torch.zeros_like(means), sh=torch.cat([dc, rest], dim=1).contiguous(),
                scales=numbered("scale_", 3).exp(), rotations=torch.nn.functional.normalize(numbered("rot_", 4), dim=1),
                opacities=columns(["opacity"]).sigmoid())
    for tensor in data.values():
        tensor.requires_grad_()
    data.update(colors_precomp=means.new_empty(0), cov3Ds_precomp=means.new_empty(0))
    return data


def camera(settings, intrinsics, c2w, target, name):
    width, height, fx, fy = intrinsics
    w2c = torch.from_numpy(np.linalg.inv(c2w).astype(np.float32)).cuda().T.contiguous()
    proj = torch.zeros((4, 4), device="cuda")
    proj[0, 0], proj[1, 1] = 2 * fx / width, 2 * fy / height
    near, far = 0.01, 100.
    proj[2, 2], proj[2, 3], proj[3, 2] = far / (far - near), -near * far / (far - near), 1.
    height, width = target.shape[-2:]
    return View(name, settings(image_width=width, image_height=height, tanfovx=1 / float(proj[0, 0]),
                tanfovy=1 / float(proj[1, 1]), bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
                viewmatrix=w2c, projmatrix=(w2c @ proj.T).contiguous(), sh_degree=3,
                campos=torch.tensor(c2w[:3, 3], device="cuda", dtype=torch.float32), prefiltered=False), target)


def load_views(args, *, colmap_holdout=None, offset=0):
    transform = args.data / "transforms_train.json"
    synthetic = transform.is_file()
    if synthetic:
        scene = json.loads(transform.read_text())
        frames = scene["frames"]
    else:
        frames = sorted(json.loads((args.checkpoint / "cameras.json").read_text()), key=lambda c: c["img_name"])
        if colmap_holdout is not None:
            frames = [frame for i, frame in enumerate(frames) if i % colmap_holdout]
    views = []
    for i in range(args.views):
        frame = frames[(i * len(frames) // args.views + offset) % len(frames)]
        if synthetic:
            name = frame["file_path"] + ".png"
            c2w = np.array(frame["transform_matrix"])
            c2w[:3, 1:3] *= -1
            path = args.data / name
        else:
            name = frame["img_name"]
            path = args.data / "images" / name
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = frame["rotation"], frame["position"]
        with Image.open(path) as im:
            width, height = im.size
            if synthetic:
                rgba = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), rgba).convert("RGB")
                fx = fy = width / (2 * math.tan(scene["camera_angle_x"] / 2))
            else:
                im = im.convert("RGB")
                # COLMAP may record the dimensions before dataset downsampling.
                fx = frame["fx"] * width / frame["width"]
                fy = frame["fy"] * height / frame["height"]
            scale = min(1., args.max_width / width)
            im = im.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
            target = torch.from_numpy(np.asarray(im).copy()).cuda().permute(2, 0, 1).contiguous().float()[None] / 255.
        views.append(camera(rasterizer.GaussianRasterizationSettings, (width, height, fx, fy), c2w, target, name))
    return views


def weighted_adjoint(folder):
    # Change the compositing recurrence alone. Keep the same accept/reject
    # decisions, reconstructed transmittance, reduction groups and writes.
    source = Path(backward_kernels.__file__).read_text(encoding="utf8")
    start = source.index("            accum_alpha_rec = float(0.0)")
    end = source.index("            for step in range(warp_max_lc)", start)
    source = source[:start] + source[end:]
    start = source.index("                                accum_rec = last_alpha")
    end = source.index("                                dL_dG = ", start)
    recurrence = """                                inv = 1.0 / one_minus_alpha
                                dL_dopa = wp.dot(T * color - inv * accum_rec, dL_dpixel)
                                accum_rec = accum_rec + dchannel_dcolor * color
                                if compute_depth != 0:
                                    depth_value = depths[coll_id]
                                    dL_dopa = dL_dopa + (T * depth_value - inv * accum_depth_rec) * dL_dpixel_depth
                                    accum_depth_rec = accum_depth_rec + dchannel_dcolor * depth_value
                                    my_grad_depth = dchannel_dcolor * dL_dpixel_depth
                                if has_alpha_grad != 0:
                                    dL_dopa = dL_dopa + (T_final * inv) * dL_dalpha
                                dL_dopa = dL_dopa - (T_final * inv) * bg_dot
"""
    return load_module(folder, "weighted_suffix", source[:start] + recurrence + source[end:])


def pixel_atomics(folder):
    # Graphdeco writes from each contributing pixel. Isolate that choice
    # while keeping gswarp's footprint, traversal and gradient buffers.
    source = Path(backward_kernels.__file__).read_text(encoding="utf8")
    loop = source.index("            for step in range(warp_max_lc)")
    start = source.index("                if wp.static(rgb_only):", loop)
    end = source.index("        return _backward_render_tiles_warp32_kernel", start)
    writes = """                if has_contribution != 0:
                    destination = start + pos if per_reference != 0 else coll_id
                    if wp.static(write_features):
                        wp.atomic_add(grad_feature, destination, my_grad_feat)
                    if compute_depth != 0:
                        wp.atomic_add(grad_depths, destination, my_grad_depth)
                    if wp.static(write_footprint):
                        wp.atomic_add(grad_points_xy, destination, my_grad_xy)
                        wp.atomic_add(grad_conic_opacity, destination, my_grad_co)

"""
    return load_module(folder, "pixel_atomics", source[:start] + writes + source[end:])


def diagnostics(report, views, forward, scope, data, loss_fn, seed, extra_modes):
    leaves = {name: t for name, t in data.items() if t.requires_grad}
    modes = ["new", "aa", "weighted", "old", "native", *extra_modes]
    rng = random.Random(seed)
    stages = report["stages"] = []
    for i, view in enumerate(views):
        grad = (view.target[0] - 0.5) / view.target[0].numel()
        for round_id in range(5):
            rng.shuffle(modes)
            for mode in modes:
                with scope(mode):
                    out, fwd = timed_stage(lambda: forward(i, mode))
                    gradients, bwd = timed_stage(lambda: torch.autograd.grad(out[0], tuple(leaves.values()), grad))
                    del out, gradients
                if round_id:
                    stages.append(dict(view=i, round=round_id, mode=mode, forward=fwd, backward=bwd))
    checks = report["gradients"] = []
    for i in sorted({0, len(views) // 2}):
        for objective in ("photo", "rgb_depth_alpha"):
            for mode in ("new", "aa", "weighted", *extra_modes):
                if "rgb" in mode and objective == "rgb_depth_alpha":
                    continue  # Trial specialization is only valid for an RGB cotangent.
                with scope(mode):
                    im, _, aux = forward(i, mode)
                    if objective == "photo":
                        loss = loss_fn(im[None], views[i].target, fused_ssim)
                    else:
                        weight = views[i].target[0] - 0.5
                        loss = ((im * weight).mean() + (aux.depth * weight[0]).mean()
                                + (aux.alpha * weight[1]).mean())
                    grads = torch.autograd.grad(loss, tuple(leaves.values()))
                    host = [g.detach().cpu() for g in grads]
                    del grads, im, aux, loss
                if mode == "new":
                    reference = host
                    continue
                for name, actual, ref in zip(leaves, host, reference):
                    diff = (actual - ref).abs()
                    denom = ref.abs().sum(dtype=torch.float64).clamp_min(1.e-30)
                    checks.append(dict(view=i, objective=objective, mode=mode, leaf=name,
                                       max_abs=float(diff.max()), rel_l1=float(diff.sum(dtype=torch.float64) / denom)))


def main(args, folder):
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.cuda_ssim.resolve()))
    from fused_ssim import fused_ssim as cuda_ssim
    import fused_ssim_cuda
    binary = Path(fused_ssim_cuda.__file__).resolve()
    assert binary.is_relative_to(args.cuda_ssim.resolve())
    ply = args.checkpoint / "point_cloud" / ("iteration_" + str(args.iteration)) / "point_cloud.ply"
    data = inputs_from_ply(ply)
    leaves = [x for x in data.values() if x.requires_grad]
    views = load_views(args)
    controls = {"new": render_ops, "aa": render_ops, "weighted": render_ops, "pixel_atomics": render_ops,
                "new_cuda_ssim": render_ops, "native": None, "native_warp_ssim": None}
    if (not args.trace and not args.isolated) or "old" in args.modes:
        controls["old"] = variant(folder, "base")
    trials = {}
    if args.diagnostics or "weighted" in args.modes:
        trials["weighted"] = weighted_adjoint(folder), {}
    baseline = args.adjoint_source.read_text(encoding="utf8") if args.adjoint_source else None
    for name in set(args.modes).intersection(GROUP_TRIALS):
        controls[name] = render_ops
        trials[name] = pixel_group_trial(folder, name, baseline), {}
    if "pixel_atomics" in args.modes:
        trials["pixel_atomics"] = pixel_atomics(folder), {}
    if "rgb_tile_vote" in args.modes:
        controls["rgb_tile_vote"] = render_ops
        source = Path(backward_kernels.__file__).read_text(encoding="utf8")
        vote = "contributors = _count_rgb_hits(has_contribution)"
        assert source.count(vote) == 1
        tile_count = "contributors = wp.tile_extract(wp.tile_sum(wp.tile(has_contribution)), 0)"
        source = source.replace(vote, tile_count)
        tile_vote = load_module(folder, "rgb_tile_vote", source)._backward_render_tiles_rgb_kernel
        tile_vote_cache = {}
    lookup = [native_forward(args.cuda_package, data, v.settings) for v in views]
    report = dict(checkpoint=args.checkpoint.name, iteration=args.iteration, particles=len(data["means3D"]),
                  warp=wp.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  native_raster_sha=lookup[0][1], native_ssim_sha=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  seed=args.seed, repeats=args.repeats, blocks=args.blocks, raw_rgb=args.raw_rgb, frames=[], rows=[])
    def forward(i, mode):
        return (lookup[i][0]() if controls[mode] is None else
                rasterizer.rasterize_gaussians(**data, raster_settings=views[i].settings))

    def loss_fn(im, goal, ssim):
        if not args.raw_rgb:
            im = im.clamp(0, 1)
        return 0.8 * (im - goal).abs().mean() + 0.2 * (1 - ssim(im, goal))

    def step(i, mode):
        im = forward(i, mode)[0][None]
        ssim = cuda_ssim if mode in ("native", "new_cuda_ssim") else fused_ssim
        loss = loss_fn(im, views[i].target, ssim)
        torch.autograd.grad(loss, leaves)

    @contextmanager
    def scope(mode):
        with ExitStack() as stack:
            module = controls[mode]
            if module is not None:
                stack.enter_context(patch.object(backend_3dgs, "_render_tiles_warp", module._render_tiles_warp))
            if mode in trials:
                kernel_module, cache = trials[mode]
                stack.enter_context(replace_full_adjoint(kernel_module._backward_render_tiles_warp32_kernel, cache))
            if mode == "rgb_tile_vote":
                stack.enter_context(patch.multiple(backward_ops, _backward_render_tiles_rgb_kernel=tile_vote,
                                                   _C4_LAUNCH_CACHE_RENDER_BWD=tile_vote_cache))
            yield

    if args.trace:
        names = {**{name: name for name in PIXEL_TRIALS}, "new": "gs", "weighted": "weighted", "native": "cuda"}
        for mode in args.modes:
            with scope(mode):
                for i in range(len(views)):
                    step(i, mode)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        with stage_markers(), intervention("stable", 0, 0, True, None, None):
            for mode in args.modes:
                with scope(mode):
                    # Sacrifice the first frame after switching implementations.
                    for j, i in enumerate([len(views) - 1, *range(len(views))]):
                        label = f"visibility/checkpoint/{names[mode]}/{j}/"
                        with torch.cuda.nvtx.range(label + "forward"):
                            out = forward(i, mode)
                        with torch.cuda.nvtx.range(label + "loss"):
                            ssim = cuda_ssim if mode == "native" else fused_ssim
                            loss = loss_fn(out[0][None], views[i].target, ssim)
                        with torch.cuda.nvtx.range(label + "backward"):
                            torch.autograd.grad(loss, leaves)
                        del loss, out
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        report["trace_modes"] = args.modes
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return

    for i, v in enumerate(views if not args.isolated else ()):
        frames = {}
        reference = None
        for mode in ("new", "old", "native"):
            with scope(mode):
                out = forward(i, mode)
                im = out[0].detach()
                frames[mode] = dict(pairs=out[0].grad_fn.num_rendered, visible=int((out[1] > 0).sum()),
                    psnr=float(-10 * (im - v.target[0]).square().mean().log10()),
                    ssim_warp=float(fused_ssim(im[None], v.target)), ssim_cuda=float(cuda_ssim(im[None], v.target)))
                if reference is None:
                    reference = im.clone()
                else:
                    frames[mode]["rgb_max_abs"] = float((im-reference).abs().max())
                    frames[mode]["rgb_rel_l1"] = float((im-reference).abs().sum()/reference.abs().sum())
                    if mode == "old":
                        assert torch.equal(im, reference)
                del out, im
        report["frames"].append(dict(name=v.name, shape=list(v.target.shape), engines=frames))
    clock = clock_reader()
    rng = random.Random(args.seed)
    modes = list(args.modes)
    rng.shuffle(modes)
    for block in range(args.blocks):
        # Adjacent blocks mirror both engine and camera order. All engines
        # in a block render the same sequence from identical checkpoint tensors.
        offset = (block // 2) % len(modes)
        order = modes[offset:] + modes[:offset]
        images = list(range(len(views)))
        random.Random(args.seed + block // 2).shuffle(images)
        if block % 2:
            order = list(reversed(order))
            images.reverse()
        for position, mode in enumerate(order):
            with scope(mode):
                for i in images:
                    step(i, mode)
                torch.cuda.synchronize()
                before = clock()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                for _ in range(args.repeats):
                    for i in images:
                        step(i, mode)
                torch.cuda.synchronize()
                total_ms = 1000 * (perf_counter() - start)
                steps = len(images) * args.repeats
                report["rows"].append(dict(block=block, position=position, mode=mode, order=images,
                                           ms=total_ms / steps, steps=steps, total_ms=total_ms, clocks=[before, clock()],
                                           peak_allocated=torch.cuda.max_memory_allocated(),
                                           peak_reserved=torch.cuda.max_memory_reserved()))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("block", block, flush=True)
    if args.diagnostics:
        extra_modes = [name for name in args.modes if name in PIXEL_TRIALS]
        diagnostics(report, views, forward, scope, data, loss_fn, args.seed, extra_modes)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "data", "cuda-package", "cuda-ssim", "output"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--views", type=int, default=6)
    p.add_argument("--max-width", type=int, default=1600)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=301)
    p.add_argument("--raw-rgb", action="store_true", help="Use the raster outputs directly in the photometric loss.")
    p.add_argument("--modes", nargs="+", choices=("old", "new", "aa", "weighted", "new_cuda_ssim", "native", "native_warp_ssim", *PIXEL_TRIALS),
                   default=("old", "new", "aa", "new_cuda_ssim", "native", "native_warp_ssim"))
    p.add_argument("--diagnostics", action="store_true", help="Record separate RGB raster stages and adjoint errors.")
    p.add_argument("--adjoint-source", type=Path, help="Pre-extracted 7d880b9 backward_kernels.py for profiling trials.")
    p.add_argument("--isolated", action="store_true", help="Warm and time only one selected implementation in this process.")
    p.add_argument("--trace", action="store_true", help="Emit a warmed Nsight Systems capture of selected engines.")
    args = p.parse_args()
    if args.isolated and (len(args.modes) != 1 or args.diagnostics):
        p.error("--isolated requires one mode and excludes cross-engine diagnostics")
    if args.trace and (args.isolated or args.diagnostics or set(args.modes) - {"new", "weighted", "native", *PIXEL_TRIALS}):
        p.error("--trace supports new, weighted, native and the pixel-adjoint trials, "
                "and requires a separate run from --isolated or --diagnostics")
    if min(args.views, args.repeats, args.blocks, args.max_width) < 1:
        p.error("views, repeats, blocks and max-width must be positive")
    with tempfile.TemporaryDirectory() as folder:
        main(args, Path(folder))
