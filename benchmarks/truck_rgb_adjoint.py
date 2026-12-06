"""Replay two dense Truck windows on the original canvas with a frozen SH3 checkpoint."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gswarp import rasterizer
from gswarp._internal.api.runtime_context import bind_execution_options, resolve_execution_options
from gswarp._internal.methods.contracts import RasterPipelineInputs
from gswarp.fused_ssim import fused_ssim

VIEWS = ("000012.jpg", "000137.jpg")
X, Y, W, H = 384, 192, 192, 160
WIDTH, HEIGHT = 979, 546
LEAVES = ("means3D", "means2D", "sh", "scales", "rotations", "opacities")


def model(vertices):
    def cols(names):
        return torch.from_numpy(np.stack([vertices[n] for n in names], axis=1)).cuda()

    def numbered(prefix, count):
        return cols([prefix + str(i) for i in range(count)])

    means = cols(("x", "y", "z"))
    sh = torch.cat((numbered("f_dc_", 3)[:, None], numbered("f_rest_", 45).reshape(-1, 3, 15).transpose(1, 2)), 1)
    leaves = (means, torch.zeros_like(means), sh.contiguous(), numbered("scale_", 3).exp(),
              torch.nn.functional.normalize(numbered("rot_", 4)), cols(["opacity"]).sigmoid())
    return dict(zip(LEAVES, leaves, strict=True), colors_precomp=means.new_empty(0), cov3Ds_precomp=means.new_empty(0))


def camera(frame, images, distributed):
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = frame["rotation"], frame["position"]
    view = torch.from_numpy(np.linalg.inv(c2w).astype(np.float32)).cuda().T.contiguous()
    tx, ty = frame["width"] / (2 * frame["fx"]), frame["height"] / (2 * frame["fy"])
    proj = torch.zeros(4, 4, device="cuda")
    proj[0, 0], proj[1, 1] = 1 / tx, 1 / ty
    proj[2, 2], proj[2, 3], proj[3, 2] = 100 / 99.99, -1 / 99.99, 1
    settings = rasterizer.GaussianRasterizationSettings(
        HEIGHT, WIDTH, tx, ty, view.new_zeros(3), 1., view, (view @ proj.T).contiguous(), 3,
        view.new_tensor(frame["position"]), False, auto_tune=False, binning_sort_mode="warp_radix", depth_mode="none")
    with Image.open(images / frame["img_name"]) as im:
        crop = im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        if not distributed:
            crop = crop.crop((X, Y, X + W, Y + H))
    target = torch.from_numpy(np.array(crop)).cuda().permute(2, 0, 1).contiguous().float()[None] / 255.
    return settings, target


@torch.no_grad()
def tile_references(dsl, d, c, counts=None):
    os.environ["GSWARP_DSL"] = dsl
    p = rasterizer._plan()
    inputs = RasterPipelineInputs(c.bg, d["means3D"], d["colors_precomp"], d["opacities"], d["scales"],
                                 d["rotations"], 1., d["cov3Ds_precomp"], c.viewmatrix, c.projmatrix,
                                 c.tanfovx, c.tanfovy, HEIGHT, WIDTH, d["sh"], 3, c.campos, False)
    options = resolve_execution_options(p.backend, c, coverage_contract=p.spec.coverage)
    with bind_execution_options(p.backend, options):
        bins = p.stages.binning(p.stages.preprocess(inputs), HEIGHT, WIDTH)
        ranges = bins.ranges.reshape(-1, 2).cpu().numpy()
        ids = bins.point_list[:bins.num_rendered].cpu().numpy()
    if counts is not None:
        counts[:] = np.bincount(ids, minlength=len(counts))
    return [ids[a:b] for y in range(Y//16, (Y+H)//16) for x in range(X//16, (X+W)//16)
            for a, b in [ranges[y*bins.grid_x+x]]]


def distribute_points(selected, counts):
    # Sample across the full checkpoint, matching the window's multiplicity
    # histogram exactly. This preserves both point and tile-pair counts.
    order = np.argsort(counts, kind="stable")
    boundaries = np.bincount(counts).cumsum()
    rng = np.random.default_rng(641)
    sample = []
    for count, size in zip(*np.unique(counts[selected], return_counts=True), strict=True):
        start = boundaries[count-1] if count else 0
        sample.append(rng.choice(order[start:boundaries[count]], size, replace=False))
    return np.sort(np.concatenate(sample))


def fixture(vertices, c, distributed):
    by_dsl = {dsl: [[] for _ in range(W*H//256)] for dsl in ("warp", "forge")}
    counts = np.empty(len(vertices), dtype=np.int32) if distributed else None
    for offset in range(0, len(vertices), 65536):
        data = model(vertices[offset:offset+65536])
        for dsl, tiles in by_dsl.items():
            out = counts[offset:offset+65536] if distributed and dsl == "warp" else None
            for chunks, ids in zip(tiles, tile_references(dsl, data, c, out), strict=True):
                chunks.append(ids + offset)
    full = {dsl: [np.sort(np.concatenate(chunks)) for chunks in tiles] for dsl, tiles in by_dsl.items()}
    selected = np.unique(np.concatenate([ids for tiles in full.values() for ids in tiles]))
    data = model(vertices[selected])
    for dsl, tiles in full.items():
        for original, local in zip(tiles, tile_references(dsl, data, c), strict=True):
            np.testing.assert_array_equal(original, np.sort(selected[local]))
    if distributed:
        sample = distribute_points(selected, counts)
        np.testing.assert_array_equal(np.sort(counts[sample]), np.sort(counts[selected]))
        selected = sample
        data = model(vertices[selected])
        full = {dsl: tile_references(dsl, data, c) for dsl in by_dsl}
    for k in LEAVES:
        data[k].requires_grad_()
    return data, dict(selected=len(selected), ids_sha256=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
                      tile_references={k:sum(map(len,v)) for k,v in full.items()})


@contextmanager
def route(name, forward):
    dsl = "warp" if name.startswith("warp_") else "forge"
    os.environ.update(GSWARP_DSL=dsl, GSWARP_FORGE_RASTER=name.removeprefix("forge_") if dsl == "forge" else "auto",
                      GSWARP_FORGE_FORWARD="auto" if name == "forge_auto" else forward)
    plan = rasterizer._plan()
    if name == "warp_generic":
        # Restore the pre-port output materialization and general CUDA adjoint.
        backward = partial(plan.stages.backward)
        backward.accepts_input_grad_mask = plan.stages.backward.accepts_input_grad_mask
        plan = replace(plan, stages=replace(plan.stages, backward=backward),
                       capabilities=plan.capabilities - {"optional_output_grads"})
    with patch.object(rasterizer, "_plan", lambda: plan):
        yield


def step(data, c, target):
    rgb = rasterizer.rasterize_gaussians(**data, raster_settings=c)[0]
    if target.shape[-2:] == (H, W):
        rgb = rgb[:, Y:Y+H, X:X+W]
    window = rgb.clamp(0, 1).contiguous()[None]
    loss = (window-target).abs().mean() * .8 + (1 - fused_ssim(window, target)) * .2
    return (window.detach(), loss.detach(), *torch.autograd.grad(loss, [data[k] for k in LEAVES]))


def errors(actual, expected):
    result = {}
    for k, x, y in zip(("rgb", "loss", *LEAVES), actual, expected, strict=True):
        diff = (x.double() - y).abs()
        result[k] = dict(max_abs=diff.max().item(), relative_l1=(diff.sum() / y.double().abs().sum().clamp_min(1e-30)).item())
    return result


def measure(data, c, target, repeats, blocks, reverse):
    from gswarp._internal.backends.forge import tiles
    with route("forge_auto", "auto"):
        step(data, c, target)
        auto = tiles.last_raster_selection()
    forward = "device" if auto["forward"] == "warp32" else auto["forward"]
    arms = ("warp_generic", "warp_rgb", "forge_warp32", "forge_subgroup", "forge_auto")
    diagnostics, timings = {}, {arm: [] for arm in arms}
    for base, candidates in ((arms[0], arms[1:2]), (arms[2], arms[3:])):
        with route(base, forward):
            ref = step(data, c, target)
            diagnostics[base] = errors(step(data, c, target), ref)
        for candidate in candidates:
            with route(candidate, forward):
                compare = errors(step(data, c, target), ref)
            for k, value in compare.items():
                if not math.isfinite(value["relative_l1"]):
                    raise ValueError(f"{candidate} produced a nonfinite {k} derivative or output")
                if k in ("rgb", "loss") and value["max_abs"] != 0:
                    raise ValueError(f"{candidate} changed {k} while switching the raster adjoint")
            diagnostics[candidate] = compare
        del ref
    # Inspect one fresh recorded render launch per arm outside every timing block.
    from gswarp._internal.backends.warp import backward_ops
    import warp as wp

    warp_kernels = {}
    for arm, symbol in (("warp_generic", "_backward_render_tiles_warp32_kernel"),
                        ("warp_rgb", "_backward_render_tiles_rgb_kernel")):
        expected = getattr(backward_ops, symbol)
        with (
            route(arm, forward),
            patch.dict(backward_ops._C4_LAUNCH_CACHE_RENDER_BWD, clear=True),
            patch.object(wp, "launch", wraps=wp.launch) as launches,
        ):
            result = step(data, c, target)
            if not any(call.kwargs.get("kernel") is expected for call in launches.call_args_list):
                raise RuntimeError(f"{arm} did not launch {symbol}")
            warp_kernels[arm] = {"binding": symbol, "module": expected.module.name, "key": expected.key}
    with route("forge_auto", forward):
        cross_dsl = errors(step(data, c, target), result)
    del result
    if not all(math.isfinite(v) for field in cross_dsl.values() for v in field.values()):
        raise ValueError("Nonfinite cross-DSL photometric result")

    for i in range(blocks):
        order = arms[::-1] if (i % 2) ^ reverse else arms
        for arm in order:
            with route(arm, forward):
                step(data, c, target)
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(repeats):
                    step(data, c, target)
                torch.cuda.synchronize()
                timings[arm].append((perf_counter() - start) * 1000 / repeats)
    return dict(auto=auto, pinned_forward=forward, warp_kernels=warp_kernels, diagnostics=diagnostics,
                cross_dsl_errors_vs_warp_rgb=cross_dsl, block_mean_ms=timings)


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("images", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--distributed", action="store_true", help="Match the window point/pair histogram across the full scene and supervise the whole frame")
    ap.add_argument("--blocks", default=8, type=int)
    ap.add_argument("--repeats", default=12, type=int)
    args = ap.parse_args()
    if args.blocks < 2 or args.blocks % 2 or args.repeats < 1:
        ap.error("use an even number of blocks and at least one step per block")
    import taichi_forge as ti
    import warp as wp
    os.environ.update(GSWARP_WARP_BACKEND="stable", GSWARP_ARCH="cuda")
    ti.init(arch=ti.cuda, enable_fallback=False)
    ply = args.checkpoint / "point_cloud/iteration_30000/point_cloud.ply"
    vertices = PlyData.read(ply)["vertex"].data
    frames = {f["img_name"]: f for f in json.loads((args.checkpoint/"cameras.json").read_text())}
    digest = checkpoint_sha256(ply)
    report = dict(checkpoint=args.checkpoint.name, ply_sha256=digest, points=len(vertices), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), warp=wp.__version__, python=sys.version.split()[0],
                  forge=list(ti.__version__), reverse=args.reverse, distributed=args.distributed, blocks=args.blocks, repeats=args.repeats, views={})
    for name in reversed(VIEWS) if args.reverse else VIEWS:
        c, target = camera(frames[name], args.images, args.distributed)
        data, info = fixture(vertices, c, args.distributed)
        print(name, info, flush=True)
        row = measure(data, c, target, args.repeats, args.blocks, args.reverse)
        report["views"][name] = {**info, **row}
        print(name, {k:float(np.median(v)) for k,v in row["block_mean_ms"].items()}, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
