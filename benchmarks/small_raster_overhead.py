"""Compare the ordinary small-cloud raster path with a retained Git baseline."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch

from checkpoint_replay import inputs_from_ply, load_views
from densification_stats import update_stats
from gswarp._internal.backends.warp import backward_ops, preprocess_ops
from gswarp.fused_ssim import fused_ssim
from sparse_forward import load_module
from warp_versions import rasterizer, torch, wp


BASE = "0ef7f6a"


def archive_module(folder, name, base=BASE):
    path = f"gswarp/_internal/backends/warp/{name}.py"
    repo = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "-c", f"safe.directory={repo.as_posix()}", "show", f"{base}:{path}"], cwd=repo
    )
    return load_module(folder, "small_baseline_" + name, source.decode("utf-8"))


def run(args, folder):
    old_pre = archive_module(folder, "preprocess_ops", args.base)
    old_pre._C4_LAUNCH_CACHE_FWD_PREPROCESS = {}
    current = preprocess_ops.preprocess_gaussians
    current_bwd = backward_ops._rasterize_gaussians_backward_python
    baseline_bwd = current_bwd
    if not args.projection_only:
        old_pre._fused_project_cov3d_cov2d_preprocess_sr_warp_kernel = archive_module(
            folder, "preprocess_kernels", args.base
        )._fused_project_cov3d_cov2d_preprocess_sr_warp_kernel
        old_bwd = archive_module(folder, "backward_ops", args.base)
        old_kernels = archive_module(folder, "backward_kernels", args.base)
        old_bwd._fused_backward_preprocess_accumulate_warp_kernel = (
            old_kernels._fused_backward_preprocess_accumulate_warp_kernel
        )
        old_bwd._C4_LAUNCH_CACHE_BWD_FUSED_PREPROCESS = {}
        baseline_bwd = old_bwd._rasterize_gaussians_backward_python

    views = load_views(args, offset=args.seed % 13)
    data = inputs_from_ply(
        args.checkpoint / "point_cloud/iteration_30000/point_cloud.ply", sample_points=args.point_limit
    )
    leaves = tuple(x for k, x in data.items() if k != "means2D" and x.requires_grad)
    result = dict(
        base=args.base,
        projection_only=args.projection_only,
        warp=wp.__version__,
        torch=torch.__version__,
        n=args.point_limit,
        views=[v.name for v in views],
        seed=args.seed,
        blocks=[],
        checks=[],
        allocations={},
    )

    def step(i, capture=False):
        rgb, radii, meta = rasterizer.rasterize_gaussians(**data, raster_settings=views[i].settings)
        im = rgb.clamp(0, 1)[None]
        loss = 0.8 * (im - views[i].target).abs().mean() + 0.2 * (1 - fused_ssim(im, views[i].target))
        outputs = (*leaves, data["means2D"]) if data["means2D"].requires_grad else leaves
        grads = torch.autograd.grad(loss, outputs)
        if capture:
            return (rgb.detach(), radii, *[x.detach() for x in meta]), grads

    def scope(mode):
        stack = ExitStack()
        stack.enter_context(
            patch.object(
                preprocess_ops,
                "preprocess_gaussians",
                old_pre.preprocess_gaussians if mode == "old" else current,
            )
        )
        stack.enter_context(
            patch.object(
                backward_ops,
                "_rasterize_gaussians_backward_python",
                baseline_bwd if mode == "old" else current_bwd,
            )
        )
        return stack

    for screen in (True, False):
        data["means2D"].requires_grad_(screen)
        for i in range(len(views)):
            with scope("old"):
                ref, ref_g = step(i, True)
            actual, act_g = step(i, True)
            assert len(ref) == len(actual) and len(ref_g) == len(act_g)
            assert all(torch.equal(a, b) for a, b in zip(ref, actual))
            errors = [
                float(
                    (a - b).abs().sum(dtype=torch.float64)
                    / a.abs().sum(dtype=torch.float64).clamp_min(1e-20)
                )
                for a, b in zip(ref_g, act_g)
            ]
            assert max(errors) < 5e-4, errors
            result["checks"].append(dict(screen=screen, view=i, grad_rel_l1=errors))
        for block in range(args.blocks):
            rng = random.Random(args.seed + block // 2)
            modes = ["old", "new", "aa"]
            cameras = list(range(len(views)))
            rng.shuffle(modes)
            rng.shuffle(cameras)
            if block % 2:
                modes.reverse()
                cameras.reverse()
            for mode in modes:
                with scope(mode):
                    for i in cameras:
                        step(i)
                    torch.cuda.synchronize()
                    t = perf_counter()
                    for i in cameras * args.camera_cycles:
                        step(i)
                    torch.cuda.synchronize()
                    result["blocks"].append(
                        dict(
                            screen=screen,
                            mode=mode,
                            block=block,
                            steps=args.camera_cycles * len(cameras),
                            wall_ms=1000 * (perf_counter() - t),
                        )
                    )

    # The trainer updates these statistics across views until its next topology update.
    data["means2D"].requires_grad_(True)
    grad_samples = [step(i, True) for i in range(len(views))]
    n = args.point_limit

    def buffers():
        return [torch.zeros(n, device=leaves[0].device) for _ in range(3)]

    reference = buffers()
    candidate = buffers()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(100):
            outputs, grads = grad_samples[j % len(views)]
            radii = outputs[1]
            screen_grad = grads[-1]
            ids = (radii > 0).nonzero(as_tuple=True)[0]
            reference[0][ids] = torch.maximum(reference[0][ids], radii[ids])
            reference[1][ids] += torch.norm(screen_grad[ids, :2], dim=-1)
            reference[2][ids] += 1
            update_stats(radii, screen_grad, *candidate)
    stream.synchronize()
    torch.testing.assert_close(candidate[0], reference[0], rtol=0, atol=0)
    torch.testing.assert_close(candidate[2], reference[2], rtol=0, atol=0)
    torch.testing.assert_close(candidate[1], reference[1], rtol=2e-6, atol=1e-10)
    masks = [b[1] >= 0.0002 * b[2].clamp_min(1) for b in (candidate, reference)]
    result["density_check"] = dict(
        max_sum_abs=float((candidate[1] - reference[1]).abs().max()),
        eligible=int(masks[0].sum()),
        different=int((masks[0] != masks[1]).sum()),
    )

    for mode, fn in (("old", old_pre.preprocess_gaussians), ("new", current)):

        def measured(*a, **kw):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
            ) as prof:
                out = fn(*a, **kw)
            result["allocations"][mode] = {
                r.key: [r.count, r.device_memory_usage]
                for r in prof.key_averages()
                if r.key
                in ("aten::zeros", "aten::zero_", "aten::_to_copy", "aten::empty", "aten::empty_strided")
            }
            return out

        with scope(mode), patch.object(preprocess_ops, "preprocess_gaussians", measured):
            step(0)
    result["peak_torch_reserved"] = torch.cuda.max_memory_reserved()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base", default=BASE, help="Compatible Git revision of the preprocessing and backward modules."
    )
    for name in ("checkpoint", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--point-limit", type=int, choices=(16384, 65536), default=16384)
    p.add_argument("--max-width", type=int, default=320)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--camera-cycles", type=int, default=3)
    p.add_argument(
        "--projection-only",
        action="store_true",
        help="Share current GPU kernels and backward code across all modes.",
    )
    p.add_argument("--seed", type=int, default=563)
    with tempfile.TemporaryDirectory() as folder:
        run(p.parse_args(), Path(folder))
