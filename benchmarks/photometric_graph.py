"""Measure a fixed-shape captured image objective inside repeated public raster steps."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import traceback

from checkpoint_replay import inputs_from_ply, load_views
from binning_readback import native_forward
from gswarp.fused_ssim import fused_ssim
from warp_versions import raster_inputs, rasterizer, torch, wp


def objective(rgb, target):
    image = rgb.clamp(0, 1).unsqueeze(0)
    return 0.8 * (image - target).abs().mean() + 0.2 * (1 - fused_ssim(image, target))


def image_derivative(rgb, target):
    loss = objective(rgb, target)
    return loss, torch.autograd.grad(loss, rgb)[0]


class CapturedObjective:
    """One serialized caller owns the stream workspaces, input slots and outputs."""

    def __init__(self, rgb, target):
        self.rgb = rgb.detach().clone().requires_grad_()
        self.target = target.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                image_derivative(self.rgb, self.target)
        stream.synchronize()
        # The retained loss also owns the SSIM plan lease used during capture.
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss, self.grad = image_derivative(self.rgb, self.target)

    def replay(self, rgb, target):
        with torch.no_grad():
            self.rgb.copy_(rgb)
            self.target.copy_(target)
        self.graph.replay()
        return self.loss, self.grad


def capture_raster(path, register_warp, torch_sort):
    data, settings = raster_inputs()
    if torch_sort:
        settings = settings._replace(binning_sort_mode="torch")

    def render():
        return rasterizer.rasterize_gaussians(**data, raster_settings=settings)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            render()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(
            graph, stream=stream, capture_error_mode="thread_local" if register_warp else "global"
        ):
            with (
                wp.ScopedCapture(stream=wp.stream_from_torch(stream), external=True)
                if register_warp
                else nullcontext()
            ):
                out = render()
        graph.replay()
        torch.cuda.synchronize()
        result = dict(success=True, shape=list(out[0].shape))
    except RuntimeError as error:
        result = dict(success=False, failure=str(error), traceback=traceback.format_exc())
    path.write_text(json.dumps(result, indent=2), encoding="utf8")


def check_live_graphs(path):
    generator = torch.Generator(device="cuda").manual_seed(589)
    images = [
        torch.rand((3, 546, 979), device="cuda", generator=generator).requires_grad_() for _ in range(2)
    ]
    goals = [torch.rand(im.shape, device="cuda", generator=generator).unsqueeze(0) for im in images]

    def slot():
        return torch.cuda.make_graphed_callables(
            objective, (images[0].detach().clone().requires_grad_(), goals[0].clone())
        )

    def interleave(first, second):
        a = first(images[0], goals[0])
        b = second(images[1], goals[1])
        return (
            torch.autograd.grad(b * 0.7, images[1])[0].clone(),
            torch.autograd.grad(a * 1.4, images[0])[0].clone(),
        )

    reference = interleave(objective, objective)
    first, second = slot(), slot()
    result = {}
    for name, other in (("shared", first), ("separate", second)):
        outputs = interleave(first, other)
        result[name] = [float((a - b).abs().sum() / b.abs().sum()) for a, b in zip(outputs, reference)]
        if name == "separate":
            for a, b in zip(outputs, reference):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=2e-5)
    path.write_text(json.dumps(result), encoding="utf8")


def benchmark(args):
    views = load_views(args)
    data = inputs_from_ply(
        args.checkpoint / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply",
        sample_points=args.sample_points,
    )
    leaves = tuple(value for value in data.values() if value.requires_grad)

    def render(i):
        return rasterizer.rasterize_gaussians(**data, raster_settings=views[i].settings)[0]

    images = [render(i).detach().requires_grad_() for i in range(len(views))]
    assert len({tuple(im.shape) for im in images}) == 1
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    start = perf_counter()
    if args.automatic:
        sample = (images[0].detach().clone().requires_grad_(), views[0].target.clone())
        graphed = torch.cuda.make_graphed_callables(objective, sample)

        def replay_fn(rgb, target):
            loss = graphed(rgb, target)
            return loss, torch.autograd.grad(loss, rgb)[0]
    else:
        captured = CapturedObjective(images[0], views[0].target)
        replay_fn = captured.replay
    torch.cuda.synchronize()
    result = dict(
        warp=wp.__version__,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        points=len(data["means3D"]),
        shape=list(images[0].shape),
        seed=args.seed,
        automatic=args.automatic,
        setup_ms=1000 * (perf_counter() - start),
        extra_allocated=torch.cuda.memory_allocated() - before,
        errors=[],
        blocks=[],
    )
    if args.cuda_package:
        sys.path.insert(0, str(args.cuda_ssim.resolve()))
        from fused_ssim import fused_ssim as native_ssim
        import fused_ssim_cuda

        binary = Path(fused_ssim_cuda.__file__).resolve()
        assert binary.is_relative_to(args.cuda_ssim.resolve())
        native = [native_forward(args.cuda_package, data, view.settings) for view in views]
        result["native_raster_sha256"] = native[0][1]
        result["native_ssim_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    for i in (0, len(views) // 2, 0):
        eager, d_image = image_derivative(images[i], views[i].target)
        replay, d_replay = replay_fn(images[i], views[i].target)
        torch.testing.assert_close(replay, eager, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(d_replay, d_image, atol=1e-10, rtol=2e-5)
        image = render(i)
        direct = torch.autograd.grad(objective(image, views[i].target), leaves, retain_graph=True)
        chained = torch.autograd.grad(image, leaves, d_replay)
        errors = []
        for a, b in zip(direct, chained):
            err = (a - b).abs().sum(dtype=torch.float64) / a.abs().sum(dtype=torch.float64).clamp_min(1e-30)
            errors.append(float(err))
        assert max(errors) < 0.002, errors
        result["errors"].append(
            dict(
                view=i,
                loss_abs=float((replay - eager).abs()),
                image_grad_max=float((d_image - d_replay).abs().max()),
                leaf_rel_l1=errors,
            )
        )
        del direct, chained, image

    if args.automatic:
        a, b = images[:2]
        _, reference = image_derivative(a, views[0].target)
        pending = graphed(a, views[0].target)
        other = graphed(b, views[1].target)
        (actual,) = torch.autograd.grad(pending, a)
        result["interleaved_image_grad_rel_l1"] = float(
            (actual - reference).abs().sum() / reference.abs().sum()
        )
        del pending, other, actual

    def step(i, mode, segment):
        target = views[i].target
        if mode == "cuda":
            im = native[i][0]()[0].clamp(0, 1).unsqueeze(0)
            loss = 0.8 * (im - target).abs().mean() + 0.2 * (1 - native_ssim(im, target))
            return torch.autograd.grad(loss, leaves)
        rgb = images[i] if segment == "objective" else render(i)
        if segment == "pipeline" and mode in ("eager", "aa"):
            return torch.autograd.grad(objective(rgb, target), leaves)
        if mode == "auto" and segment == "pipeline":
            return torch.autograd.grad(graphed(rgb, target), leaves)
        loss, grad = replay_fn(rgb, target) if mode in ("graph", "auto") else image_derivative(rgb, target)
        if segment == "pipeline":
            return torch.autograd.grad(rgb, leaves, grad)
        return loss, grad

    for segment in ("objective", "pipeline"):
        for block in range(args.blocks):
            modes = (
                ["eager", "graph", "aa"] if segment == "objective" else ["eager", "graph", "split", "aa"]
            )
            if args.automatic:
                modes = ["eager", "auto", "aa"]
            if args.cuda_package and segment == "pipeline":
                modes.append("cuda")
            rng = random.Random(args.seed + block // 2)
            rng.shuffle(modes)
            order = list(range(len(views)))
            rng.shuffle(order)
            if block % 2:
                modes.reverse()
                order.reverse()
            for mode in modes:
                for i in order:
                    step(i, mode, segment)
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(args.repeats):
                    for i in order:
                        step(i, mode, segment)
                submitted = perf_counter()
                torch.cuda.synchronize()
                result["blocks"].append(
                    dict(
                        mode=mode,
                        segment=segment,
                        block=block,
                        steps=len(order) * args.repeats,
                        wall_ms=1000 * (perf_counter() - start),
                        host_ms=1000 * (submitted - start),
                        order=order,
                    )
                )
            result["peak_torch_reserved"] = torch.cuda.max_memory_reserved()
            result["peak_torch_allocated"] = torch.cuda.max_memory_allocated()
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--whole-raster",
        action="store_true",
        help="Run in its own process, as failure invalidates capture.",
    )
    p.add_argument(
        "--register-warp", action="store_true", help="Register the external Torch capture with Warp."
    )
    p.add_argument(
        "--torch-sort", action="store_true", help="Isolate the count read using the Torch sorting path."
    )
    p.add_argument(
        "--automatic", action="store_true", help="Measure torch.cuda.make_graphed_callables in autograd."
    )
    p.add_argument(
        "--live-graphs",
        action="store_true",
        help="Compare one and two graph slots across two pending forwards.",
    )
    for name in ("checkpoint", "data", "output"):
        p.add_argument("--" + name, type=Path, required=name == "output")
    p.add_argument("--iteration", type=int, default=30000)
    p.add_argument("--views", type=int, default=6)
    p.add_argument(
        "--sample-points", type=int, help="Select this many Gaussians on the CPU before uploading."
    )
    p.add_argument("--cuda-package", type=Path, help="Graphdeco CUDA rasterizer for the paired pipeline.")
    p.add_argument("--cuda-ssim", type=Path, help="Matching native fused SSIM module.")
    p.add_argument("--max-width", type=int, default=1600)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=829)
    args = p.parse_args()
    if bool(args.cuda_package) != bool(args.cuda_ssim):
        p.error("provide both native extension directories for the CUDA benchmark")
    if args.whole_raster:
        capture_raster(args.output, args.register_warp, args.torch_sort)
    elif args.live_graphs:
        check_live_graphs(args.output)
    else:
        if not args.checkpoint or not args.data:
            p.error("supply --checkpoint and --data for the pipeline benchmark")
        benchmark(args)
