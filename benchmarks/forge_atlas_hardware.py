"""Fit a four-channel feature atlas with a Torch CUDA optimizer and fixed sample coordinates."""

import argparse
import json
import random
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import taichi_forge as ti


vec2, vec4 = ti.math.vec2, ti.math.vec4
coords = ti.types.ndarray(vec2, ndim=1)
samples = ti.types.ndarray(vec4, ndim=1)
atlas = ti.types.ndarray(vec4, ndim=2)


@ti.func
def tap(p, dx, dy, h, w):
    lo = ti.floor(p)
    f = p - lo
    weight = (f.x if dx else 1 - f.x) * (f.y if dy else 1 - f.y)
    texel = ti.min(ti.cast(lo, ti.i32) + ti.math.ivec2(dx, dy), ti.math.ivec2(w - 1, h - 1))
    return texel, weight


@ti.kernel
def manual_sample(a: atlas, pts: coords, out: samples):
    for i in pts:
        value = vec4(0)
        for dx, dy in ti.static(ti.ndrange(2, 2)):
            t, k = tap(pts[i], dx, dy, a.shape[0], a.shape[1])
            value += k * a[t.y, t.x]
        out[i] = value


@ti.kernel
def atomic_adjoint(grad: samples, pts: coords, out: atlas):
    for i in pts:
        for dx, dy in ti.static(ti.ndrange(2, 2)):
            t, k = tap(pts[i], dx, dy, out.shape[0], out.shape[1])
            out[t.y, t.x] += k * grad[i]


@ti.kernel
def clear(out: atlas):
    for y, x in out:
        out[y, x] = vec4(0)


@ti.kernel
def stage_adjoint(src: samples, dst: samples):
    for i in src:
        dst[i] = src[i]


@ti.kernel
def pack(a: atlas, image: ti.types.rw_texture(2, fmt=ti.Format.rgba32f)):
    for y, x in a:
        image.store(ti.math.ivec2(x, y), a[y, x])


@ti.kernel
def filtered_sample(image: ti.types.texture(2), pts: coords, out: samples, w: ti.i32, h: ti.i32,
                    two_rows: ti.template()):
    for i in pts:
        p = pts[i]
        if ti.static(two_rows):
            # Sample each row at its exact center. The hardware only needs to
            # represent a 1-D weight; combine rows in FP32 for the analytic VJP.
            row = ti.floor(p.y)
            a = image.sample_lod((vec2(p.x, row) + 0.5) / vec2(w, h), 0.0)
            b = image.sample_lod((vec2(p.x, ti.min(row + 1, h - 1)) + 0.5) / vec2(w, h), 0.0)
            out[i] = a + (p.y - row) * (b - a)
        else:
            out[i] = image.sample_lod((p + 0.5) / vec2(w, h), 0.0)


@ti.kernel
def unpack(image: ti.types.texture(2), out: atlas):
    for y, x in out:
        out[y, x] = image.fetch(ti.math.ivec2(x, y), 0)


def compile_shader(stage, w, h, target):
    compiler = shutil.which("glslangValidator")
    if compiler is None:
        raise RuntimeError("The blend experiment requires glslangValidator on PATH")
    source = Path(__file__).parent / "shaders" / f"atlas_gradient.{stage}"
    subprocess.run([compiler, "-V", f"-DATLAS_WIDTH={w}", f"-DATLAS_HEIGHT={h}",
                    "-o", str(target), str(source)], check=True, capture_output=True)
    return target.read_bytes()


class VulkanSampler:
    """One fixed coordinate set. Only atlas values participate in autograd."""

    def __init__(self, p, h, w, route, owners, filter_taps=2):
        self.h, self.w = h, w
        self.points = ti.ndarray(vec2, len(p))
        self.points.from_numpy(p.numpy())
        shared = ti.interop.TorchVulkanBuffer
        self.field = owners.enter_context(shared(vec4, (h, w)))
        self.sampled = owners.enter_context(shared(vec4, len(p)))
        self.field_grad = owners.enter_context(shared(vec4, (h, w)))
        self.sample_grad = owners.enter_context(shared(vec4, len(p)))
        self.use_filter = route.startswith("texture")
        self.use_blend = route.endswith("blend")
        arg, kind = ti.graph.Arg, ti.graph.ArgKind
        a = arg(kind.NDARRAY, "field", vec4, ndim=2)
        s = arg(kind.NDARRAY, "samples", vec4, ndim=1)
        uv = arg(kind.NDARRAY, "uv", vec2, ndim=1)
        tex = arg(kind.TEXTURE, "image", ndim=2)
        common = {"field": self.field.ndarray, "samples": self.sampled.ndarray, "uv": self.points}
        fwd, bwd = ti.graph.GraphBuilder(), ti.graph.GraphBuilder()
        forward_args, backward_args = dict(common), dict(common)
        backward_args.update(field=self.field_grad.ndarray, samples=self.sample_grad.ndarray)
        if self.use_filter:
            self.texture = ti.Texture(ti.Format.rgba32f, (w, h))
            fwd.dispatch(pack, a, arg(kind.RWTEXTURE, "storage", ndim=2, fmt=ti.Format.rgba32f))
            cached = ti.graph.GraphBuilder()
            for builder in (fwd, cached):
                builder.dispatch(filtered_sample, tex, uv, s, arg(kind.SCALAR, "width", ti.i32),
                                 arg(kind.SCALAR, "height", ti.i32), template_args={"two_rows": filter_taps == 2})
            forward_args.update(storage=self.texture, image=self.texture, width=w, height=h)
            self.cached = cached.compile()
            owners.callback(self.cached.close)
            self.cached_args = self.cached.bind({k: forward_args[k] for k in ("image", "uv", "samples", "width", "height")})
        else:
            fwd.dispatch(manual_sample, a, uv, s)
        if self.use_blend:
            gfx = ti.hardware.graphics
            # Shared CUDA storage is acquired on Forge's compute queue. Give
            # graphics a runtime-tracked producer and a private vertex input.
            self.graphics_grad = ti.ndarray(vec4, len(p))
            bwd.dispatch(stage_adjoint, s, arg(kind.NDARRAY, "graphics_grad", vec4, ndim=1))
            backward_args["graphics_grad"] = self.graphics_grad
            with tempfile.TemporaryDirectory() as temp:
                vert, frag = (compile_shader(stage, w, h, Path(temp) / f"{stage}.spv") for stage in ("vert", "frag"))
            addition = gfx.ColorTarget(True, src_color_factor="one", dst_color_factor="one",
                                       src_alpha_factor="one", dst_alpha_factor="one")
            pipeline = owners.enter_context(gfx.VulkanGraphicsPipeline(
                vert, frag, topology="points", vertex_bindings=(gfx.VertexBinding(0, 8),),
                vertex_attributes=(gfx.VertexAttribute(0, 0, ti.Format.rg32f, 0),),
                shader_buffer_bindings=(gfx.ShaderBufferBinding(0, 0, "storage", "read"),),
                color_targets=(addition,), name="Bilinear atlas gradient",
            ))
            draw = pipeline.pass_draw(gfx.Draw(len(p), instance_count=4), vertex_buffers={0: "uv"},
                                      shader_buffers={(0, 0): "graphics_grad"})
            rec = pipeline.record_pass((draw,), colors=(gfx.ColorAttachment("image", clear_value=(0, 0, 0, 0)),))
            self.attachment = ti.Texture(ti.Format.rgba32f, (w, h))
            backward_args["image"] = self.attachment
            bwd.append_native(rec, admission="auto")
            bwd.dispatch(unpack, tex, a)
        else:
            bwd.dispatch(clear, a)
            bwd.dispatch(atomic_adjoint, s, uv, a)
        self.graphs = []
        for builder, args in ((fwd, forward_args), (bwd, backward_args)):
            graph = builder.compile()
            owners.callback(graph.close)
            self.graphs.append((graph, graph.bind(args)))

    def run(self, backward):
        graph, bindings = self.graphs[int(backward)]
        graph.run(bindings)

    def exchange(self, tensor, backward):
        src, dst = (self.sample_grad, self.field_grad) if backward else (self.field, self.sampled)
        stream = torch.cuda.current_stream(tensor.device)
        with src.torch_access(stream) as buf:
            tensor.record_stream(stream)
            buf.copy_(tensor)
        self.run(backward)
        with dst.torch_access(stream) as buf:
            return buf.clone()


class Sample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, plan):
        ctx.plan = plan
        return plan.exchange(source, False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, adjoint):
        return ctx.plan.exchange(adjoint, True), None


def normalized_grid(p, w, h):
    return (2 * (p + 0.5) / p.new_tensor([w, h]) - 1).view(1, 1, -1, 2)


def sample_grid(a, grid):
    image = a.permute(2, 0, 1)[None]
    return F.grid_sample(image, grid, padding_mode="border", align_corners=False)[0, :, 0].T


def train_pixel_reference(host, uv, target, updates):
    """Torch reference for the exact pixel-coordinate objective on rectangular grids."""
    height, width, _ = host.shape
    x, y = uv.floor().long().unbind(1)
    fx, fy = (uv - uv.floor()).unbind(1)
    indices, weights = [], []
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        indices.append((y + dy).clamp_max(height - 1) * width + (x + dx).clamp_max(width - 1))
        weights.append((fx if dx else 1 - fx) * (fy if dy else 1 - fy))
    index = torch.stack(indices, dim=1)
    weight = torch.stack(weights, dim=1).unsqueeze(-1)
    model = torch.nn.Parameter(host.cuda())
    optimizer = torch.optim.Adam([model], lr=0.02)
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        value = (model.view(-1, 4)[index] * weight).sum(dim=1)
        (value - target).square().mean().backward()
        optimizer.step()
    return model.detach()


def timestamp_graphs(graphs, repeats, seed):
    rng = random.Random(seed)
    durations = {name: [] for name in graphs}
    result = {}
    for i in range(3 + repeats):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            graph, bindings = graphs[name]
            report = graph.submit(bindings, telemetry="timestamps").telemetry()
            if i >= 3 and report.gpu_duration_ns is not None:
                durations[name].append(report.gpu_duration_ns / 1e6)
            result[name] = {
                "scope": report.gpu_timestamp_scope,
                "exact": report.gpu_timestamp_exact,
                "changed_path": report.gpu_measurement_path_changed,
            }
    for name, values in durations.items():
        result[name]["median_ms"] = statistics.median(values) if values else None
    return result


def measure_shared_atlas(host, points, args, owners):
    """Sample distinct coordinate sets in one Graph after a single atlas refresh."""
    h, w, _ = host.shape
    rng = torch.Generator().manual_seed(3127)
    views = [points]
    for _ in range(1, args.reuse_views):
        p = torch.rand(points.shape, generator=rng)
        if args.distribution == "hot":
            p = 0.46 + 0.08 * p
        scale = 2 ** args.phase_bits
        views.append((p * torch.tensor((w - 1, h - 1)) * scale).round() / scale)
    field = ti.ndarray(vec4, (h, w))
    field.from_numpy(host.numpy())
    image = ti.Texture(ti.Format.rgba32f, (w, h))
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    field_arg = arg(kind.NDARRAY, "field", vec4, ndim=2)
    image_arg = arg(kind.TEXTURE, "image", ndim=2)
    builders = {name: ti.graph.GraphBuilder() for name in ("manual", "texture")}
    builders["texture"].dispatch(pack, field_arg, arg(kind.RWTEXTURE, "storage", ndim=2, fmt=ti.Format.rgba32f))
    bindings = {"field": field}
    outputs = []
    for i, p in enumerate(views):
        positions = ti.ndarray(vec2, len(p))
        positions.from_numpy(p.numpy())
        out = ti.ndarray(vec4, len(p))
        outputs.append(out)
        point_name, out_name = f"points_{i}", f"out_{i}"
        bindings.update({point_name: positions, out_name: out})
        point_arg = arg(kind.NDARRAY, point_name, vec2, ndim=1)
        out_arg = arg(kind.NDARRAY, out_name, vec4, ndim=1)
        builders["manual"].dispatch(manual_sample, field_arg, point_arg, out_arg)
        builders["texture"].dispatch(filtered_sample, image_arg, point_arg, out_arg,
                                     arg(kind.SCALAR, "w", ti.i32), arg(kind.SCALAR, "h", ti.i32),
                                     template_args={"two_rows": args.filter_taps == 2})
    references = [sample_grid(host.double(), normalized_grid(p.double(), w, h)) for p in views]
    cases, graphs, errors = {}, {}, {}
    for name, builder in builders.items():
        graph = builder.compile()
        owners.callback(graph.close)
        params = dict(bindings)
        if name == "texture":
            params.update(image=image, storage=image, w=w, h=h)
        bound = graph.bind(params)
        graph.run(bound)
        errors[name] = 0.0
        for output, reference in zip(outputs, references):
            observed = torch.from_numpy(output.to_numpy()).double()
            torch.testing.assert_close(observed, reference, atol=3e-5, rtol=2e-5)
            errors[name] = max(errors[name], (observed - reference).abs().max().item())
        cases[name] = (lambda graph=graph, bound=bound: graph.run(bound), ti.sync)
        graphs[name] = graph, bound
    timings = measure(cases, args.repeats, args.order_seed)
    result = {"views": len(views), "output_max_abs": errors, "wall": timings}
    if args.gpu_timestamps:
        result["gpu_timestamps"] = timestamp_graphs(graphs, args.repeats, args.order_seed)
    return result


def measure(cases, repeats, seed, profile=False):
    """Shuffle each balanced round; wait for each participating API before and after a sample."""
    values = {name: [] for name in cases}
    rng = random.Random(seed)
    for i in range(5 + repeats):
        order = list(cases)
        rng.shuffle(order)
        for name in order:
            fn, fence = cases[name]
            fence()
            if profile and i == 5:
                torch.cuda.cudart().cudaProfilerStart()
            t = time.perf_counter_ns()
            fn()
            fence()
            if i >= 5:
                values[name].append((time.perf_counter_ns() - t) / 1e6)
            if profile and i == 5:
                torch.cuda.cudart().cudaProfilerStop()
    return {name: {"median_ms": statistics.median(seq), "samples_ms": seq} for name, seq in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    routes = ("cuda", "manual-atomic", "texture-atomic", "manual-blend", "texture-blend")
    parser.add_argument("--route", choices=("all", *routes), default="all")
    parser.add_argument("--samples", type=int, default=65536)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--distribution", choices=("uniform", "hot"), default="uniform")
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--order-seed", type=int, default=174, help="Shuffle timing order only")
    parser.add_argument("--profile", action="store_true", help="Capture the first warmed single-route training step")
    parser.add_argument("--gpu-timestamps", action="store_true", help="Also query Forge submission timestamps after timing")
    parser.add_argument("--reuse-views", type=int, default=0,
                        help="Compare resident forward graphs sampling this many independent sets after one refresh")
    parser.add_argument("--phase-bits", type=int, choices=(4, 5, 8), default=5,
                        help="Fractional texel coordinate bits for this fixed sampling pattern")
    parser.add_argument("--filter-taps", type=int, choices=(1, 2), default=2)
    parser.add_argument("--target", type=Path, help="RGBA reference image for the fitted atlas")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    w, h, n = args.width, args.height, args.samples
    if min(w, h, n, args.repeats) < 1:
        parser.error("positive atlas dimensions, samples and repeats are required")
    if args.profile and args.route == "all":
        parser.error("select one route for a profiling window")
    if args.reuse_views < 0 or (args.reuse_views and args.route == "cuda"):
        parser.error("shared-atlas view comparison requires a Vulkan route and a nonnegative view count")
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(533)
    host = torch.randn(h, w, 4, generator=rng)
    p = torch.rand(n, 2, generator=rng)
    if args.distribution == "hot":
        p = 0.46 + 0.08 * p
    p *= torch.tensor((w - 1, h - 1))
    p[:min(4, n)] = torch.tensor(((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)))[:min(4, n)]
    phase_scale = 2 ** args.phase_bits
    p = (p * phase_scale).round() / phase_scale
    upstream = torch.randn(n, 4, generator=rng)
    truth = torch.rand(h, w, 4, generator=rng)
    if args.target:
        from PIL import Image
        with Image.open(args.target) as img:
            truth = torch.from_numpy(np.array(img.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS))).float() / 255
    expected_atlas = host.double().requires_grad_()
    expected = sample_grid(expected_atlas, normalized_grid(p.double(), w, h))
    expected_grad, = torch.autograd.grad(expected, expected_atlas, upstream.double())
    target = sample_grid(truth, normalized_grid(p, w, h)).cuda()
    uv = p.cuda()
    props = torch.cuda.get_device_properties(uv.device)
    device_uuid = uuid.UUID(str(props.uuid)).hex
    result = {"device": props.name, "uuid": device_uuid, "width": w, "height": h,
              "samples": n, "distribution": args.distribution, "target": args.target.name if args.target else "seeded",
              "phase_bits": args.phase_bits, "filter_taps": args.filter_taps, "order_seed": args.order_seed, "routes": {}}
    selected = routes if args.route == "all" else (args.route,)
    if any(name != "cuda" for name in selected):
        ti.init(arch=ti.vulkan, enable_fallback=False)
        diag = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
        if diag["device_uuid"] != device_uuid:
            raise RuntimeError("Select the Vulkan device matching the Torch CUDA device UUID")
    def interop_fence():
        torch.cuda.synchronize()
        ti.sync()

    grid = normalized_grid(uv, w, h)

    def cuda_sample(a):
        return sample_grid(a, grid)

    with ExitStack() as owners:
        steps, resident, models, plans = {}, {}, {}, {}
        for name in selected:
            source = torch.nn.Parameter(host.cuda())
            sample = cuda_sample
            row = result["routes"][name] = {}
            if name != "cuda":
                plan = VulkanSampler(p, h, w, name, owners, args.filter_taps)
                plans[name] = plan
                def sample(a, plan=plan):
                    return Sample.apply(a, plan)
                resident[name + "/forward"] = (lambda plan=plan: plan.run(False), ti.sync)
                resident[name + "/backward"] = (lambda plan=plan: plan.run(True), ti.sync)
                if plan.use_filter:
                    resident[name + "/cached_sample"] = (lambda plan=plan: plan.cached.run(plan.cached_args), ti.sync)
            actual = sample(source)
            if name.startswith("texture"):
                filtered_sample(plan.texture, plan.points, plan.sampled.ndarray, w, h, False)
                with plan.sampled.torch_access() as native:
                    row["single_sample_output_max_abs"] = (native.cpu().double() - expected).abs().max().item()
            grad, = torch.autograd.grad(actual, source, upstream.cuda())
            row["output_max_abs"] = (actual.cpu().double() - expected).abs().max().item()
            row["gradient_max_abs"] = (grad.cpu().double() - expected_grad).abs().max().item()
            torch.testing.assert_close(actual.cpu().double(), expected, atol=3e-5, rtol=2e-5,
                                       msg=lambda detail: f"{name} forward: {detail}")
            torch.testing.assert_close(grad.cpu().double(), expected_grad, atol=6e-4, rtol=4e-5,
                                       msg=lambda detail: f"{name} VJP: {detail}")
            optimizer = torch.optim.Adam([source], lr=0.02)
            def step(sample=sample, source=source, optimizer=optimizer):
                optimizer.zero_grad(set_to_none=True)
                loss = (sample(source) - target).square().mean()
                loss.backward()
                optimizer.step()
            row["mse_before"] = (actual.detach() - target).square().mean().item()
            steps[name] = (step, torch.cuda.synchronize if name == "cuda" else interop_fence)
            models[name] = sample, source
        training = measure(steps, args.repeats, args.order_seed, args.profile)
        exact_grid = all(size & (size - 1) == 0 for size in (w, h))
        pixel_reference = None
        if not exact_grid and any(name != "cuda" for name in selected):
            pixel_reference = train_pixel_reference(host, uv, target, 5 + args.repeats)
        for name, (sample, source) in models.items():
            row = result["routes"][name]
            row["training"] = training[name]
            row["mse_after"] = (sample(source).detach() - target).square().mean().item()
            if not row["mse_after"] < row["mse_before"]:
                raise AssertionError("training loss did not decrease")
            if "cuda" in models:
                baseline = models["cuda"][1].detach()
                difference = source.detach() - baseline
                row["trained_model_max_abs"] = difference.abs().max().item()
                row["trained_model_rmse"] = difference.square().mean().sqrt().item()
                # CUDA grid_sample round-trips coordinates through [-1, 1].
                # Non-power-of-two extents can move a sample by several ULPs.
                if row["trained_model_rmse"] > 2e-5:
                    raise AssertionError(f"{name}: trained atlas RMS difference exceeds 2e-5")
                torch.testing.assert_close(torch.tensor(row["mse_after"]), torch.tensor(result["routes"]["cuda"]["mse_after"]),
                                           atol=1e-6, rtol=1e-5)
                if exact_grid:
                    torch.testing.assert_close(source.detach(), baseline, atol=2e-4, rtol=2e-5)
            if pixel_reference is not None and name != "cuda":
                row["pixel_reference_trained_max_abs"] = (source.detach() - pixel_reference).abs().max().item()
                torch.testing.assert_close(source.detach(), pixel_reference, atol=2e-4, rtol=2e-5,
                                           msg=lambda detail: f"{name} trained pixel-space atlas: {detail}")
            # Alternate signs to catch stale forward or backward results on reuse.
            for sign in (1, -1, 1, -1):
                value = sample(source * sign)
                adj, = torch.autograd.grad(value, source, (sign * upstream).cuda())
                torch.testing.assert_close(adj.cpu().double(), expected_grad, atol=6e-4, rtol=4e-5,
                                           msg=lambda detail: f"{name} repeated VJP: {detail}")
                torch.testing.assert_close(value.detach() * sign, cuda_sample(source.detach()),
                                           atol=3e-5, rtol=2e-5)
        for plan in plans.values():
            with ti.interop.torch_access((plan.field, plan.sample_grad)) as (values, adjoints):
                values.copy_(models[selected[0]][1].detach())
                adjoints.copy_(upstream.cuda())
            plan.run(False)
        result["resident"] = measure(resident, args.repeats, args.order_seed)
        if args.gpu_timestamps:
            graphs = {}
            for name, plan in plans.items():
                graphs[name + "/forward"], graphs[name + "/backward"] = plan.graphs
                if plan.use_filter:
                    graphs[name + "/cached_sample"] = plan.cached, plan.cached_args
            result["gpu_timestamps"] = timestamp_graphs(graphs, args.repeats, args.order_seed)
        if args.reuse_views:
            result["shared_atlas"] = measure_shared_atlas(host, p, args, owners)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v["training"]["median_ms"] for k, v in result["routes"].items()})


if __name__ == "__main__":
    main()
