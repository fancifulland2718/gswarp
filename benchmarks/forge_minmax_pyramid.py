"""Build a device-resident error pyramid with Vulkan sampler reduction or explicit texel reads."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import uuid

import numpy as np
import torch
import torch.nn.functional as F
import taichi_forge as ti

from forge_atlas_hardware import measure, timestamp_graphs


ro = ti.types.texture(2)
rw = ti.types.rw_texture(2, fmt=ti.Format.r32f)
plane = ti.types.ndarray(ti.f32, ndim=2)


@ti.kernel
def pack(source: plane, image: rw):
    for y, x in source:
        image.store(ti.math.ivec2(x, y), ti.math.vec4(source[y, x]))


@ti.kernel
def read_level(image: ro, output: plane):
    for y, x in output:
        output[y, x] = image.fetch(ti.math.ivec2(x, y), 0).x


@ti.func
def reduce_at(image: ti.template(), origin, width, height, filtered: ti.template(), maximum: ti.template()):
    value = 0.0
    if ti.static(filtered):
        uv = (ti.cast(origin, ti.f32) + 1.0) / ti.math.vec2(width, height)
        value = image.sample_lod(uv, 0.0).x
    else:
        value = image.fetch(origin, 0).x
        for dx, dy in ti.static(((1, 0), (0, 1), (1, 1))):
            pos = ti.min(origin + ti.math.ivec2(dx, dy), ti.math.ivec2(width - 1, height - 1))
            other = image.fetch(pos, 0).x
            if ti.static(maximum):
                value = ti.max(value, other)
            else:
                value = ti.min(value, other)
    return value


@ti.kernel
def pool(image: ro, dst: rw, width: ti.i32, height: ti.i32, filtered: ti.template(), maximum: ti.template()):
    for y, x in ti.ndrange((height + 1) // 2, (width + 1) // 2):
        value = reduce_at(image, ti.math.ivec2(2*x, 2*y), width, height, filtered, maximum)
        dst.store(ti.math.ivec2(x, y), ti.math.vec4(value))


@ti.kernel
def sparse_pool(image: ro, points: ti.types.ndarray(ti.math.ivec2, ndim=1),
                result: ti.types.ndarray(ti.f32, ndim=1), width: ti.i32, height: ti.i32,
                filtered: ti.template(), maximum: ti.template()):
    for i in points:
        result[i] = reduce_at(image, points[i], width, height, filtered, maximum)


def reference(values, maximum):
    levels = []
    while values.shape != (1, 1):
        if maximum:
            values = F.max_pool2d(values[None], 2, ceil_mode=True)[0]
        else:
            values = -F.max_pool2d(-values[None], 2, ceil_mode=True)[0]
        levels.append(values)
    return levels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=257)
    parser.add_argument("--height", type=int, default=193)
    parser.add_argument("--mode", choices=("max", "min"), default="max")
    parser.add_argument("--target", type=Path, help="Use signed luminance differences between adjacent image columns")
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--order-seed", type=int, default=174)
    parser.add_argument("--queries", type=int, default=0, help="Also compare random 2x2 bounds in the resident base image")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(args.width, args.height, args.repeats) < 1 or max(args.width, args.height) == 1:
        parser.error("requires a nonempty image, at least one reduction level and positive repeats")
    torch.set_num_threads(4)
    ti.init(arch=ti.vulkan, enable_fallback=False)
    props = torch.cuda.get_device_properties(0)
    dev = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()["device_json"])
    if dev["device_uuid"] != uuid.UUID(str(props.uuid)).hex:
        raise RuntimeError("Vulkan must use the same physical GPU as Torch CUDA")
    values = torch.randn(args.height, args.width, generator=torch.Generator().manual_seed(108))
    if args.target:
        from PIL import Image
        with Image.open(args.target) as image:
            grey = torch.from_numpy(np.array(image.convert("L").resize((args.width, args.height)))).float()/255
        values = grey - grey.roll(1, dims=1)
    # Distinct signed extrema on an odd edge exercise every coarser level.
    values[-1, -1], values[0, -1] = 7.0, -9.0
    maximum = args.mode == "max"
    expected = reference(values, maximum)
    cuda_input = values.cuda()
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    report = dict(device=props.name, uuid=dev["device_uuid"], width=args.width, height=args.height,
                  levels=len(expected), mode=args.mode, order_seed=args.order_seed,
                  input=args.target.name if args.target else "seeded", level_checks={})
    with ExitStack() as owners:
        shared = ti.interop.TorchVulkanBuffer
        source = owners.enter_context(shared(ti.f32, tuple(values.shape)))
        top = owners.enter_context(shared(ti.f32, (1, 1)))
        cases, resident, graphs, sparse_cases, sparse_graphs = {}, {}, {}, {}, {}
        if args.queries:
            rng = np.random.default_rng(417)
            xy = rng.integers([0, 0], [args.width, args.height], (args.queries, 2), dtype=np.int32)
            positions = ti.ndarray(ti.math.ivec2, args.queries)
            positions.from_numpy(xy)
            query_values = ti.ndarray(ti.f32, args.queries)
            x, y = xy.T
            x1, y1 = np.minimum(x + 1, args.width - 1), np.minimum(y + 1, args.height - 1)
            data = values.numpy()
            query_expected = (np.maximum if maximum else np.minimum).reduce(
                [data[y, x], data[y, x1], data[y1, x], data[y1, x1]])
        def sync():
            torch.cuda.synchronize()
            ti.sync()

        for name in ("manual", "sampler"):
            sampler = ti.hardware.sampling.SamplerConfig(
                address_mode_u="clamp_to_edge", address_mode_v="clamp_to_edge",
                reduction_mode=args.mode if name == "sampler" else "weighted_average")
            graph = ti.graph.GraphBuilder()
            images = [ti.Texture(ti.Format.r32f, (args.width, args.height), sampler=sampler)]
            params = {}
            width, height = args.width, args.height
            for i, level in enumerate(expected):
                images.append(ti.Texture(ti.Format.r32f, tuple(reversed(level.shape)), sampler=sampler))
                r, w, sx, sy = (f"{label}{i}" for label in ("image", "dst", "width", "height"))
                graph.dispatch(pool, arg(kind.TEXTURE, r, ndim=2), arg(kind.RWTEXTURE, w, ndim=2, fmt=ti.Format.r32f),
                               arg(kind.SCALAR, sx, ti.i32), arg(kind.SCALAR, sy, ti.i32),
                               template_args={"filtered": name == "sampler", "maximum": maximum})
                params.update({r: images[i], w: images[i+1], sx: width, sy: height})
                height, width = level.shape
            compiled = graph.compile()
            owners.callback(compiled.close)
            bound = compiled.bind(params)
            def run(g=compiled, b=bound):
                g.run(b)
            def full(run=run, first=images[0], last=images[-1]):
                with source.torch_access() as dst:
                    dst.copy_(cuda_input)
                pack(source.ndarray, first)
                run()
                read_level(last, top.ndarray)
                with top.torch_access() as val:
                    return val.clone()
            torch.testing.assert_close(full().cpu(), expected[-1], rtol=0, atol=0)
            for image, level in zip(images[1:], expected):
                out = ti.ndarray(ti.f32, tuple(level.shape))
                read_level(image, out)
                np.testing.assert_array_equal(out.to_numpy(), level.numpy())
            report["level_checks"][name] = len(expected)
            resident[name] = run, ti.sync
            cases[name] = full, sync
            graphs[name] = compiled, bound
            if args.queries:
                builder = ti.graph.GraphBuilder()
                builder.dispatch(sparse_pool, arg(kind.TEXTURE, "image", ndim=2),
                                 arg(kind.NDARRAY, "points", ti.math.ivec2, ndim=1),
                                 arg(kind.NDARRAY, "result", ti.f32, ndim=1), arg(kind.SCALAR, "w", ti.i32),
                                 arg(kind.SCALAR, "h", ti.i32), template_args={"filtered": name == "sampler", "maximum": maximum})
                query = builder.compile()
                owners.callback(query.close)
                qb = query.bind(dict(image=images[0], points=positions, result=query_values, w=args.width, h=args.height))
                query.run(qb)
                np.testing.assert_array_equal(query_values.to_numpy(), query_expected)
                sparse_cases[name] = (lambda q=query, b=qb: q.run(b)), ti.sync
                sparse_graphs[name] = query, qb
        cases["torch_cuda"] = lambda: reference(cuda_input, maximum), torch.cuda.synchronize
        report["cuda_endpoints"] = measure(cases, args.repeats, args.order_seed)
        report["resident"] = measure(resident, args.repeats, args.order_seed)
        report["instrumented_gpu"] = timestamp_graphs(graphs, args.repeats, args.order_seed)
        if args.queries:
            report["sparse"] = dict(queries=args.queries, resident=measure(sparse_cases, args.repeats, args.order_seed),
                                    gpu=timestamp_graphs(sparse_graphs, args.repeats, args.order_seed))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({group: {k: v["median_ms"] for k, v in report[group].items()}
           for group in ("cuda_endpoints", "resident", "instrumented_gpu")})


if __name__ == "__main__":
    main()
