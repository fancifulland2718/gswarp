"""Compare the same view on RTX 5090 CUDA/Vulkan, including a resident raster/adjoint chain."""

import argparse
import hashlib
import json
import os
import statistics
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from forge_dynamic_binning import fence, scene, standard, step, ti
from forge_raster_hardware import measure
from gswarp._internal.backends.forge import runtime, tiles, tiles_warp32, vulkan_buffers
from gswarp._internal.backends.select import clear_method_plan_cache


@ti.func
def subgroup_ballot32(predicate):
    bit = ti.cast(predicate != 0, ti.u32) << ti.cast(ti.simt.subgroup.invocation_id(), ti.u32)
    return ti.simt.subgroup.reduce_or(bit)


@ti.func
def subgroup_shuffle32(mask, value, index):
    return ti.simt.subgroup.shuffle(value, index)


@ti.func
def subgroup_shuffle_up32(mask, value, offset):
    return ti.simt.subgroup.shuffle_up(value, offset)


@ti.kernel
def probe_lane_map(bad: ti.types.ndarray(ti.i32, ndim=1)):
    ti.loop_config(block_dim=128)
    for i in range(4096):
        if ti.simt.subgroup.group_size() != 32 or ti.simt.subgroup.invocation_id() != i % 32:
            bad[0] += 1


def compare(value, reference):
    value, reference = value.detach().cpu(), reference.detach().cpu()
    if value.is_floating_point():
        torch.testing.assert_close(value, reference, rtol=3e-5, atol=2e-6)
    else:
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    return float((value - reference).abs().max())


def cross_device_error(value, reference):
    value, reference = value.detach().cpu(), reference.detach().cpu()
    if not value.is_floating_point():
        compare(value, reference)
        return {"mismatches": 0}
    assert torch.isfinite(value).all() and torch.isfinite(reference).all()
    diff = (value.double() - reference.double()).abs()
    outside = diff > 2e-6 + 3e-5 * reference.abs()
    return {"max_abs": float(diff.max()), "relative_l2": float(diff.norm() / reference.double().norm().clamp_min(1e-15)),
            "outside_same_device_tolerance": int(outside.sum()), "elements": value.numel()}


def binding_ledger(call, arch):
    rows, downloads = [], []
    original_submit, original_read = runtime._submit_borrowed, vulkan_buffers.DeviceOutputs.readback

    def submit(kernel, args, device, native_bindings=None):
        external = {param.name: a.nbytes for i, (param, a) in enumerate(zip(kernel._primal.arguments, args))
                    if isinstance(a, torch.Tensor) and i not in (native_bindings or {}) and a.numel()}
        rows.append({"kernel": kernel.__name__, "external_tensor_bytes": external})
        return original_submit(kernel, args, device, native_bindings)

    def readback(batch, tensors):
        bindings = batch.bindings()
        sizes = [t.nbytes for t in tensors if t.data_ptr() in bindings]
        if sizes:
            downloads.append(sizes)
        return original_read(batch, tensors)

    with patch.object(runtime, "_submit_borrowed", submit), patch.object(vulkan_buffers, "_submit_borrowed", submit), \
            patch.object(vulkan_buffers.DeviceOutputs, "readback", readback):
        call()
    return {"binding": "host_external" if arch == "vulkan" else "cuda_pointer",
            "launches": rows, "explicit_readback_batches_bytes": downloads}


def capture_chain(call):
    stages = ("render", "backward", "project_backward", "covariance_backward")
    kernels, captured = {}, {}
    original = runtime._submit_borrowed

    def record(kernel, args, *rest):
        if kernel.__name__ in stages or kernel is tiles.emit:
            kernels[kernel.__name__] = kernel
            captured[kernel] = dict(zip((p.name for p in kernel._primal.arguments), args, strict=True))
        return original(kernel, args, *rest)

    # Capture unsorted emission in Torch tensors. A native sort mutates its
    # Forge-owned keys and IDs before the standalone primitive replay reads them.
    with (
        patch.dict(os.environ, GSWARP_FORGE_VULKAN_IO="external"),
        patch.object(tiles, "use_native_tile_sort", return_value=False),
        patch.object(runtime, "_submit_borrowed", record),
    ):
        call()
    if set(kernels) != {*stages, "emit"}:
        raise RuntimeError("Incomplete four-kernel capture")
    return captured, tuple(kernels[name] for name in stages)


def bin_primitives(emitted, device, samples):
    source_keys, source_ids, ends = (emitted[k].detach().cpu().numpy() for k in ("keys", "ids", "ends"))
    source_counts = np.diff(ends, prepend=np.int64(0))
    order = np.argsort(source_keys, kind="stable")
    keys, ids = ti.ndarray(ti.i64, len(source_keys)), ti.ndarray(ti.i32, len(source_ids))
    counts = ti.ndarray(ti.i64, len(ends))
    scan = ti.algorithms.PrefixSumExecutor(len(ends))
    scan_times, sort_times = [], []
    with ti.algorithms.PreparedSortPlan(keys, ids) as sort:
        for n in range(3 + samples):
            counts.from_numpy(source_counts)
            keys.from_numpy(source_keys)
            ids.from_numpy(source_ids)
            fence(device)
            scan_ms = measure(lambda: scan.run(counts), device, 1)
            sort_ms = measure(sort.run, device, 1)
            if n >= 3:
                scan_times.append(scan_ms)
                sort_times.append(sort_ms)
        np.testing.assert_array_equal(counts.to_numpy(), ends)
        np.testing.assert_array_equal(keys.to_numpy(), source_keys[order])
        np.testing.assert_array_equal(ids.to_numpy(), source_ids[order])
        plan = sort.report()
    return {"scan_i64_ms": scan_times, "stable_sort_i64_i32_ms": sort_times,
            "sort_kind": plan["kind"], "pairs": len(source_keys), "points": len(source_counts),
            "input_sha256": hashlib.sha256(source_keys.tobytes()+source_ids.tobytes()+source_counts.tobytes()).hexdigest()}


def pixel_threshold(render_args, x, y):
    h, w = render_args["last"].shape
    tile = (y // 16) * ((w + 15) // 16) + x // 16
    start, end = render_args["ranges_in"][tile].tolist()
    ids = render_args["ids"][start:end].long()
    xy, conic, opacity = (render_args[k][ids].detach().cpu().double() for k in ("xy", "conic", "opacity"))
    dx, dy = (xy - torch.tensor([x, y])).unbind(1)
    a, b, c = conic.unbind(1)
    power = -0.5 * (a * dx.square() + c * dy.square()) - b * dx * dy
    alphas = torch.where(power <= 0, (opacity * power.exp()).clamp_max(0.99), 0.)
    closest = int((alphas - 1 / 255).abs().argmin())
    return {"pixel_xy": [x, y], "ids_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
            "candidates": len(ids), "closest_id": int(ids[closest]), "alpha_fp64_from_projected": float(alphas[closest]),
            "last": int(render_args["last"][y, x]), "start": start, "closest_offset": closest,
            "transmittance": float(render_args["transmittance"][0, y, x].detach())}


def resident_chain(captured, kernels, device, samples):
    render, adjoint, project, covariance = kernels
    buffers, bindings = {}, {}
    for kernel in kernels:
        named = {}
        for param in kernel._primal.arguments:
            arg = captured[kernel][param.name]
            if isinstance(arg, torch.Tensor):
                # Reuse one native allocation for aliases with the same typed layout.
                key = arg.data_ptr(), arg.shape, param.annotation.dtype
                if key not in buffers:
                    native = ti.ndarray(param.annotation.dtype, tuple(arg.shape[:param.annotation.ndim]))
                    native.from_numpy(arg.detach().contiguous().cpu().numpy())
                    buffers[key] = native
                named[param.name] = buffers[key]
            else:
                named[param.name] = arg
        bindings[kernel] = named

    links = ((render, "last", adjoint, "last"), (render, "transmittance", adjoint, "transmittance"),
             (adjoint, "g_xy", project, "g_center"), (adjoint, "g_conic", project, "g_conic"),
             (adjoint, "g_z", project, "g_depth"), (project, "g_cov", covariance, "g_cov"))
    if any(bindings[a][out] is not bindings[b][inp] for a, out, b, inp in links):
        raise RuntimeError("Resident kernels lost an intermediate binding")
    accumulators = ("g_xy", "g_conic", "g_z", "g_rgb", "g_opacity")
    program = ti.lang.impl.get_runtime().prog
    argv = {k: tuple(bindings[k].values()) for k in kernels}

    def run():
        for name in accumulators:
            program.fill_int(bindings[adjoint][name].arr, 0)
        for kernel in kernels:
            runtime.launch(kernel, *argv[kernel])

    run()
    errors = {}
    outputs = (("color", "depth", "alpha", "last", "transmittance"), accumulators,
               ("proxy", "g_mean", "g_cov"), ("gs", "gq"))
    for kernel, names in zip(kernels, outputs, strict=True):
        for name in names:
            value = torch.from_numpy(bindings[kernel][name].to_numpy())
            errors[f"{kernel.__name__}.{name}"] = compare(value, captured[kernel][name])
    for _ in range(3):
        run()
    fence(device)
    chain_ms = [measure(run, device, 4) for _ in range(samples)]
    isolated = {}
    for kernel in (render, adjoint):
        timings = []
        for _ in range(samples):
            if kernel is adjoint:
                for name in accumulators:
                    program.fill_int(bindings[adjoint][name].arr, 0)
                fence(device)
            timings.append(measure(lambda: runtime.launch(kernel, *argv[kernel]), device, 8))
        isolated[kernel.__name__] = timings
    return chain_ms, errors, isolated


def trace_public(call, device):
    def mark(fn):
        @wraps(fn)
        def traced(*args, **kwargs):
            with torch.cuda.nvtx.range("gswarp.stage." + fn.__name__):
                return fn(*args, **kwargs)
        return traced

    with ExitStack() as scope:
        for name in ("preprocess_stage", "_build_binning_state", "render_stage", "rasterize_gaussians_backward_typed"):
            scope.enter_context(patch.object(standard, name, mark(getattr(standard, name))))
        clear_method_plan_cache()
        call()
        fence(device)
        with torch.cuda.profiler.profile(), torch.cuda.nvtx.range("gswarp.traced_frames"):
            for _ in range(12):
                call()
            fence(device)
    clear_method_plan_cache()


@ti.kernel
def increment(x: ti.types.ndarray(ti.f32, ndim=1)):
    for i in x:
        x[i] += 1


def interop_probe():
    buffer = torch.zeros(16, device="cuda")
    torch.cuda.synchronize()
    caps = ti.interop.capabilities()
    try:
        view = ti.interop.from_dlpack(buffer)
    except (RuntimeError, BufferError, ValueError) as exc:
        return {"capabilities": caps, "cuda_torch_import": str(exc)}
    with view:
        increment(view)
        ti.sync()
    torch.testing.assert_close(buffer, torch.ones_like(buffer))
    return {"capabilities": caps, "cuda_torch_import": "kernel updated original allocation"}


def host_endpoints(host, config, device):
    inputs = {k: v.detach().to(device, non_blocking=True).requires_grad_(v.requires_grad) for k, v in host.items()}
    camera = {k: v.to(device, non_blocking=True) for k, v in config._asdict().items() if isinstance(v, torch.Tensor)}
    output = step(inputs, config._replace(**camera))
    cpu_output = {k: v.detach().to("cpu", non_blocking=True) for k, v in output.items()}
    fence(device)
    return cpu_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("cuda", "vulkan"))
    parser.add_argument("--route", required=True, choices=("pixel", "cooperative", "auto"))
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--io", choices=("device", "resident"), default="resident")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--trace", action="store_true", help="Mark 12 additional warm steps and their stages with NVTX")
    parser.add_argument("--host-endpoints", action="store_true", help="Also time CPU inputs and host-ready outputs on both APIs")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    os.environ.update(GSWARP_DSL="forge", GSWARP_ARCH=args.arch, GSWARP_FORGE_VULKAN_SORT="auto",
                      GSWARP_FORGE_VULKAN_IO=args.io,
                      GSWARP_FORGE_RASTER="pixel" if args.route == "pixel" else "auto")
    torch.set_num_threads(4)
    device = torch.device("cpu" if args.arch == "vulkan" else "cuda:0")
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    prog = ti.lang.impl.get_runtime().prog
    is_vk = args.arch == "vulkan"
    facts = (json.loads(prog._vulkan_runtime_diagnostics()["device_json"]) if is_vk else prog._cuda_device_identity())
    cuda_uuid = str(torch.cuda.get_device_properties(0).uuid).lower().replace("gpu-", "").replace("-", "")
    uuid = facts["device_uuid"] if is_vk else ti.interop.current_cuda_device_uuid().hex()
    if "RTX 5090" not in facts["device_name"] or uuid.lower() != cuda_uuid:
        raise RuntimeError(f"Expected the same RTX 5090 for Forge and Torch, got {facts} / {cuda_uuid}")
    report = {"arch": args.arch, "route": args.route, "io": args.io, "uuid": uuid, "hardware": facts, "interop": interop_probe()}
    with patch.object(scene, "DEVICE", torch.device("cpu")):
        host = scene._make_inputs(8192, 64)
        host_config = scene._settings(192, 192)._replace(binning_sort_mode="warp_radix", scale_modifier=2)
    with torch.no_grad():
        host["means3D"][::8, 2] = 2.25
    data = {k: t.detach().to(device).requires_grad_(t.requires_grad) for k, t in host.items()}
    with patch.object(scene, "DEVICE", device):
        settings = scene._settings(192, 192)._replace(binning_sort_mode="warp_radix", scale_modifier=2)

    def call():
        return step(data, settings)

    with patch.dict(os.environ, GSWARP_FORGE_RASTER="pixel", GSWARP_FORGE_VULKAN_IO="device"):
        baseline = call()
    with ExitStack() as scope:
        if is_vk:
            caps = prog.get_device_caps()
            names = ("subgroup_arithmetic", "subgroup_ballot", "subgroup_shuffle", "subgroup_shuffle_relative", "atomic_float_add")
            report["spirv_caps"] = {name: bool(caps.get("spirv_has_"+name)) for name in names}
            report["forge_subgroup_ballot_api"] = hasattr(ti.simt.subgroup, "ballot")
        if is_vk and args.route == "cooperative":
            if facts["subgroup_size"] != 32 or not all(report["spirv_caps"].values()):
                raise RuntimeError("This RTX-only diagnostic requires the measured 32-lane capabilities")
            bad = ti.ndarray(ti.i32, 1)
            bad.fill(0)
            probe_lane_map(bad)
            if bad.to_numpy()[0]:
                raise RuntimeError("Lane layout differs from the CUDA traversal")
            # Compile the identical CUDA traversal against Vulkan subgroup primitives in this process.
            for attr, target in (("ballot", subgroup_ballot32), ("shfl_sync_i32", subgroup_shuffle32),
                                 ("shfl_sync_f32", subgroup_shuffle32), ("shfl_up_f32", subgroup_shuffle_up32)):
                scope.enter_context(patch.object(ti.simt.warp, attr, target))
            def cooperative(*args, image_grads=(True, True, True), **kwargs):
                return tiles_warp32.render, tiles_warp32.warp32_adjoint(image_grads)

            scope.enter_context(patch.object(tiles, "raster_kernels", cooperative))
        result = call()
        report["same_device_max_abs"] = {k: compare(v, baseline[k]) for k, v in result.items()}
        if args.reference:
            reference = torch.load(args.reference, map_location="cpu", weights_only=True)
            report["cuda_reference_errors"] = {k: cross_device_error(v, reference[k]) for k, v in result.items()}
        if args.snapshot:
            torch.save({k: v.detach().cpu() for k, v in result.items()}, args.snapshot)
        for _ in range(4):
            call()
        fence(device)
        with torch.cuda.nvtx.range("gswarp.public"):
            report["public_ms"] = [measure(call, device, 4) for _ in range(args.samples)]
        if args.host_endpoints:
            def host_call():
                return host_endpoints(host, host_config, device)

            report["host_max_abs"] = {k: compare(v, baseline[k]) for k, v in host_call().items()}
            for _ in range(3):
                host_call()
            report["host_to_host_ms"] = [measure(host_call, device, 4) for _ in range(args.samples)]
        report["ledger"] = binding_ledger(call, args.arch)
        captured, kernels = capture_chain(call)
        report["raster_kernels"] = [f"{k.__module__}.{k.__name__}" for k in kernels[:2]]
        report["pairs"] = captured[kernels[0]]["ids"].numel()
        report["pixel_threshold"] = pixel_threshold(captured[kernels[0]], 64, 129)
        report["bin_primitives"] = bin_primitives(captured[tiles.emit], device, args.samples)
        report["resident_four_ms"], report["chain_max_abs"], report["isolated_ms"] = resident_chain(
            captured, kernels, device, args.samples
        )
        if args.trace:
            trace_public(call, device)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.arch, args.route, "public", statistics.median(report["public_ms"]),
          "resident_four", statistics.median(report["resident_four_ms"]))


if __name__ == "__main__":
    main()
