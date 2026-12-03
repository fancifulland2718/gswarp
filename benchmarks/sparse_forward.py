"""Compare tile-list traversal policies in the normal standard 3DGS call."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from textwrap import dedent, indent
from time import perf_counter
from unittest.mock import patch

from binning_readback import native_forward
from raster_visibility_cost import Case, fixtures, step
from rasterizer_microbench import _make_inputs
from sh_ablation.integration import clock_reader, timed_stage
from warp_versions import rasterizer, torch, wp
from gswarp._internal.backends.warp import backend_3dgs, render_ops
from gswarp._stream import execution_context


ROOT = Path(__file__).resolve().parents[1]
BASE = "25c2d95"
KERNEL = "_render_tiles_tiled256_warp_kernel"


def archived(name):
    path = "gswarp/_internal/backends/warp/" + name + ".py"
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "show", f"{BASE}:{path}"],
        cwd=ROOT, encoding="utf8")


def load_module(folder, name, source):
    path = folder / (name + ".py")
    path.write_text(source, encoding="utf8")
    module_name = render_ops.__package__ + ".sparse_trial_" + name
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def variant(folder, name):
    source = archived("render_kernels")
    ops = archived("render_ops")
    if name == "reg64":
        source = source.replace("    @wp.kernel\n", "    @wp.kernel(cuda_max_registers=64)\n", 1)
    elif name == "lane_end":
        a = source.index("                contributor = contributor + 1")
        b = source.index("        if inside != 0:\n            n_contrib", a)
        body = source[source.index("                    # 2A:", a):b]
        source = source[:a] + ("                if done != 0:\n                    break\n"
                               "                contributor = contributor + 1\n" + indent(dedent(body), "                ")) + source[b:]
    elif name in ("warp32", "group64", "group128", "square64"):
        # Independently terminating groups traverse the original sorted tile list.
        width = {"warp32": 32, "group64": 64, "group128": 128, "square64": 64}[name]
        source = source.replace("(n_gs + 255) // 256", f"(n_gs + {width - 1}) // {width}")
        source = source.replace("all_done == _BLOCK_PIXELS_C", f"all_done == {width}")
        source = source.replace("i * 256 + local_id", f"i * {width} + local_id % {width}")
        source = source.replace("wp.min(256, n_gs - i * 256)", f"wp.min({width}, n_gs - i * {width})")
        if name == "square64":
            source = source.replace("(local_id % BLOCK_X)", "(local_id // 64 % 2) * 8 + local_id % 8")
            source = source.replace("(local_id // BLOCK_X)", "(local_id // 128) * 8 + local_id % 64 // 8")
        ops = ops.replace("block_dim=256", f"block_dim={width}")
    elif name in ("direct", "short128"):
        # Same per-pixel recurrence and reference order, loaded on demand.
        start = source.index("        rounds = ")
        end = source.index("        if inside != 0:\n            n_contrib", start)
        inner = dedent(source[source.index("                    d_x = ", start):end])
        inner = inner.replace("wp.tile_extract(t_feature, j)",
                              "wp.vec3(features_flat[3 * idx], features_flat[3 * idx + 1], features_flat[3 * idx + 2])")
        inner = inner.replace("wp.tile_extract(t_depth, j)", "depths[idx]")
        inner = inner.replace("done = 1", "break")
        direct = ("if inside != 0:\n    for j in range(n_gs):\n"
                  "        contributor = j + 1\n        idx = point_list[start + j]\n"
                  "        xy_j = points_xy_image[idx]\n        co_j = conic_opacity[idx]\n"
                  + indent(inner, "        "))
        body = indent(direct, "        ")
        if name == "short128":
            body = ("        if n_gs <= 128:\n" + indent(body, "    ") +
                    "        else:\n" + indent(source[start:end], "    "))
        source = source[:start] + body + source[end:]
    elif name == "bound":
        # For opacity <= 1, exp(-6) < 1/255 with ample rounding margin.
        source = source.replace("if power <= 0.0:", "if power <= 0.0 and (power > -6.0 or co_j[3] > 1.0):")
    elif name in ("initial", "tail", "initial_tail"):
        if name != "tail":
            a = source.index("            t_done =")
            b = source.index("            # ---- Cooperative", a)
            # Every scheduled image tile contains at least one in-bounds pixel.
            source = source[:a] + "            if i > 0:\n" + indent(source[a:b], "    ") + source[b:]
        if name != "initial":
            a = source.index("            safe_idx =")
            b = source.index("                feat_base =", a)
            source = source[:a] + """            my_xy = wp.vec2(0.0, 0.0)
            my_co = wp.vec4(0.0, 0.0, 0.0, 0.0)
            my_feature = wp.vec3(0.0, 0.0, 0.0)
            my_depth = float(0.0)
            if progress < n_gs:
                my_id = point_list[start + progress]
                my_xy = points_xy_image[my_id]
                my_co = conic_opacity[my_id]
""" + source[b:]
    elif name != "base":
        raise ValueError(name)
    kernel_module = load_module(folder, name + "_kernels", source)
    wrapper = load_module(folder, name + "_ops", ops)
    setattr(wrapper, KERNEL, getattr(kernel_module, KERNEL))
    wrapper._C4_LAUNCH_CACHE_FWD_RENDER_TILED256 = {}
    return wrapper


def adaptive_binning(folder):
    """Scan original counts once to choose work on exact tile references."""
    source = archived("binning_ops")
    capacity = "        wide_pair_count = _wide_pair_count_if_needed("
    preps = "        # ----- Prepare data"
    wide_test = source[source.index(capacity):source.index(preps)]
    source = source.replace(wide_test, "")
    decision = """
        num_rendered = None
        original_offsets = None
        if point_count > 0 and sort_mode == "warp_depth_stable_tile":
            original_offsets = _inclusive_scan_i32(tiles_touched)
            total = original_offsets[-1] if wide_pair_count is None else wide_pair_count
            num_rendered = _validate_pair_count(int(total.item()))
            if num_rendered <= point_count:
                sort_mode = "warp_radix"
"""
    marker = "        sorted_point_ids: torch.Tensor | None = None"
    source = source.replace(marker, wide_test + decision + "\n" + marker)
    source = source.replace("        elif torch_utils:\n            point_offsets",
                            "        elif original_offsets is not None:\n            point_offsets = original_offsets\n"
                            "        elif torch_utils:\n            point_offsets")
    source = source.replace("        if point_count > 0:\n            count_source",
                            "        if num_rendered is not None:\n            pass\n"
                            "        elif point_count > 0:\n            count_source")
    return load_module(folder, "adaptive_bin", source)._build_binning_state


def count_aware_binning(folder, name):
    source = archived("binning_kernels")
    start = source.index("    @wp.func\n    def _emit_tile_ids_for_coverage_wp")
    end = source.index("    @wp.func", start + 10)
    emitter = source[start:end].replace("_emit_tile_ids_for_coverage_wp", "_trial_emit")
    emitter = emitter.replace("        requested_mode: wp.int32,", "        expected_count: wp.int32,\n        requested_mode: wp.int32,")
    if name != "zero":
        emitter = emitter.replace("if area <= 1 or mode == TILE_COVERAGE_SNUGBOX:",
            "if area <= 1 or mode == TILE_COVERAGE_SNUGBOX or (mode == TILE_COVERAGE_ACCUTILE_SWEEP and area == expected_count):")
    a = source.index("    @wp.kernel\n    def _duplicate_with_keys_from_order_warp_kernel")
    b = source.index("    @wp.kernel", a + 10)
    fill = source[a:b].replace("_duplicate_with_keys_from_order_warp_kernel", "_trial_fill")
    fill = fill.replace("_emit_tile_ids_for_coverage_wp(", "_trial_emit(")
    fill = fill.replace("            coverage_mode,\n", "            point_offsets[idx] - off,\n            coverage_mode,\n")
    if name in ("zero", "both"):
        a = fill.index("        point_id = point_ids[idx]")
        b = fill.index("        coverage_mask =", a)
        fill = fill[:a] + """        off = int(0)
        if idx > 0:
            off = point_offsets[idx - 1]
        if point_offsets[idx] == off:
            return
        point_id = point_ids[idx]
        radius = radii[point_id]

""" + fill[b:]
    kernel = load_module(folder, "count_" + name + "_kernel", source[:start] + emitter + fill)._trial_fill
    mod = load_module(folder, "count_" + name + "_bin", archived("binning_ops"))
    mod._duplicate_with_keys_from_order_warp_kernel = kernel
    mod._C4_LAUNCH_CACHE_BINNING_DUPLICATE = {}
    return mod._build_binning_state


def view_reuse(folder, baseline):
    """Share only views owned by the fused preprocessing call being measured."""
    pre = archived("preprocess_ops")
    pre = pre.replace("def preprocess_gaussians(", """from dataclasses import dataclass

@dataclass(slots=True)
class TrialOutputs(PreprocessOutputs):
    launch_views: Any = None

def preprocess_gaussians(""")
    pre = pre.replace("        return PreprocessOutputs(\n            visible=visible,",
                      "        return TrialOutputs(launch_views=_e1_out,\n            visible=visible,")
    pre_mod = load_module(folder, "views_pre", pre)
    binning = archived("binning_ops")
    fields = {"wp.from_torch(tiles_touched, dtype=wp.int32)":8, "wp.from_torch(conic_opacity_f32, dtype=wp.vec4)":9,
              "wp.from_torch(cov2d_inv_f32, dtype=wp.vec3)":6, "wp.from_torch(points_xy_image_vec2, dtype=wp.vec2)":7,
              "wp.from_torch(radii_i32, dtype=wp.int32)":3}
    for old, index in fields.items():
        binning = binning.replace(old, f"preprocess_outputs.launch_views[{index}]")
    bin_mod = load_module(folder, "views_bin", binning)
    render = archived("render_ops")
    for old, index in (("torch_launch_array(points_xy_image, dtype=wp.vec2)", 7),
                       ("torch_launch_array(depths, dtype=wp.float32)", 2),
                       ("torch_launch_array(conic_opacity, dtype=wp.vec4)", 9)):
        render = render.replace(old, f"preprocess_outputs.launch_views[{index}]")
    wrapper = load_module(folder, "views_render", render)
    setattr(wrapper, KERNEL, getattr(baseline, KERNEL))
    wrapper._C4_LAUNCH_CACHE_FWD_RENDER_TILED256 = {}
    return lambda inputs: pre_mod.preprocess_3dgs_stage(inputs, capture_backward_interop=True), bin_mod._build_binning_state, wrapper


def verify(forward, inputs, target):
    out = forward()
    loss = (out[0] * target[0]).mean() + out[2].depth.mean() + out[2].alpha.mean()
    leaves = tuple(v for v in inputs.values() if v.requires_grad)
    return ([out[0].detach(), out[1], out[2].depth.detach(), out[2].alpha.detach(),
             out[0].grad_fn.forward_state.n_contrib], torch.autograd.grad(loss, leaves))


def measure(forward, leaves, target, module, steps, clocks, binning, settings):
    for _ in range(4):
        step(forward, leaves, target)
    torch.cuda.synchronize()
    before = clocks()
    start = perf_counter()
    for _ in range(steps):
        step(forward, leaves, target)
    torch.cuda.synchronize()
    elapsed = (perf_counter() - start) * 1000 / steps
    for _ in range(3):
        forward()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(steps):
        forward()
    torch.cuda.synchronize()
    fwd_chain = (perf_counter() - start) * 1000 / steps
    times = []
    for _ in range(5):
        out, timing = timed_stage(forward)
        times.append(timing)
        del out
    result = dict(step_ms=elapsed, fwd_chain_ms=fwd_chain, fwd_host_ms=median(h for h, _ in times),
                  fwd_event_ms=median(e for _, e in times), clocks=[before, clocks()])
    if module is not None:
        # Keep this particular forward's outputs and all saved tensor owners
        # live throughout the isolated render replay. Do not replay its backward.
        out = forward()
        command, = module._C4_LAUNCH_CACHE_FWD_RENDER_TILED256.values()
        torch.cuda.synchronize()
        events = []
        for _ in range(6):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            command.launch()
            b.record()
            events.append((a, b))
        torch.cuda.synchronize()
        result["render_ms"] = median(a.elapsed_time(b) for a, b in events)
        pre = out[0].grad_fn.forward_state.preprocess
        with execution_context(out[0].device):
            samples = [timed_stage(lambda: binning(pre, settings.image_height, settings.image_width))[1] for _ in range(5)]
        result["bin_host_ms"] = median(h for h, _ in samples)
        result["bin_event_ms"] = median(e for _, e in samples)
        del out
    return result


def test_cases(names):
    settings, cases = fixtures()
    if "high" in names or "high_small" in names:
        visible_depth = _make_inputs(300000, 404)["means3D"][:, 2].detach()
        for name, source_name in (("high", "mixed"), ("high_small", "small")):
            if name in names:
                source = next(c for c in cases if c.name == source_name)
                inputs = dict(source.inputs)
                means = inputs["means3D"].detach().clone()
                means[:, 2] = visible_depth
                inputs["means3D"] = means.requires_grad_()
                cases.append(Case(name, inputs, torch.arange(len(means), device=means.device), source.scale))
    return settings, [c for c in cases if c.name in names]


def main(args, folder):
    os.environ.pop("GSWARP_WARP_BACKEND", None)
    torch.set_num_threads(4)
    modules = {name: variant(folder, name) for name in dict.fromkeys(["base", *args.modes])
               if name not in ("cuda", "packed", "adaptive", "zero", "full", "both", "views", "current")}
    if "current" in args.modes:
        modules["current"] = render_ops
    for name in ("packed", "adaptive", "zero", "full", "both"):
        if name in args.modes:
            modules[name] = modules["base"]
    plan = rasterizer._plan()
    adaptive = adaptive_binning(folder) if "adaptive" in args.modes else None
    fills = {n: count_aware_binning(folder, n) for n in args.modes if n in ("zero", "full", "both")}
    views = view_reuse(folder, modules["base"]) if "views" in args.modes else None
    if views:
        modules["views"] = views[2]
        fills["views"] = views[1]
    def bin_fn(name):
        if name in fills:
            return fills[name]
        if name == "packed":
            return lambda pre, h, w: plan.stages.binning(pre, h, w, sort_mode="warp_radix")
        return adaptive if name == "adaptive" else plan.stages.binning

    def scope(stack, name):
        if name != "cuda":
            pre = views[0] if name == "views" else plan.stages.preprocess
            trial = replace(plan, stages=replace(plan.stages, preprocess=pre, binning=bin_fn(name)))
            stack.enter_context(patch.object(rasterizer, "_plan", lambda: trial))
            stack.enter_context(patch.object(backend_3dgs, "_render_tiles_warp", modules[name]._render_tiles_warp))
    settings, cases = test_cases(args.cases)
    assert len(cases) == len(args.cases)
    target = torch.rand((1, 3, 800, 800), device="cuda", generator=torch.Generator(device="cuda").manual_seed(41))
    clocks = clock_reader()
    report = dict(warp=wp.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  revision=BASE, steps=args.steps, blocks=args.blocks, inputs={}, checks={}, rows=[])
    jobs = {}
    for c in cases:
        gs = lambda c=c: rasterizer.rasterize_gaussians(**c.inputs, raster_settings=settings)
        packed_settings = settings._replace(binning_sort_mode="warp_radix")
        packed = lambda c=c: rasterizer.rasterize_gaussians(**c.inputs, raster_settings=packed_settings)
        native, digest = native_forward(args.cuda_package, c.inputs, settings)
        report["cuda_sha256"] = digest
        leaves = {k: v for k, v in c.inputs.items() if v.requires_grad}
        with patch.object(backend_3dgs, "_render_tiles_warp", modules["base"]._render_tiles_warp):
            ref_images, ref_grads = verify(gs, c.inputs, target)
            bins = gs()[0].grad_fn.forward_state.binning
            reference_order = [t.clone() for t in (bins.ranges, bins.point_list)]
            lengths = (bins.ranges[:, 1] - bins.ranges[:, 0])[:bins.grid_x * bins.grid_y]
            report["inputs"][c.name] = dict(particles=len(c.inputs["means3D"]), visible=len(c.active), pairs=bins.num_rendered,
                tiles=len(lengths), empty=int((lengths == 0).sum()), short=int(((lengths > 0) & (lengths <= 128)).sum()))
        for name, mod in modules.items():
            if name == "base":
                continue
            with ExitStack() as stack:
                scope(stack, name)
                images, gradients = verify(packed if name == "packed" else gs, c.inputs, target)
                trial_bins = gs()[0].grad_fn.forward_state.binning
                assert all(torch.equal(a, b) for a, b in zip(reference_order, (trial_bins.ranges, trial_bins.point_list)))
            errors = {}
            for field, a, b in zip(("rgb", "radii", "depth", "alpha", "last"), images, ref_images):
                errors[field] = dict(changed=int((a != b).sum()), max_abs=float((a - b).abs().max()))
                if field == "radii":
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            # Record threshold crossings in rejected candidates too. Integration
            # requires exact images and last-contributor indices on these fixtures.
            for a in (*images, *gradients):
                assert torch.isfinite(a).all()
            report["checks"][c.name + "/" + name] = dict(outputs=errors,
                grads_close=all(torch.allclose(a, b, rtol=2e-4, atol=5e-6) for a, b in zip(gradients, ref_grads)),
                gradient_rel_l1=max(float((a - b).abs().sum() / b.abs().sum().clamp_min(1e-30))
                                    for a, b in zip(gradients, ref_grads)))
        jobs[c.name] = (gs, packed, native, leaves)
    for block in range(args.blocks):
        gen = random.Random(840 + block // 2)
        order = list(jobs)
        gen.shuffle(order)
        if block % 2:
            order.reverse()
        for case in order:
            gs, packed, native, leaves = jobs[case]
            modes = list(args.modes)
            random.Random(719 + block // 2 + args.cases.index(case)).shuffle(modes)
            if block % 2:
                modes.reverse()
            for name in modes:
                mod = modules.get(name)
                with ExitStack() as stack:
                    scope(stack, name)
                    forward = native if mod is None else packed if name == "packed" else gs
                    row = measure(forward, leaves, target, mod, args.steps, clocks, bin_fn(name), settings)
                report["rows"].append(dict(case=case, mode=name, block=block, **row))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("block", block, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda-package", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["base", "current", "cuda"])
    p.add_argument("--cases", nargs="+", default=["small", "mixed", "wide"])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--blocks", type=int, default=6)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp_dir:
        main(args, Path(temp_dir))
