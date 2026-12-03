"""Run in the disposable checkout produced by prepare.py, with its dependencies on PYTHONPATH."""

import argparse
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkout", type=Path, required=True)
p.add_argument("--cuda-package", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument(
    "--cases", nargs="+", default=["65536-low-5", "300000-low-5", "300000-high-5"]
)
p.add_argument(
    "--modes",
    nargs="+",
    default=["base", "direct", "cull", "both", "direct_empty", "both_empty", "cuda"],
)
p.add_argument("--rounds", type=int, default=7)
p.add_argument("--repeats", type=int, default=6)
p.add_argument("--warmups", type=int, default=3)
p.add_argument("--resume", action="store_true")
p.add_argument(
    "--interleave", action="store_true", help="alternate workload after each rotation"
)
args = p.parse_args()
root = args.checkout.resolve()
sys.path[:0] = [str(root), str(root / "benchmarks")]
from warp_versions import raster_inputs, rasterizer, torch, wp
from rasterizer_microbench import _make_inputs
from binning_readback import native_forward
from gswarp._stream import execution_context
from gswarp._internal.backends.warp import backward_ops as bo, preprocess_ops as po

assert Path(bo.__file__).resolve().is_relative_to(root)
torch.set_num_threads(4)
median = statistics.median


def clock_reader():
    """Optional SM/memory clocks in MHz. Sample outside timed intervals."""
    import ctypes

    try:
        lib = ctypes.CDLL(
            "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
        )
        handle = ctypes.c_void_p()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(
            0, ctypes.byref(handle)
        ):
            return lambda: None
    except (OSError, AttributeError):
        return lambda: None

    def read():
        values = []
        for clock in (1, 2):
            val = ctypes.c_uint()
            ret = lib.nvmlDeviceGetClockInfo(handle, clock, ctypes.byref(val))
            values.append(val.value if ret == 0 else None)
        return values

    return read


clocks = clock_reader()
original_render = bo._backward_render_tiles_warp32_kernel


def switch(mode):
    # Reset only the two typed launch caches. Warm each variant before timing.
    bo._C4_LAUNCH_CACHE_SH_V3.clear()
    po._C4_LAUNCH_CACHE_FWD_SH.clear()
    bo.TRIAL_DIRECT = mode in (
        "direct",
        "both",
        "direct_empty",
        "both_empty",
        "bwd_only",
    )
    po.TRIAL_CULL = mode in ("cull", "both", "both_empty")
    bo.TRIAL_CULL = po.TRIAL_CULL or mode == "bwd_only"
    bo.TRIAL_EMPTY = mode.endswith("_empty")
    name = "direct" if mode == "direct_empty" else mode
    if mode == "bwd_only":
        name = "both"
    if "map4x8" in args.modes:
        mapping = import_module(bo.__package__ + ".trial_mapping").map4x8
        bo._backward_render_tiles_warp32_kernel = (
            mapping if mode == "map4x8" else original_render
        )
        bo._C4_LAUNCH_CACHE_RENDER_BWD.clear()
        if mode == "map4x8":
            name = "base"
    bo.TRIAL_KERNEL = (
        bo._backward_rgb_from_sh_v3_warp_kernel
        if name in ("base", "cuda")
        else getattr(import_module(bo.__package__ + ".trial_" + name), "trial_" + name)
    )


def elapsed(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    t = perf_counter()
    value = fn()
    host = (perf_counter() - t) * 1000
    b.record()
    b.synchronize()
    return value, (host, a.elapsed_time(b))


def accuracy(value, ref):
    a, b = value.detach(), ref.detach()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = (a - b).abs()
    return {
        "max_abs": diff.max().item() if diff.numel() else 0,
        "rel_l1": (
            diff.double().sum() / b.abs().double().sum().clamp_min(1e-30)
        ).item(),
    }


def case(identifier):
    number, visibility, scale = identifier.split("-")
    n = int(number)
    inp, opts = raster_inputs()
    if visibility == "high":
        with torch.no_grad():
            inp["means3D"][:, 2].copy_(_make_inputs(300000, 404)["means3D"][:, 2])
    inp = {
        k: v[:n].detach().requires_grad_(v.requires_grad) if v.numel() else v
        for k, v in inp.items()
    }
    with torch.no_grad():
        inp["scales"].mul_(float(scale))
    cuda, digest = native_forward(args.cuda_package, inp, opts)
    forward = lambda: rasterizer.rasterize_gaussians(**inp, raster_settings=opts)
    leaves = {k: v for k, v in inp.items() if v.requires_grad}
    cot = (
        torch.randn(
            (3, 800, 800),
            generator=torch.Generator(device="cuda").manual_seed(908),
            device="cuda",
        )
        / 640000
    )
    backward = lambda out: torch.autograd.grad(out[0], tuple(leaves.values()), cot)
    stored = {}

    def capture(tag, fn):
        def run(*a, **kw):
            stored[tag] = (fn, a, kw)
            return fn(*a, **kw)

        return run

    switch("base")
    with ExitStack() as stack:
        stages = [
            (bo, "_backward_rgb_from_sh_warp", "sh_bwd"),
            (po, "_compute_rgb_from_sh_warp", "sh_fwd"),
        ]
        if "map4x8" in args.modes:
            stages.append((bo, "_backward_render_tiles_warp", "render_bwd"))
        for module, name, tag in stages:
            stack.enter_context(
                patch.object(module, name, capture(tag, getattr(module, name)))
            )
        out = forward()
        refs = dict(zip(leaves, backward(out)))
    torch.cuda.synchronize()
    refout = [out[0].detach().cpu(), out[1].cpu(), *[x.detach().cpu() for x in out[2]]]
    refs = {k: v.cpu() for k, v in refs.items()}
    pairs = out[0].grad_fn.num_rendered
    del out

    # Fixed RGB cotangent to the SH stage eliminates render atomic variation here.
    def local(tag):
        fn, a, kw = stored[tag]
        with execution_context(inp["means3D"].device):
            return fn(*a, **kw)

    refsh = [x.cpu() for x in local("sh_bwd")]
    stats = {
        "points": n,
        "visible": int((refout[1] > 0).sum()),
        "pairs": pairs,
        "binary": digest,
        "correctness": {},
        "blocks": [],
    }
    for mode in dict.fromkeys(["base", *args.modes]):
        switch(mode)
        fn = cuda if mode == "cuda" else forward
        out = fn()
        grads = backward(out)
        errors = {k: accuracy(v.cpu(), refs[k]) for k, v in zip(leaves, grads)}
        rgb = accuracy(out[0].cpu(), refout[0])
        radii = out[1].cpu()
        radii_diff = dict(
            count=(radii != refout[1]).sum().item(),
            visible_disagreements=((radii > 0) != (refout[1] > 0)).sum().item(),
            max_abs=(radii - refout[1]).abs().max().item(),
        )
        if mode != "cuda":
            assert radii_diff["count"] == 0
            for act, expected in zip([out[0], out[1], *out[2]], refout):
                assert torch.equal(act.detach().cpu(), expected)
            torch.cuda.synchronize()
            mem = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            local_result = local("sh_bwd")
            torch.cuda.synchronize()
            stage_peak = torch.cuda.max_memory_allocated() - mem
            local_errors = [accuracy(x.cpu(), y) for x, y in zip(local_result, refsh)]
            del local_result
            assert all(x["max_abs"] == 0.0 for x in local_errors), (mode, local_errors)
            assert max(v["rel_l1"] for v in errors.values()) < 2.0e-4, (mode, errors)
        else:
            local_errors = None
            stage_peak = None
        stats["correctness"][mode] = dict(
            public_gradients=errors,
            rgb=rgb,
            radii_diff=radii_diff,
            local_sh_bwd_peak_bytes=stage_peak,
            fixed_sh_gradients=local_errors,
            pairs=out[0].grad_fn.num_rendered,
        )
        del out, grads
    modes = args.modes
    # Cyclic balanced positions with alternating offsets (Williams order).
    order = [0] + [
        i // 2 + 1 if i % 2 == 0 else len(modes) - 1 - i // 2
        for i in range(len(modes) - 1)
    ]
    for rotation in range(args.rounds):
        for idx in order:
            mode = modes[(idx + rotation) % len(modes)]
            switch(mode)
            fn = cuda if mode == "cuda" else forward

            def step():
                out = fn()
                return backward(out)

            for _ in range(args.warmups):
                step()
            torch.cuda.synchronize()
            step()
            torch.cuda.synchronize()
            clock_before = clocks()
            start = perf_counter()
            for _ in range(args.repeats):
                step()
            torch.cuda.synchronize()
            step_ms = (perf_counter() - start) * 1000 / args.repeats
            clock_after = clocks()
            times = {"fwd": [], "bwd": []}
            for _ in range(args.repeats):
                out, t = elapsed(fn)
                times["fwd"].append(t)
                grads, t = elapsed(lambda output=out: backward(output))
                times["bwd"].append(t)
                del out, grads
            if mode != "cuda":
                for tag in (
                    ["render_bwd"] if "map4x8" in args.modes else ["sh_fwd", "sh_bwd"]
                ):
                    local(tag)
                    torch.cuda.synchronize()
                    times[tag] = [
                        elapsed(lambda: local(tag))[1] for _ in range(args.repeats)
                    ]
            block = {
                k: {
                    "host_ms": median(t[0] for t in v),
                    "event_ms": median(t[1] for t in v),
                }
                for k, v in times.items()
            }
            stats["blocks"].append(
                dict(
                    round=rotation,
                    mode=mode,
                    step_ms=step_ms,
                    clock_sm_mem_mhz=[clock_before, clock_after],
                    **block,
                )
            )
        print(identifier, rotation, flush=True)
        record["cases"][identifier] = stats
        args.output.write_text(json.dumps(record, indent=2), encoding="utf8")
        yield


record = {
    "warp": wp.__version__,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(),
    "repeats": args.repeats,
    "warmups": args.warmups,
    "modes": args.modes,
    "cases": {},
}
if args.resume:
    old = json.loads(args.output.read_text(encoding="utf8"))
    assert all(old[k] == v for k, v in record.items() if k != "cases")
    record = old
runners = []
for key in args.cases:
    if args.resume and len(
        record["cases"].get(key, {}).get("blocks", [])
    ) == args.rounds * len(args.modes):
        continue
    if args.interleave:
        runners.append(case(key))
    else:
        for _ in case(key):
            pass
for rotation in range(args.rounds):
    for runner in runners if rotation % 2 == 0 else reversed(runners):
        next(runner)
args.output.write_text(json.dumps(record, indent=2), encoding="utf8")
