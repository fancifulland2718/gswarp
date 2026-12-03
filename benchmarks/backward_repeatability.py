"""Compare repeatability, cost and accuracy of RGB backward on a fixed public rasterization."""

import argparse
import json
from itertools import permutations
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import warp as wp

from binning_readback import native_forward
from warp_versions import raster_inputs, rasterizer


def paired_backward(inputs, settings, args, gradient):
    """Rotate order to compare paths across the same GPU clock/thermal history."""
    cuda, binary_hash = native_forward(args.cuda_package_root, inputs, settings)
    os.environ["GSWARP_WARP_BACKEND"] = "advanced"

    def warp_forward(mode):
        return rasterizer.rasterize_gaussians(
            **inputs, raster_settings=settings._replace(backward_mode=mode)
        )

    calls = {"cuda": cuda, "manual": lambda: warp_forward("manual"),
             "deterministic": lambda: warp_forward("deterministic")}
    leaves = {key: value for key, value in inputs.items() if value.requires_grad}
    blocks = []
    saved = {}
    references = {}
    for order in permutations(calls):
        for mode in order:
            times = []
            for i in range(args.warmups + args.repeats):
                output = calls[mode]()
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                before = perf_counter()
                grads = torch.autograd.grad(output[0], tuple(leaves.values()), gradient)
                host_ms = (perf_counter() - before) * 1000
                end.record()
                end.synchronize()
                if i >= args.warmups:
                    times.append((host_ms, start.elapsed_time(end)))
            # Inspect one result per block, outside the timed interval.
            current = {key: value.cpu() for key, value in zip(leaves, grads)}
            if mode == "deterministic" and mode in saved:
                for key in leaves:
                    if not torch.equal(current[key].view(torch.int32), saved[mode][key].view(torch.int32)):
                        raise RuntimeError(f"gradient changed between blocks: {key}")
            saved[mode] = current
            references[mode] = output[0].grad_fn.num_rendered
            blocks.append(dict(order=list(order), mode=mode, host_ms=median(x[0] for x in times),
                               event_ms=median(x[1] for x in times)))
    error = {}
    for mode in ("cuda", "manual"):
        reference = saved[mode]
        error[mode] = {}
        for key, value in saved["deterministic"].items():
            if not torch.isfinite(value).all() or not torch.isfinite(reference[key]).all():
                raise ValueError(f"nonfinite gradient {key}")
            diff = (reference[key] - value).abs()
            denom = reference[key].abs().double().sum().clamp_min(1e-30)
            error[mode][key] = dict(max_abs=diff.max().item(), rel_l1=(diff.double().sum()/denom).item())
    return dict(points=args.points, scale=args.scale, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, warp=wp.__version__, cuda_binary_sha256=binary_hash,
                warmups=args.warmups, repeats=args.repeats, pairs=references, blocks=blocks,
                deterministic_gradient_error=error)


def run(args):
    inputs, settings = raster_inputs()
    inputs = {k: v[:args.points].detach().requires_grad_(v.requires_grad) if v.numel() else v
              for k, v in inputs.items()}
    with torch.no_grad():
        inputs["scales"].mul_(args.scale)
    seed = torch.Generator(device="cuda:0").manual_seed(908)
    grad = torch.randn((3, 800, 800), generator=seed, device="cuda:0") / (800 * 800)
    if args.mode == "paired":
        result = paired_backward(inputs, settings, args, grad)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        return
    if args.mode == "cuda":
        forward, _ = native_forward(args.cuda_package_root, inputs, settings)
    else:
        os.environ["GSWARP_WARP_BACKEND"] = "advanced"
        settings = settings._replace(backward_mode=args.mode)

        def forward():
            return rasterizer.rasterize_gaussians(**inputs, raster_settings=settings)

    leaves = {k: x for k, x in inputs.items() if x.requires_grad}
    saved = {}
    changed = {k: 0 for k in leaves}
    samples = []
    for i in range(args.warmups + args.repeats):
        out = forward()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start.record()
        before = perf_counter()
        values = torch.autograd.grad(out[0], tuple(leaves.values()), grad)
        host_ms = (perf_counter() - before) * 1000
        end.record()
        end.synchronize()
        if i >= args.warmups:
            samples.append((host_ms, start.elapsed_time(end), torch.cuda.max_memory_allocated() - base))
            current = {k: x.cpu() for k, x in zip(leaves, values)}
            for k, x in current.items():
                if not torch.isfinite(x).all():
                    raise ValueError(f"nonfinite gradient {k}")
                if saved:
                    changes = (saved[k].view(torch.int32) != x.view(torch.int32)).sum().item()
                    changed[k] = max(changed[k], changes)
            if not saved:
                saved = current
        del values
    result = dict(mode=args.mode, points=args.points, scale=args.scale, pairs=out[0].grad_fn.num_rendered,
                  warmups=args.warmups, repeats=args.repeats, warp=wp.__version__, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), differing_fp32_words=changed,
                  backward_host_ms=median(row[0] for row in samples), backward_event_ms=median(row[1] for row in samples),
                  peak_extra_torch_bytes=max(row[2] for row in samples))
    if args.mode != "cuda":
        result["warp_pool_high_bytes"] = wp.get_mempool_used_mem_high("cuda:0")
    if args.save:
        torch.save(saved, args.save)
    if args.reference:
        ref = torch.load(args.reference, weights_only=True)
        result["max_abs"] = {k: (ref[k]-x).abs().max().item() for k,x in saved.items()}
        result["rel_l1"] = {k: (ref[k]-x).abs().double().sum().item()/max(ref[k].abs().double().sum().item(),1e-30)
                            for k,x in saved.items()}
    if args.mode == "deterministic" and any(changed.values()):
        raise RuntimeError(f"gradients changed: {changed}")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["cuda", "manual", "deterministic", "paired"], required=True)
    p.add_argument("--cuda-package-root", type=Path)
    p.add_argument("--points", type=int, default=300000)
    p.add_argument("--scale", type=float, default=5)
    p.add_argument("--warmups", type=int, default=4)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save", type=Path)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    if not 0 < args.points <= 300000 or args.warmups < 1 or args.repeats < 2:
        p.error("use 1..300000 points, at least one warmup and two measured calls")
    if args.mode in ("cuda", "paired") and not args.cuda_package_root:
        p.error("set --cuda-package-root to the parent of the compiled Graphdeco package")
    torch.set_num_threads(4)
    run(args)
