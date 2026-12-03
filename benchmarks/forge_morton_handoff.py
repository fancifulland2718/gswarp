"""Keep Morton encode and gather fixed while varying Vulkan/Torch buffer handoffs."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import platform
import statistics
import sys
import time
import uuid

import numpy as np
import torch
import taichi_forge as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gswarp._internal.backends.forge.morton import encode, gather
from gswarp._internal.backends.forge.runtime import launch


def data(n):
    idx = np.arange(n, dtype=np.int32) % 3617
    q = np.stack([(idx * p + k) % 1024 for k, p in enumerate([17, 131, 31])], axis=1)
    coords = (q.astype(np.float32) + 0.25) / 1023
    reference = sum(((q[:, a] >> bit) & 1) << (3 * bit + a)
                    for a in range(3) for bit in range(10))
    permutation = np.argsort(reference, kind="stable")
    return coords, reference, permutation


def measure(args):
    vk = args.arch == "vulkan"
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    n = 65536
    coords, ref, perm = data(n)
    stream = torch.cuda.Stream() if vk else torch.cuda.current_stream()
    props = torch.cuda.get_device_properties(stream.device)
    device_uuid = uuid.UUID(str(props.uuid)).hex
    with ExitStack() as owners:
        if vk:
            points, out = [ti.ndarray(ti.math.vec3, n) for _ in range(2)]
            points.from_numpy(coords)
            lo, hi = (ti.ndarray(ti.f32, 3) for _ in range(2))
            lo.fill(0)
            hi.fill(1)
            cb, ob = (owners.enter_context(ti.interop.TorchVulkanBuffer(d, n)) for d in (ti.i32, ti.i64))
            assert cb.device_uuid.hex() == ob.device_uuid.hex() == device_uuid
            codes, order = cb.ndarray, ob.ndarray
            order.from_numpy(perm)
            modes = ["base", "one", "two", "sort", "group", "group_sort"]
        else:
            points = torch.from_numpy(coords).cuda()
            out = torch.empty_like(points)
            lo, hi = torch.zeros(3, device="cuda"), torch.ones(3, device="cuda")
            codes = torch.empty(n, device="cuda", dtype=torch.int32)
            order = torch.from_numpy(perm).cuda()
            modes = ["base", "sort"]
        values = torch.empty(n, dtype=torch.int32, device="cuda")
        ti.sync()
        torch.cuda.synchronize()
        # Alternate the case order every sample, and discard six warm rounds.
        if args.trace:
            modes = [args.trace]
            if not vk:
                raise ValueError("Use Vulkan for the handoff trace")
        results = {mode: [] for mode in modes}
        for rep in range(37):
            if args.trace and rep == 6:
                torch.cuda.cudart().cudaProfilerStart()
            for mode in (modes[::-1] if (rep + args.reverse) % 2 else modes):
                if rep == 0 and mode in ("sort", "group_sort"):
                    # A no-op sort must fail the reference check. Zero is a valid gather index.
                    if vk:
                        order.fill(0)
                    else:
                        order.zero_()
                start = time.perf_counter_ns()
                launch(encode, points, lo, hi, codes)
                if vk:
                    if mode == "one":
                        with cb.torch_access(stream):
                            pass
                    elif mode in ("two", "sort"):
                        with cb.torch_access(stream) as c, ob.torch_access(stream) as o:
                            if mode == "sort":
                                torch.sort(c, stable=True, out=(values, o))
                    elif mode in ("group", "group_sort"):
                        with ti.interop.torch_access((cb, ob), stream) as (c, o):
                            if mode == "group_sort":
                                torch.sort(c, stable=True, out=(values, o))
                elif mode == "sort":
                    torch.sort(codes, stable=True, out=(values, order))
                launch(gather, points, order, out)
                queued = time.perf_counter_ns()
                if vk:
                    ti.sync()
                else:
                    torch.cuda.synchronize()
                finished = time.perf_counter_ns()
                if rep >= 6:
                    results[mode].append([(queued - start) / 1e6, (finished - queued) / 1e6,
                                          (finished - start) / 1e6])
                if args.trace and rep == 36:
                    torch.cuda.cudart().cudaProfilerStop()
                if rep == 0 or rep == 36:
                    arrays = (ti.interop.readback_batch([codes, order, out]).wait() if vk else
                              [x.cpu().numpy() for x in (codes, order, out)])
                    for v, expected in zip(arrays, (ref, perm, coords[perm]), strict=True):
                        np.testing.assert_array_equal(v, expected)
    return {
        "arch": args.arch, "device": props.name, "uuid": device_uuid, "points": n,
        "python": platform.python_version(), "torch": str(torch.__version__), "reverse": args.reverse,
        "modes": {mode: {"median_submit_wait_total_ms": [statistics.median(col) for col in zip(*times)],
                         "samples_ms": times} for mode, times in results.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("vulkan", "cuda"))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--trace", choices=("sort", "group_sort"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v["median_submit_wait_total_ms"] for k, v in result["modes"].items()})
