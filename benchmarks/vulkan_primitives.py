"""Compare stable Vulkan sort providers and inclusive scans on tile-binning data."""

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import taichi_forge as ti
import torch


def measure(count, tiles, provider, compiler, repeats):
    rng = np.random.default_rng(71 + count)
    host_keys = rng.integers(0, tiles, count, dtype=np.uint32)
    host_ids = rng.permutation(count).astype(np.uint32)
    order = host_keys.argsort(kind="stable")
    expected = host_keys[order], host_ids[order]
    keys = ti.ndarray(ti.u32, count)
    ids = ti.ndarray(ti.u32, count)
    start = time.perf_counter_ns()
    if provider == "native":
        plan = ti.algorithms.PreparedSortPlan(keys, ids)
    else:
        plan = ti.hardware.sort.VulkanParallelSortPlan(
            keys, ids, compiler_path=compiler, fuse_prefix=provider == "fidelityfx-fused"
        )
    with plan:
        ti.sync()
        setup = (time.perf_counter_ns() - start) / 1e6
        samples = []
        for iteration in range(3 + repeats):
            keys.from_numpy(host_keys)
            ids.from_numpy(host_ids)
            ti.sync()
            start = time.perf_counter_ns()
            plan.run()
            ti.sync()
            if iteration >= 3:
                samples.append((time.perf_counter_ns() - start) / 1e6)
            if iteration in (0, repeats + 2):
                np.testing.assert_array_equal(keys.to_numpy(), expected[0])
                np.testing.assert_array_equal(ids.to_numpy(), expected[1])
        row = {"prepare_ms": setup, "sort_median_ms": statistics.median(samples)}
        if provider != "native":
            stats = plan.statistics()
            row.update(
                {
                    key: stats[key]
                    for key in (
                        "workspace_bytes",
                        "dispatch_count",
                        "barrier_count",
                        "upstream_commit",
                        "compiler_version",
                        "source_sha256",
                        "prefix_strategy",
                    )
                }
            )
    return row


def measure_scan(program, count, repeats):
    from taichi_forge.algorithms._primitive_definitions import ScanDefinition

    rng = np.random.default_rng(count)
    source = rng.integers(0, 18, count, dtype=np.int32)
    source[0] = np.iinfo(np.int32).max  # The final offset must remain wide.
    expected = np.cumsum(source, dtype=np.int64)
    counts = torch.from_numpy(source)
    definition = ScanDefinition(count, ti.i64)
    native = program.vulkan_scan_available() and program.vulkan_scan_value_type_available(
        definition.value_type
    )
    row = {"count": count, "expected_tail": int(expected[-1]), "native_i64_available": native}
    timings = []
    for _ in range(3 + repeats):
        start = time.perf_counter_ns()
        ends = counts.cumsum(0, dtype=torch.int64)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    np.testing.assert_array_equal(ends.numpy(), expected)
    row["torch_host_ms"] = statistics.median(timings[3:])
    if native:
        storage = ti.ndarray(ti.i64, count)
        scan = ti.algorithms.PrefixSumExecutor(count)
        resident, staged = [], []
        for run in range(3 + repeats):
            before_upload = time.perf_counter_ns()
            storage.from_numpy(source.astype(np.int64))
            ti.sync()
            start = time.perf_counter_ns()
            scan.run(storage)
            ti.sync()
            stop = time.perf_counter_ns()
            actual = storage.to_numpy()
            end = time.perf_counter_ns()
            if run >= 3:
                resident.append((stop - start) / 1e6)
                staged.append((end - before_upload) / 1e6)
        np.testing.assert_array_equal(actual, expected)
        row.update(resident_ms=statistics.median(resident), staged_ms=statistics.median(staged))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, help="DXC with SPIR-V support for FidelityFX")
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    ti.init(arch=ti.vulkan, enable_fallback=False)
    torch.set_num_threads(4)
    program = ti.lang.impl.get_runtime().prog
    device = json.loads(program._vulkan_runtime_diagnostics()["device_json"])
    report = {
        "device": device,
        "TI_VISIBLE_DEVICE": os.getenv("TI_VISIBLE_DEVICE"),
        "python": platform.python_version(),
        "forge": list(ti.__version__),
        "repeats": args.repeats,
        "native_available": program.vulkan_radix_sort_available(),
        "cases": [],
        "scan": [measure_scan(program, n, args.repeats) for n in (4096, 16384)],
    }
    providers = ["native"] if report["native_available"] else []
    if args.compiler:
        providers.extend(("fidelityfx", "fidelityfx-fused"))
    if not providers:
        parser.error("Native radix unavailable. Supply --compiler to measure FidelityFX.")
    for count, tiles in ((13050, 64), (107293, 256), (262147, 1024)):
        for provider in providers:
            row = measure(count, tiles, provider, args.compiler, args.repeats)
            report["cases"].append({"count": count, "tiles": tiles, "provider": provider, **row})
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
