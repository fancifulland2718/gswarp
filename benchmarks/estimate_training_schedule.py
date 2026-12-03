"""Estimate a fixed 3DGS schedule from stratified wall-time samples and paired ordinary steps."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean


PHASES = (
    (1, 599, 0),
    (600, 999, 0),
    (1000, 1999, 1),
    (2000, 2999, 2),
    (3000, 5999, 3),
    (6000, 9999, 3),
    (10000, 14999, 3),
    (15000, 21999, 3),
    (22000, 30000, 3),
)


def previous_update(step):
    # The scalar timestamp follows backward and precedes the update AT that step.
    prev = step - 1
    if 500 < prev < 15000 and prev % 100 == 0:
        return "density_reset" if prev % 3000 == 0 else "density"
    return "ordinary"


def read_archive(folder):
    def read(name):
        with (folder / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    scalars = read("benchmark_training_scalars.csv")
    memory = read("benchmark_gpu_memory.csv")
    if [int(r["iteration"]) for r in scalars] != list(range(1, 30001)):
        raise ValueError("Expected one ordered scalar timestamp for each of the 30000 steps")
    stamps = [float(r["wall_time"]) for r in scalars]
    # Costs in seconds. The first interval includes initialization and the first step.
    begin = float(memory[0]["wall_time"])
    end = float(memory[-1]["wall_time"])
    if not begin <= stamps[0] < stamps[-1] <= end or any(a > b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Nonmonotonic or incomplete wall-clock records")
    return dict(
        wall={i: b - a for i, (a, b) in enumerate(zip(stamps, stamps[1:]), 2)},
        prefix=stamps[0] - begin,
        suffix=end - stamps[-1],
        actual=end - begin,
        points=[int(float(r["total_points"])) for r in scalars],
        gpu=memory[0]["gpu_name"],
    )


def stratify(archive, seed=351):
    wall = archive["wall"]
    rng = random.Random(seed)
    phases = []
    for lo, hi, degree in PHASES:
        strata = defaultdict(list)
        for i in range(max(2, lo), hi + 1):
            strata[(i - 1) // 500].append(i)
        normal = extra = 0.0
        sampled = []
        late_rates = []
        events = defaultdict(list)
        for indices in strata.values():
            ordinary = [i for i in indices if previous_update(i) == "ordinary"]
            selected = sorted(rng.sample(ordinary, min(12, len(ordinary))))
            sampled.extend((i, wall[i]) for i in selected)
            avg = mean(wall[i] for i in selected)
            normal += len(indices) * avg
            late_rates.append(avg)
            for i in indices:
                kind = previous_update(i)
                if kind != "ordinary":
                    extra += wall[i] - avg
                    events[kind].append((i, wall[i]))
        phases.append(
            dict(
                lo=lo,
                hi=hi,
                degree=degree,
                steps=hi - max(2, lo) + 1,
                points=round(sum(archive["points"][lo - 1 : hi]) / (hi - lo + 1)),
                regular_seconds=normal,
                event_premium_seconds=extra,
                events=dict(events),
                sampled=sampled,
                window_mean_s=late_rates,
            )
        )
    return phases


def rates(report):
    if not report.get("ordinary_steps"):
        raise ValueError("Provide paired benchmarks including optimizer and density statistics")
    groups = defaultdict(lambda: defaultdict(dict))
    for row in report["rows"]:
        group = groups[row["lo"]][row["mode"]]
        key = (row["view"], row["block"])
        if key in group or row["wall_ms"] <= 0:
            raise ValueError("Duplicate or invalid step")
        group[key] = row["wall_ms"] / 1000
    result = {}
    for lo, group in groups.items():
        gs, cu = group["gswarp"], group["cuda"]
        if gs.keys() != cu.keys() or not gs:
            raise ValueError("Unmatched paired measurements")
        if "block_count" in report and len(gs) != report["block_count"] * len(report["views"]):
            raise ValueError("Incomplete camera blocks in phase measurements")
        result[lo] = dict(
            gswarp=mean(gs.values()), cuda=mean(cu.values()), ratio=sum(gs.values()) / sum(cu.values())
        )
    if report.get("consecutive"):
        blocks = defaultdict(lambda: defaultdict(dict))
        for b in report["queued_blocks"]:
            key = (b["block"], tuple(b["order"]))
            if b["steps"] != len(report["views"]) or sorted(key[1]) != list(range(b["steps"])):
                raise ValueError("Incomplete consecutive camera block")
            times = blocks[b["lo"]][b["mode"]]
            if key in times or b["wall_ms"] <= 0:
                raise ValueError("Duplicate or invalid consecutive timing")
            times[key] = b["wall_ms"] / (1000 * b["steps"])
        if blocks.keys() != result.keys():
            raise ValueError("Missing consecutive phase measurements")
        for lo, matched in blocks.items():
            gs, cu = matched["gswarp"], matched["cuda"]
            if gs.keys() != cu.keys() or len(gs) != report["block_count"]:
                raise ValueError("Unmatched consecutive camera sequences")
            result[lo] = dict(
                gswarp=mean(gs.values()), cuda=mean(cu.values()), ratio=sum(gs.values()) / sum(cu.values())
            )
    return result


def queued_tail_rates(paths):
    """Pair contiguous blocks from processes owning only one backend's workspaces."""
    lo, _, degree = PHASES[-1]
    paired = defaultdict(dict)
    for path in paths:
        report = json.loads(path.read_text())
        modes = {r["mode"] for r in report["rows"]}
        blocks = report["queued_blocks"]
        if len(modes) != 1 or not report["ordinary_steps"] or len(blocks) != report["block_count"]:
            raise ValueError(f"Incomplete single-engine ordinary-step run in {path}")
        mode = modes.pop()
        if mode not in ("cuda", "gswarp") or any(r["degree"] != degree for r in report["rows"]):
            raise ValueError(f"Unexpected engine or SH degree in {path}")
        for b in blocks:
            key = (report["seed"], b["block"], tuple(report["views"][i] for i in b["order"]))
            if b["lo"] != lo or b["mode"] != mode or mode in paired[key]:
                raise ValueError(f"Duplicate or mismatched tail block in {path}")
            if b["steps"] != len(key[2]) or b["steps"] <= 0 or b["wall_ms"] <= 0:
                raise ValueError(f"Invalid contiguous timing in {path}")
            paired[key][mode] = b["wall_ms"] / 1000
    if not paired or any(set(times) != {"cuda", "gswarp"} for times in paired.values()):
        raise ValueError("The two engines must cover the same tail camera sequences")
    steps = sum(len(k[2]) for k in paired)
    rate = {m: sum(b[m] for b in paired.values()) / steps for m in ("cuda", "gswarp")}
    return {lo: dict(**rate, ratio=rate["gswarp"] / rate["cuda"])}


def projection(archive, phases, paired=None, mode="normalized"):
    fixed = archive["prefix"] + archive["suffix"]
    contributions = []
    for p in phases:
        if mode == "normalized":
            ratio = paired[p["lo"]]["ratio"] if paired else 1.0
            ordinary = p["regular_seconds"] * ratio
        else:
            ordinary = paired[p["lo"]][mode] * p["steps"]
        contributions.append(ordinary + p["event_premium_seconds"])
    thirty = fixed + sum(contributions)
    # Move final evaluation/save to the requested horizon; constant topology beyond 15K.
    tail_rate = contributions[-1] / phases[-1]["steps"]
    return dict(
        minutes_30k=thirty / 60,
        minutes_50k=(thirty + 20000 * tail_rate) / 60,
        phase_seconds=contributions,
        tail_ms=1000 * tail_rate,
    )


def run(args):
    result = {}
    archives = {}
    for name, folder in (("cuda", args.cuda_archive), ("historical_warp", args.warp_archive)):
        a = read_archive(folder)
        p = stratify(a)
        row = dict(
            gpu=a["gpu"],
            prefix_s=a["prefix"],
            suffix_s=a["suffix"],
            actual_minutes=a["actual"] / 60,
            phases=p,
            sample_check=projection(a, p),
            scalar_sha256=hashlib.sha256(
                (folder / "benchmark_training_scalars.csv").read_bytes()
            ).hexdigest(),
        )
        row["largest_interval"] = max(a["wall"].items(), key=lambda entry: entry[1])
        row["actual_phase_seconds"] = [
            sum(a["wall"][i] for i in range(max(2, lo), hi + 1)) for lo, hi, _ in PHASES
        ]
        estimates = sorted(projection(a, stratify(a, i))["minutes_30k"] for i in range(100))
        row["seed_30k_minutes_p05_p95"] = [estimates[4], estimates[94]]
        archives[name] = row
        if name == "cuda":
            native, phases = a, p
    result["archive"] = archives
    results = result["projections"] = {}
    primary = rates(json.loads(args.primary.read_text()))
    if set(primary) != {p[0] for p in PHASES}:
        raise ValueError("Missing primary phase samples")
    variants = {
        path.stem: rates(json.loads(path.read_text())) for path in [args.primary, *args.alternatives]
    }
    if args.tail_processes:
        variants["independent_tail"] = queued_tail_rates(args.tail_processes)
    for name, sampled in variants.items():
        combined = {**primary, **sampled}
        results[name] = dict(
            measured_phase_starts=sorted(sampled),
            rates=combined,
            calibrated=projection(native, phases, combined),
            fresh_warp=projection(native, phases, combined, "gswarp"),
            fresh_cuda=projection(native, phases, combined, "cuda"),
        )
        # Vary the steady-state rate using 1000-step windows from the last 8000 updates.
        tail_ratio = combined[PHASES[-1][0]]["ratio"]
        result_30k = results[name]["calibrated"]["minutes_30k"]
        tail_windows = [
            mean(native["wall"][i] for i in range(start, start + 1000))
            for start in range(22001, 30001, 1000)
        ]
        results[name]["window_50k_minutes"] = [
            result_30k + 20000 * sec * tail_ratio / 60 for sec in tail_windows
        ]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cuda-archive", "warp-archive", "primary", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--alternatives", nargs="*", type=Path, default=[])
    p.add_argument(
        "--tail-processes", nargs="+", type=Path, help="Matched single-backend final-phase runs."
    )
    run(p.parse_args())
