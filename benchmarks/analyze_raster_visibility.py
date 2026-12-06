"""Attribute Nsight activities to the host phase which submitted them."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median

from analyze_binning_readback import union_duration


def forward_host_times(outer, children, item):
    """Exclusive wall time on the forward caller thread; includes any waiting."""
    stages = [(m["start"], m["end"], m["text"][7:]) for m in children]
    if item is not None:
        stages.append((item["start"], item["end"], "count_read"))
    bounds = sorted({outer["start"], outer["end"]} | {t for a, b, _ in stages for t in (a, b)})
    totals = Counter()
    for a, b in zip(bounds, bounds[1:]):
        covering = [m for m in stages if m[0] <= a and b <= m[1]]
        label = max(covering)[2] if covering else "outer"
        totals[label] += (b - a) / 1e6
    return totals


def pipeline_totals(ranges, activities):
    """Sum single-stream activity over a contiguous sequence of warmed frames."""
    jobs = defaultdict(lambda: defaultdict(dict))
    marker_indices = defaultdict(list)
    for i, marker in enumerate(ranges):
        _, case, engine, iteration, phase = marker["text"].split("/")
        key = f"{case}/{engine}"
        jobs[key][int(iteration)][phase] = activities[i]
        marker_indices[key].append(i)
    results = {}
    for key, frames in jobs.items():
        indices = marker_indices[key]
        if indices[-1] - indices[0] + 1 != len(indices):
            raise ValueError(f"Interleaved workloads in {key}; measure one contiguous stream span per workload")
        stages = defaultdict(list)
        kernels = defaultdict(list)
        spans = []
        kept = sorted(frames)[1:]  # Same workload-switch warm-up as the phase report.
        for index in kept:
            if set(frames[index]) != {"forward", "loss", "backward"}:
                raise ValueError(f"Incomplete photometric step in {key}, frame {index}")
            for phase, ops in frames[index].items():
                for start, end, stage, name in ops:
                    group = "radix" if stage.startswith("radix_") else stage
                    stages[f"{phase}/{group}"].append(end - start)
                    kernels[f"{phase}/{name}"].append(end - start)
                    spans.append((start, end))
        spans.sort()
        assert spans and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        busy = sum(b - a for a, b in spans)
        elapsed = spans[-1][1] - spans[0][0]
        def counts(group):
            return {k: {"calls": len(v), "total_ms": sum(v) / 1e6} for k, v in sorted(group.items())}

        results[key] = dict(frames=len(kept), activities=len(spans), stream_span_ms=elapsed / 1e6,
                            busy_ms=busy / 1e6, gap_ms=(elapsed - busy) / 1e6,
                            stages=counts(stages), activity_names=counts(kernels))
    return results


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    api = {r["correlationId"]: r for r in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    ranges = list(db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS "
                             "WHERE text LIKE 'visibility/%' ORDER BY start"))
    assert ranges and all(a["end"] <= b["start"] for a, b in zip(ranges, ranges[1:]))
    starts = [r["start"] for r in ranges]
    items = {bisect_right(starts, m["start"]) - 1: m for m in db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text = 'rb_item'")}
    # Autograd submits some work from a worker thread. Outer phases are
    # process-wide and disjoint. Nested stage markers are thread-local.
    children = defaultdict(list)
    for m in db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'vstage/%' ORDER BY start"):
        at = bisect_right(starts, m["start"]) - 1
        assert at >= 0 and m["end"] <= ranges[at]["end"]
        children[at, m["globalTid"]].append(m)
    activities = defaultdict(list)
    count_reads = defaultdict(list)
    intervals = []
    sync_calls = defaultdict(list)
    for call in api.values():
        if names[call["nameId"]].startswith("cudaStreamSynchronize_"):
            at = bisect_right(starts, call["start"]) - 1
            if at >= 0 and call["end"] <= ranges[at]["end"]:
                sync_calls[at].append(call)
    unmatched = Counter()
    streams = set()
    for suffix in ("KERNEL", "MEMCPY", "MEMSET"):
        for r in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_" + suffix):
            streams.add((r["globalPid"], r["contextId"], r["deviceId"], r["streamId"]))
            host = api.get(r["correlationId"])
            if host is None:
                unmatched["no_api"] += 1
                continue
            at = bisect_right(starts, host["start"]) - 1
            if at < 0 or host["start"] >= ranges[at]["end"]:
                unmatched["outside_phase"] += 1
                continue
            matches = [m for m in children[at, host["globalTid"]] if m["start"] <= host["start"] < m["end"]]
            stage = max(matches, key=lambda m: m["start"])["text"][7:] if matches else "outside_warp_stages"
            if suffix == "KERNEL":
                name = names[r["shortName"]]
            elif suffix == "MEMCPY":
                name = "memcpy_kind_" + str(r["copyKind"])
            else:
                name = "memset"
            activities[at].append((r["start"], r["end"], stage, name))
            intervals.append((r["start"], r["end"], at))
            if suffix == "MEMCPY" and r["copyKind"] == 2 and r["bytes"] in (4, 8):
                count_reads[at].append((r, host))
    db.close()
    assert len(streams) == 1, f"single-stream measurement required, saw {streams}"
    intervals.sort()
    ends = [end for _, end, _ in intervals]
    assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))

    def intersect(low, high):
        for index in range(bisect_right(ends, low), len(intervals)):
            start, end, phase_index = intervals[index]
            if start >= high:
                break
            yield start, end, phase_index

    summaries = defaultdict(list)
    for i, marker in enumerate(ranges):
        _, case, engine, iteration, phase = marker["text"].split("/")
        ops = sorted(activities[i])
        assert ops and all(a[1] <= b[0] for a, b in zip(ops, ops[1:])), marker["text"]
        by_stage, by_name = Counter(), Counter()
        for start, end, stage, name in ops:
            by_stage[stage] += (end-start) / 1e6
            by_name[name] += (end-start) / 1e6
        busy = sum(by_stage.values())
        span = (ops[-1][1] - ops[0][0]) / 1e6
        row = dict(iteration=int(iteration), events=len(ops), busy_ms=busy, internal_gap_ms=span-busy,
                   host_ms=(marker["end"]-marker["start"])/1e6, stage_ms=by_stage, name_ms=by_name)
        if phase == "forward" and engine != "cuda":
            row["forward_host_stage_ms"] = forward_host_times(marker, children[i, marker["globalTid"]], items.get(i))
        if phase == "forward" and (i in items or engine == "cuda"):
            host_range = items.get(i)
            candidates = [(copy, call) for copy, call in count_reads[i] if host_range is None
                          or host_range["start"] <= call["start"] < host_range["end"]]
            assert len(candidates) == 1, marker["text"]
            copy, call = candidates[0]
            if host_range is None:
                assert names[call["nameId"]].startswith("cudaMemcpy_v"), names[call["nameId"]]
                host_range = call
            low, high = host_range["start"], host_range["end"]
            duplicate, = [t for t, _, _, name in ops if "duplicate" in name.lower()]
            tail = copy["end"]
            prior = ((a, b) for a, b, j in intersect(low, high) if j < i)
            between = ((a, b) for a, b, _ in intersect(tail, duplicate))
            row["count_read_ms"] = dict(host=(high-low)/1e6,
                previous_phases_on_stream=union_duration(prior, low, high)/1e6,
                post_copy_gap=(duplicate-tail-union_duration(between, tail, duplicate))/1e6)
            if engine == "prefilter":
                # Dynamic nonzero() first copies its result count and waits,
                # before the public raster call begins its preprocessing.
                preprocessing = min(m["start"] for m in children[i, marker["globalTid"]]
                                    if m["text"] == "vstage/preprocess")
                extra_copy, = [call for _, call in count_reads[i] if call["end"] < preprocessing]
                sync, = [call for call in sync_calls[i] if extra_copy["end"] <= call["start"] < preprocessing]
                row["count_read_ms"]["prefilter_stream_sync"] = (sync["end"] - sync["start"]) / 1e6
        summaries[f"{case}/{engine}/{phase}"].append(row)
    result = {}
    pipelines = pipeline_totals(ranges, activities)
    for key, rows in summaries.items():
        rows = rows[1:]  # Drop first step after each workload switch.
        assert rows
        result[key] = {f: median(x[f] for x in rows) for f in ("events", "busy_ms", "internal_gap_ms", "host_ms")}
        result[key]["steps"] = len(rows)
        for f in ("stage_ms", "name_ms", "count_read_ms", "forward_host_stage_ms"):
            if f not in rows[0]:
                continue
            group_names = set.union(*(set(x[f]) for x in rows))
            result[key][f] = {name: median(x[f].get(name, 0) for x in rows) for name in sorted(group_names)}
        if "count_read_ms" in rows[0]:
            job, _ = key.rsplit("/", 1)
            pipelines[job]["count_read_total_ms"] = {
                name: sum(row["count_read_ms"][name] for row in rows) for name in rows[0]["count_read_ms"]
            }
    return dict(streams=sorted(streams), unmatched=dict(unmatched), phases=result, pipeline_totals=pipelines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(analyze(args.database), indent=2) + "\n")
