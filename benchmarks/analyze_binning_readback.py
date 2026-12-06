"""Extract same-stream count-readback timing from an Nsight Systems SQLite export."""

import argparse
import json
from pathlib import Path
import sqlite3
from statistics import median


def union_duration(rows, start, end):
    cursor = start
    total = 0
    for low, high in rows:
        low = max(cursor, low)
        high = min(end, high)
        if high > low:
            total += high - low
            cursor = high
    return total


def extract(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    api = {r["correlationId"]: r for r in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    markers = list(db.execute("SELECT start, end, text FROM NVTX_EVENTS WHERE text IN ('rb_forward','rb_item') ORDER BY start"))
    activities = []
    for table, kind in [("KERNEL", "kernel"), ("MEMCPY", "copy"), ("MEMSET", "memset")]:
        for r in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_" + table):
            activities.append((r["start"], r["end"], kind, r))
    activities.sort(key=lambda x: x[0])
    samples = []
    alloc_calls = []
    for outer in (x for x in markers if x["text"] == "rb_forward"):
        def submitted(r):
            call = api.get(r["correlationId"])
            return call is not None and outer["start"] <= call["start"] < outer["end"]

        # Match a GPU record through the host submission, even if the GPU
        # executes it after the Python range has closed.
        copies = [(a,b,r) for a,b,k,r in activities if k == "copy" and r["bytes"] == 4 and r["copyKind"] == 2 and submitted(r)]
        if len(copies) != 1:
            raise ValueError(f"expected one 4-byte D2H per forward, found {len(copies)}")
        copy_start, copy_end, copy = copies[0]
        api_copy = api[copy["correlationId"]]
        items = [m for m in markers if m["text"] == "rb_item" and outer["start"] <= m["start"] < outer["end"]]
        if len(items) > 1:
            raise ValueError("ambiguous item markers")
        host = items[0] if items else api_copy
        h0, h1 = host["start"], host["end"]
        same = [(a,b,k,r) for a,b,k,r in activities if all(r[field] == copy[field] for field in ("streamId","contextId","globalPid","deviceId"))]
        duplicates = [(a,r) for a,b,k,r in same if k == "kernel" and submitted(r) and "duplicate" in strings[r["shortName"]].lower()]
        if len(duplicates) != 1:
            raise ValueError("expected one duplicate kernel per forward")
        dup, dup_row = duplicates[0]
        ordered = [(a,b) for a,b,_,_ in same]
        scan = [(a,b) for a,b,k,r in same if k == "kernel" and submitted(r)
                and "DeviceScan" in strings[r["shortName"]] and b <= copy_start]
        if not scan:
            raise ValueError("could not identify the prefix scan before D2H")
        alloc_calls.append(sum(outer["start"] <= r["start"] < outer["end"]
                               and strings[r["nameId"]].startswith(("cudaMallocAsync", "cudaFreeAsync"))
                               for r in api.values()))
        earlier = [(a,b) for a,b,_,r in same if r["correlationId"] in api
                   and api[r["correlationId"]]["start"] < outer["start"]]
        sync = [r for r in api.values() if r["globalTid"] == api_copy["globalTid"] and
                h0 <= r["start"] <= r["end"] <= h1 and "Synchronize" in strings[r["nameId"]]]
        # A synchronous cudaMemcpy in Graphdeco includes the wait in the copy API.
        wait = max(sync, key=lambda r: r["end"]-r["start"]) if sync else None
        if not items:
            wait = api_copy
        after = [a for a,b,k,r in same if a >= copy_end and submitted(r)]
        if not after or dup < copy_end:
            raise ValueError("inconsistent post-copy order")
        d = {
            "host_read": h1-h0,
            "sync_api": wait["end"]-wait["start"] if wait else 0,
            "entry_to_copy_done": max(0, min(h1,copy_end)-h0),
            "stream_busy_while_waiting": union_duration(ordered,h0,min(h1,copy_end)),
            "busy_submitted_before_frame": union_duration(earlier,h0,min(h1,copy_end)),
            "copy_engine": copy_end-copy_start,
            "scan_kernel_sum": sum(b-a for a,b in scan),
            "copy_to_next_activity": min(after)-copy_end,
            "copy_to_duplicate": dup-copy_end,
            "stream_idle_to_duplicate": dup-copy_end-union_duration(ordered,copy_end,dup),
            "host_return_to_duplicate_submit": api[dup_row["correlationId"]]["start"]-h1,
            "copy_done_to_host_return": h1-copy_end,
        }
        samples.append({k: round(v/1000,3) for k,v in d.items()})
    db.close()
    if not samples:
        raise ValueError("no measured forwards")
    return dict(n=len(samples),median_async_alloc_free=median(alloc_calls),
                median_us={k: median(row[k] for row in samples) for k in samples[0]}, samples_us=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(extract(args.database),indent=2) + "\n", encoding="utf8")
