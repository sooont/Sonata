"""Audit four-way full-model SSE traces. No checkpoint, CUDA or network required."""

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from compare import close, verify_events

HERE = Path(__file__).resolve().parent


def read(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf8"
    ) as f:
        for line in f:
            yield json.loads(line)


def validate(group, minimum=64):
    rows, kind = group["rows"], group["kind"]
    fixed = kind == "chat"
    if kind not in {"chat", "fresh", "review"}:
        raise ValueError("unexpected workload")
    if not (len(rows) == group["width"] == group["slots"] == group["peak_active"] == 4):
        raise ValueError("need four active slots")
    if group["fixed_work"] != fixed or bool(group.get("pin_slots")) != fixed:
        raise ValueError("expected pinned, fixed work for chat only")
    verify_events(group)
    owners = [row["replica"] for row in rows]
    if group["tag"] == "native":
        if owners != [None] * 4:
            raise ValueError("unexpected forwarding in the direct control")
    elif (
        owners.count(0) != 2
        or owners.count(1) != 2
        or (fixed and owners != [0, 0, 1, 1])
    ):
        raise ValueError("unexpected request placement")
    for row in rows:
        if (
            row["delay"]
            or not minimum <= row["overlap_n"] <= row["n"] <= group["limit"]
        ):
            raise ValueError("insufficient concurrent work or unexpected token count")
        if fixed and row["n"] != group["limit"]:
            raise ValueError("incomplete fixed work")
        if row["finish"] not in ("length", "stop") or not 0 < row["prompt"]:
            raise ValueError("invalid completion")
        if kind != "fresh" and (
            row["cache"] not in (None, 0) or row["processed"] != row["prompt"]
        ):
            raise ValueError("unexpected prefix reuse")
        close(row["elapsed"], row["end"] - row["beg"])
        # beg and end are stored at 10 us resolution. Compare implied durations.
        if row["e2e_tps"] <= 0 or abs(row["elapsed"] * row["e2e_tps"] - row["n"]) > (
            5.01e-6 * (row["elapsed"] + row["e2e_tps"]) + 1e-10
        ):
            raise ValueError("inconsistent wall-clock throughput")
    return (
        group.get("block", 0),
        kind,
        group["seed"],
        group["offset"],
        group["limit"],
        tuple(r["prompt"] for r in rows),
    )


def describe(groups):
    rows = [r for g in groups for r in g["rows"]]
    return {
        "rounds": len(groups),
        "streams": [
            median(g["rows"][i]["overlap_tps"] for g in groups) for i in range(4)
        ],
        "total": median(g["aggregate_overlap"] for g in groups),
        "floor": median(min(r["overlap_tps"] for r in g["rows"]) for g in groups),
        "worst": min(r["overlap_tps"] for r in rows),
        "end_to_end": median(g["aggregate_e2e"] for g in groups),
        "ttft": median(r["ttft"] for r in rows),
        "min_shared": min(r["overlap_n"] for r in rows),
        "max_cached": max(r["cache"] or 0 for r in rows),
        "range": [op(g["aggregate_overlap"] for g in groups) for op in (min, max)],
    }


def summarize(trials, minimum=64):
    arms, groups = defaultdict(set), defaultdict(list)
    for g in trials:
        key = validate(g, minimum)
        name = g["tag"]
        if key in arms[name]:
            raise ValueError(f"duplicate trial for {name}")
        arms[name].add(key)
        groups[g["kind"], name].append(g)
    if not arms or len({frozenset(s) for s in arms.values()}) != 1:
        raise ValueError("different requests, seeds or blocks across profiles")
    return {key: describe(group) for key, group in groups.items()}


def audit_dispatch(records):
    """Use each process's final cumulative counter exactly once."""
    out = {}
    for record in records:
        key = record["block"], record["tag"]
        if key in out:
            raise ValueError("duplicate dispatch log")
        live = record["tag"].startswith(("join", "graph"))
        if record["join"] != (2 if record["tag"].startswith("join") else 0):
            raise ValueError("check CUDA path")
        workers, final = {}, {}
        for event in record["events"]:
            typ = event["type"]
            if typ == "PR_START":
                worker = event["worker"]
                if worker in workers:
                    raise ValueError("unexpected worker restart")
                workers[worker] = event
            elif typ == "PR_GRAPH":
                worker = event["worker"]
                if worker not in workers or event["calls"] < final.get(worker, {}).get(
                    "calls", 0
                ):
                    raise ValueError("missing worker or decreasing counter")
                final[worker] = event
            else:
                raise ValueError("fallback or diagnostic in a timed run")
        if not live:
            if workers or final:
                raise ValueError("control activated live graph")
            out[key] = None
            continue
        if set(workers) != {0, 1} or set(final) != set(workers):
            raise ValueError("incomplete graph coverage")
        for i, w in workers.items():
            e = final[i]
            if (
                w["lanes"]
                != int(record["tag"].removeprefix("graph").removeprefix("join"))
                or e["layer_mask"] != "ffffffffff"
                or e["fallback"]
                or not 0 < e["b2"] <= e["calls"]
                or not (0 < e["multi"] <= e["calls"])
                or not math.isfinite(e["mean_us"])
            ):
                raise ValueError("missing layers, fallback or inactive worker")
        out[key] = {
            k: sum(r[k] for r in final.values())
            for k in ("calls", "b2", "multi", "cpu_rows", "gpu_rows", "gpu_only")
        }
    return out


def verify_archive(root):
    manifest = json.loads((root / "graph.json").read_text(encoding="utf8"))
    shared = "after_requests_mib" in manifest
    files = ["graph", "graph-devices", "graph-dispatch"]
    if not shared:
        files.append("graph-check")
    for name in files:
        filename = name + ".ndjson.gz"
        digest = hashlib.sha256((root / filename).read_bytes()).hexdigest()
        if manifest["sha256"][filename] != digest:
            raise ValueError("changed artifact " + filename)
    for name in ("pref.rank", "pair_server.py"):
        if len({build[name] for build in manifest["builds"].values()}) != 1:
            raise ValueError("different placement files or gateways")
    for block in manifest["blocks"].values():
        cpus = block["cores"]
        if (
            len(set(cpus)) != len(cpus)
            or len(cpus) != (112 if shared else 120)
            or any(c // 96 != 1 - i % 2 for i, c in enumerate(cpus))
        ):
            raise ValueError("unexpected two-socket split")
        for job in block["profiles"]:
            if job["check"] or len(job["gpu_mib"]) != 2 or max(job["gpu_mib"]) > 43869:
                raise ValueError("unexpected check flag or VRAM use")
    if shared:
        samples = manifest["after_requests_mib"]
        if not samples or any(
            max(r["own_mib"]) > 43869 or max(r["other_mib"]) > 600 for r in samples
        ):
            raise ValueError("invalid device use in the shared run")
        return 0, 0, len(manifest["retries"])
    checks = list(read(root / "graph-check.ndjson.gz"))
    seen = set()
    for e in checks:
        key = e["worker"], e["layer"], e["batch"]
        if (
            key in seen
            or e["type"] != "PR_CHECK"
            or not 0 <= e["rel"] <= 2e-6
            or e["batch"] in (1, 2)
            and e["diff"]
        ):
            raise ValueError("duplicate or inconsistent diagnostic")
        seen.add(key)
    if not all((i, j, k) in seen for i in (0, 1) for j in range(40) for k in (1, 2)):
        raise ValueError("incomplete decode verification")
    return len(checks), max(e["rel"] for e in checks), len(manifest["retries"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="*")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--shared", action="store_true", help="separate, shared-host comparison"
    )
    selection.add_argument(
        "--corrected", action="store_true", help="repeat with fused multiply-add"
    )
    p.add_argument("--minimum", type=int, default=64)
    args = p.parse_args()
    if args.minimum < 1:
        p.error("need a positive shared token count")
    root = HERE / "data"
    if args.shared or args.corrected:
        if args.files:
            p.error("choose a bundled run or your own files")
        root = root / ("shared" if args.shared else "corrected")
    paths = args.files or [root / "graph.ndjson.gz"]
    trials = [g for path in paths for g in read(path)]
    summary = summarize(trials, args.minimum)
    print(
        "case     engine    runs     C1     C2     C3     C4   total   slowest    E2E   TTFT(s)"
    )
    for (kind, name), d in sorted(summary.items()):
        values = [*d["streams"], d["total"], d["floor"], d["end_to_end"], d["ttft"]]
        print(
            f"{kind:8} {name:9} {d['rounds']:4}", " ".join(f"{v:6.2f}" for v in values)
        )
    if not args.files:
        n, error, repeats = verify_archive(root)
        print(f"{repeats} excluded attempts")
        if n:
            print(f"{n} reference checks, max relative L2 {error:.9g}")
        counts = audit_dispatch(read(root / "graph-dispatch.ndjson.gz"))
        if set(counts) != {(g["block"], g["tag"]) for g in trials}:
            raise ValueError("unmatched dispatch logs")
        for (block, tag), record in sorted(counts.items()):
            if record:
                print(block, tag, record)


if __name__ == "__main__":
    main()
