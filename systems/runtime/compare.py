"""Paired fixed-work service measurements against the same unmodified llama-server.

Linux only. One process tree at a time. The experimental arm can shard the
model across GPU groups or serve separate CPU replicas. Never touches an
existing endpoint. NDJSON contains timing and counts, no text or credentials.
"""

import argparse
import contextlib
import gzip
import hashlib
import itertools
import json
import math
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import bench4
import launch
import topology


def checksum(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def running(args, client, slots, timeout, worker=None):
    with socket.socket() as sock:
        sock.bind((launch.ROOT, 0))
        port = sock.getsockname()[1]
    if worker is not None:
        cmd, env = launch.command(args, worker, port)
    else:
        cmd, env = [*args, "--port", str(port), "--run"], None
    child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + timeout
        while True:
            if child.poll() is not None:
                raise RuntimeError(f"startup failed ({child.returncode})")
            try:
                if (
                    client.get(port, "health").get("status") == "ok"
                    and len(client.get(port, "slots")) == slots
                ):
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("model loading or slot check timed out")
            time.sleep(0.15)
        yield port
    finally:
        if child.poll() is None:
            child.terminate()
        try:
            child.wait(timeout=45)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise RuntimeError("launcher did not stop in time")


@contextlib.contextmanager
def direct_replicas(args, workers, client, timeout):
    """Run the same backend copies with a client-side static port assignment."""
    launch.validate(args)
    with contextlib.ExitStack() as stack:
        ports = [stack.enter_context(running(args, client, w.slots, timeout, w)) for w in workers]
        yield [p for p, w in zip(ports, workers) for _ in range(w.slots)]


def close(value, expected):
    # Timestamps and their differences are rounded separately to 5 places.
    if not math.isclose(value, expected, rel_tol=0, abs_tol=1.01e-5):
        raise ValueError("timing disagrees with cumulative token counts")


def verify_events(group):
    """Recompute the common decode window from cumulative SSE counters."""
    rows = group["rows"]
    start, stop = max(r["first"] for r in rows), min(r["last"] for r in rows)
    wall = max(r["end"] for r in rows) - min(r["beg"] for r in rows)
    if not stop > start or not wall > 0 or group["window"] != [start, stop]:
        raise ValueError("invalid shared window")
    close(group["elapsed"], wall)
    close(group["overlap"], stop - start)
    if max((count for _, count in group["active"]), default=0) != group["peak_active"]:
        raise ValueError("invalid observed active count")
    for i, r in enumerate(rows):
        events = r["events"]
        if (
            i != r["client"]
            or not events
            or not r["beg"] <= r["first"] <= r["end"]
            or not r["beg"] <= events[0][0] <= events[-1][0] <= r["end"]
            or events[-1] != [r["last"], r["n"]]
            or any(type(n) is not int or n <= 0 for _, n in events)
            or any(t > u or n >= m for (t, n), (u, m) in itertools.pairwise(events))
        ):
            raise ValueError("invalid token events")
        n = bench4.count_at(r, stop) - bench4.count_at(r, start)
        if n != r["overlap_n"]:
            raise ValueError("invalid shared count")
        close(r["overlap_tps"], n / (stop - start))
        close(r["ttft"], r["first"] - r["beg"])
    close(group["aggregate_e2e"], sum(r["n"] for r in rows) / wall)
    close(group["aggregate_overlap"], sum(r["overlap_tps"] for r in rows))


def validate(row, spec):
    """Reject comparisons with different work or insufficient actual overlap."""
    width, limit = spec["slots"], spec["limit"]
    rows = row["rows"]
    if (
        row["width"] != width
        or row["slots"] != width
        or len(rows) != width
        or not row["fixed_work"]
        or row["peak_active"] != width
        or row["overlap"] <= 0
        or row["limit"] != limit
        or any(
            s["n"] != limit
            or s["overlap_n"] < limit // 2
            or s["cache"] not in (None, 0)
            or s["processed"] != s["prompt"]
            for s in rows
        )
    ):
        raise ValueError(
            "unequal work, cache hits or insufficient concurrent decode, inspect the raw run"
        )
    if row["tag"] == "pool":
        counts = [sum(r["replica"] == i for r in rows) for i in range(len(spec["capacities"]))]
        if counts != spec["capacities"]:
            raise ValueError("requests did not occupy every planned replica")
    elif row["tag"] != "direct" or any(r["replica"] is not None for r in rows):
        raise ValueError("unexpected arm")
    verify_events(row)
    return tuple((s["client"], s["prompt"], s["processed"], s["n"]) for s in rows)


def summarize(groups, spec):
    if len(groups) != 2 * spec["rounds"] or not groups:
        raise ValueError("incomplete experiment")
    for i in range(0, len(groups), 2):
        a, b = groups[i : i + 2]
        if (
            a["tag"] == b["tag"]
            or a["seed"] != b["seed"]
            or a["kind"] != b["kind"]
            or validate(a, spec) != validate(b, spec)
        ):
            raise ValueError("inconsistent pair")
    result = {}
    for label in ("direct", "pool"):
        arm = [g for g in groups if g["tag"] == label]
        if len(arm) != spec["rounds"]:
            raise ValueError("unbalanced experiment")
        med = statistics.median
        result[label] = {
            "e2e_total": med(g["aggregate_e2e"] for g in arm),
            "shared_total": med(g["aggregate_overlap"] for g in arm),
            "slowest_shared": med(min(r["overlap_tps"] for r in g["rows"]) for g in arm),
            "slowest_ttft_ms": med(max(r["ttft"] for r in g["rows"]) for g in arm) * 1000,
            "per_client_shared": [
                med(g["rows"][k]["overlap_tps"] for g in arm) for k in range(spec["slots"])
            ],
        }
    return result


def read_report(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        spec = json.loads(next(f))["experiment"]
        groups = [json.loads(line) for line in f]
    return spec, groups


def run(o):
    host = launch.inventory(o.gpus, o.server)
    launch_args = [
        "--model",
        str(o.model.resolve()),
        "--server",
        str(o.server.resolve()),
        "--gpus",
        o.gpus,
        "--slots",
        str(o.slots),
        "--threads",
        str(o.threads),
        "--ctx-per-slot",
        str(o.ctx_per_slot),
        "--gpu-layers",
        o.gpu_layers,
    ]
    if o.cpu_moe:
        launch_args.append("--cpu-moe")
    if o.ple:
        launch_args.extend(["--ple", str(o.ple.resolve())])
    pool_args = ["--replicas", o.replicas, "--gateway"]
    if o.capacities is not None:
        pool_args += ["--capacities", o.capacities]
    pool = launch.parser().parse_args(launch_args + pool_args)
    workers = launch.make_plan(pool, host)
    cpus = sorted(c for w in workers for c in w.cpus)
    restricted = replace(host, cores=tuple(c for c in host.cores if c.cpu in cpus), limit=len(cpus))
    workers = launch.make_plan(pool, restricted)
    command = [
        "taskset",
        "--cpu-list",
        ",".join(map(str, cpus)),
        sys.executable,
        "-B",
        str(Path(launch.__file__).resolve()),
        *launch_args,
    ]
    spec = {
        "slots": o.slots,
        "limit": o.limit,
        "rounds": o.rounds,
        "context_per_slot": o.ctx_per_slot,
        "capacities": [w.slots for w in workers],
        "inventory": topology.summary(host, workers),
        "gpu_layers": o.gpu_layers,
        "cpu_moe": o.cpu_moe,
        "control": o.control,
        "server_sha256": checksum(o.server),
        "first_shard_sha256": checksum(o.model),
    }
    print(json.dumps(spec), flush=True)
    groups = []
    with tempfile.TemporaryDirectory() as folder, o.out.open("x", encoding="utf-8") as output:
        key = secrets.token_urlsafe(32)
        key_path = Path(folder) / "local.key"
        key_path.write_text(key + "\n")
        key_path.chmod(0o600)
        pool.key_file = key_path
        command += ["--key-file", str(key_path)]
        bench4.b = bench4.LocalServer(key)
        bench4.alias = "pocketroute"
        print(json.dumps({"experiment": spec}), file=output, flush=True)
        for i in range(o.rounds):
            order = ["direct", "pool"] if i % 2 == 0 else ["pool", "direct"]
            for arm in order:
                args = [*command, *(["--direct"] if arm == "direct" else pool_args)]
                if o.control == "replicas" and arm == "direct":
                    server = direct_replicas(pool, workers, bench4.b, o.timeout)
                else:
                    server = running(args, bench4.b, o.slots, o.timeout)
                with server as port:
                    bench4.trial(
                        port, "fresh", min(32, o.limit), o.slots, seed=39, tag="warmup", fixed_work=True
                    )
                    group, _ = bench4.trial(
                        port, "chat", o.limit, o.slots, seed=746 + i, tag=arm, fixed_work=True
                    )
                print(json.dumps(group, separators=(",", ":")), file=output, flush=True)
                validate(group, spec)
                groups.append(group)
    return summarize(groups, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, help="offline summary of a previous NDJSON")
    p.add_argument("--server", type=Path)
    p.add_argument(
        "--control",
        choices=("single", "replicas"),
        default="single",
        help="one upstream process or direct clients to the exact same replicas",
    )
    p.add_argument("--model", type=Path)
    p.add_argument("--ple", type=Path)
    p.add_argument("--cpu-moe", action="store_true")
    p.add_argument("--gpus", default="none")
    p.add_argument("--gpu-layers", default="auto")
    p.add_argument("--replicas", default="auto")
    p.add_argument("--capacities")
    p.add_argument("--threads", type=int)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--ctx-per-slot", type=int, default=1024)
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--out", type=Path)
    o = p.parse_args()
    if o.report:
        spec, groups = read_report(o.report)
        result = summarize(groups, spec)
    else:
        if not all((o.model, o.server, o.out, o.threads)):
            p.error("set --server, --model, --out and --threads or use --report")
        if not (o.rounds >= 1 and 16 <= o.limit < o.ctx_per_slot and 0 < o.timeout < 86400):
            p.error("invalid rounds, token limit or timeout")
        result = run(o)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
