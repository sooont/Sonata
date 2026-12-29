"""Read-only Linux sampler for a local model server. Never prints request text."""

import argparse
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from bench4 import LocalServer


def snapshot(pid):
    root = Path("/proc", str(pid))
    if root.stat().st_uid != os.getuid():
        raise ValueError("select a worker belonging to this user")
    # The comm field in /proc can contain whitespace.
    fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    queues = {}
    for task in (root / "task").iterdir():
        try:
            token = int((task / "stat").read_text().rsplit(")", 1)[1].split()[19])
            wait = int((task / "schedstat").read_text().split()[1])
            queues[int(task.name), token] = wait / 1e9
        except (FileNotFoundError, ProcessLookupError):
            continue
    return time.monotonic(), int(fields[19]), cpu, queues


def usage(a, b):
    elapsed = b[0] - a[0]
    if a[1] != b[1] or elapsed <= 0:
        raise ValueError("worker restarted or invalid interval")
    waits = [(b[3][key] - a[3][key]) / elapsed for key in a[3].keys() & b[3].keys()]
    return (b[2] - a[2]) / elapsed, max(waits, default=0.0)


def devices():
    report = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    )
    for line in report.splitlines():
        i, mem, gpu, watts = [s.strip() for s in line.split(",")]
        yield f"GPU{i} {gpu}% {mem}MiB {watts}W"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, help="optional loopback server with /slots enabled"
    )
    parser.add_argument(
        "--pid", type=int, nargs="+", default=[], help="own worker PIDs"
    )
    parser.add_argument(
        "--samples", type=int, default=0, help="0 to continue until interrupted"
    )
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("port out of range")
    if (
        not 0.25 <= args.interval <= 60
        or args.samples < 0
        or any(p < 1 for p in args.pid)
    ):
        parser.error("invalid interval, sample count or process")
    client = LocalServer()
    previous = {pid: snapshot(pid) for pid in args.pid}
    count = 0
    deadline = time.monotonic()
    while not args.samples or count < args.samples:
        deadline += args.interval
        time.sleep(max(0.0, deadline - time.monotonic()))
        fields = [datetime.now().strftime("%H:%M:%S")]
        for pid, old in previous.items():
            previous[pid] = snapshot(pid)
            cores, wait = usage(old, previous[pid])
            fields.append(
                f"worker {pid} {cores:.1f} cores max runnable wait {100 * wait:.1f}%"
            )
        if args.port is not None:
            try:
                slots = client.get(args.port, "slots")
                active = sum(bool(s["is_processing"]) for s in slots)
                fields.append(f"slots {active}/{len(slots)}")
            except (OSError, KeyError, ValueError):
                fields.append("slots unavailable")
        fields.extend(devices())
        print(" | ".join(fields), flush=True)
        count += 1
        deadline = max(deadline, time.monotonic() - args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
