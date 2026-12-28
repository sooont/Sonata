"""Plan CPU and GPU teams for a single DeepSeek routed FFN capture."""

import argparse
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import topology


def teams(host, gpus="auto", threads=None, gpu_only=False, shares=None):
    devices = topology.select(host, gpus)
    if threads is None:
        threads = host.limit
    if not 1 <= threads <= min(host.limit, len(host.cores)):
        raise ValueError("invalid total core budget")
    # One coordinator, one submission thread per CUDA device, then CPU workers.
    ncpu = threads - 1 - len(devices)
    if ncpu < int(not gpu_only) or (gpu_only and not devices):
        raise ValueError("reserve a coordinator core plus one per GPU and cores for CPU compute")
    pools = defaultdict(list)
    for core in host.cores:
        pools[core.node].append(core)
    pools = {node: topology.spread(pool) for node, pool in pools.items()}

    def take(home=None):
        def score(n):
            return (host.distance(home, n) if home is not None else 0, -len(pools[n]), n)

        n = min((n for n in pools if pools[n]), key=score)
        return pools[n].pop()

    issuers = [take(g.node) for g in devices]
    coordinator = take()
    cpu = defaultdict(list)
    if not gpu_only:
        order = [
            pool[k]
            for k in range(max(map(len, pools.values())))
            for pool in pools.values()
            if k < len(pool)
        ]
        for c in order[:ncpu]:
            cpu[c.node].append(c.cpu)
    jobs = [("cpu", ids) for _, ids in sorted(cpu.items())]
    jobs.extend((str(d.index), [c.cpu]) for d, c in zip(devices, issuers))
    if shares is None:
        shares = [1] * len(jobs)
    if len(shares) != len(jobs) or min(shares) < 1:
        raise ValueError("expected one positive share per team (CPU nodes, then CUDA ordinals)")
    args = [f"{kind}:{share}:" + ",".join(map(str, cpus)) for (kind, cpus), share in zip(jobs, shares)]
    return coordinator.cpu, args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="auto")
    p.add_argument("--threads", type=int, help="total CPU budget including coordination and submission")
    p.add_argument("--shares", help="comma-separated service rates, e.g. 1,1,2,2")
    p.add_argument("--gpu-only", action="store_true")
    p.add_argument("--binary", type=Path, default=Path("build/pr_fanout"))
    p.add_argument("--capture", type=Path)
    p.add_argument("--shards", nargs="+", type=Path)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--out", type=Path)
    p.add_argument("--run", action="store_true")
    o = p.parse_args()
    try:
        host = topology.discover(o.gpus != "none")
        shares = None if o.shares is None else list(map(int, o.shares.split(",")))
        coordinator, groups = teams(host, o.gpus, o.threads, o.gpu_only, shares)
        print(
            json.dumps({"coordinator": coordinator, "teams": groups, "preview": not o.run}), flush=True
        )
        if not o.run:
            return
        if not (o.capture and o.shards and o.out and 1 <= o.rounds <= 100000):
            p.error("set --capture, --shards, --out and a valid round count")
        if not all(f.is_file() for f in [o.binary, o.capture, *o.shards]):
            p.error("binary, capture or shard missing")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("OMP_", "GOMP_", "DS4_", "PR_HOST_", "KMP_"))
        }
        env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE", OMP_WAIT_POLICY="PASSIVE")
        if o.gpus == "none":
            env["CUDA_VISIBLE_DEVICES"] = ""
        # Keep the parent's GPU numbering. The executor uses explicit visible
        # ordinals, unlike the private-per-replica environment in launch.py.
        cmd = [
            str(o.binary.resolve()),
            str(o.capture),
            str(o.rounds),
            str(coordinator),
            *groups,
            "--",
            *map(str, o.shards),
        ]
        with o.out.open("x", encoding="utf-8") as output:
            subprocess.run(cmd, env=env, stdout=output, check=True)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
