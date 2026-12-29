"""Compare unsampled, teacher-forced hybrid logits on one reserved GPU.

Use the matching pr_capture and PR_LIVE_BUILD=1 backend. All paths are local.
The output folder is private. Publish only reviewed numerical summaries.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


def compare(old, new, steps):
    import numpy as np

    if (
        old.stat().st_size != new.stat().st_size
        or old.stat().st_size != steps * 2 * 129280 * 4
    ):
        raise ValueError("expected complete DeepSeek V4.1 Flash logits")
    a, b = (np.memmap(f, "float32", mode="r").reshape(steps, 2, -1) for f in (old, new))
    metrics = []
    for t in range(steps):
        for i in range(2):
            x, y = a[t, i].astype("float64"), b[t, i].astype("float64")
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("non-finite logits")
            diff = y - x
            metrics.append(
                {
                    "step": t,
                    "row": i,
                    "different": int(np.count_nonzero(diff)),
                    "top1_same": bool(x.argmax() == y.argmax()),
                    "relative_l2": float(
                        np.sqrt((diff * diff).sum() / max((x * x).sum(), 1e-30))
                    ),
                    "max_abs": float(np.abs(diff).max()),
                }
            )
    return metrics


def run(args, dest, mode, temp, ids, *, clock=False, poll=False):
    count = len(ids) - 4
    places = [ids[:1] + ids[-4:]] + [[i] for i in ids[1:count]]
    selected = mode.removesuffix("-trace")
    trace = selected != mode
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "LANG", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "CUDA_HOME"}
    }
    env.update(
        CUDA_VISIBLE_DEVICES=args.device,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS=str(count),
        OMP_DYNAMIC="FALSE",
        OMP_PROC_BIND="close",
        OMP_PLACES=",".join("{" + ",".join(map(str, p)) + "}" for p in places),
        GOMP_SPINCOUNT="300000",
        GGML_OP_OFFLOAD_MIN_BATCH="65535",
        DS4_PLACEMENT="rank",
        DS4_ACT="1",
        DS4_MIX_CAP="64",
        DS4_OVERLAP="1",
        DS4_PROMPT_PLAN="2",
        DS4_HOST_MAX="128",
        DS4_FIXED="ticket",
        DS4_RESIDENT=str(int(args.lock_engram)),
        PR_HOST_FLOW="1",
        PR_GRAPH_RANKS=str(args.rank.resolve()),
        PR_GRAPH_CPUS=",".join(map(str, ids[:count])),
        PR_GRAPH_LANES="0" if selected == "off" else "2",
        PR_GRAPH_JOIN=str(int(selected == "join")),
        PR_CUDA_TRACE=str(int(trace)),
        PR_HOST_CLOCK=str(int(clock)),
        PR_GRAPH_POLL=str(int(poll)),
    )
    logits = temp / (mode + ".logits")
    cmd = [
        str(args.capture.resolve()),
        str(logits),
        f"hybrid={args.steps}",
        "2",
        str(count),
        "--prefixes",
        str(args.prefixes.resolve()),
        *map(str, args.weights),
    ]
    if trace:
        cmd = [
            "nsys",
            "profile",
            "--sample=none",
            "--cpuctxsw=none",
            "--trace=cuda,nvtx",
            "--cuda-graph-trace=node",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--output=" + str(dest / mode),
            *cmd,
        ]
    print("starting", mode, flush=True)
    log = dest / (mode + ".log")
    with log.open("xb") as f:
        subprocess.run(
            cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=480
        )
    messages = log.read_text(encoding="utf8", errors="replace")
    lines = re.findall(r"(?m)^\d+,2,\d+,\d+,[.\deE+-]+$", messages)
    if len(lines) != args.steps or "DS4_FIXED:" not in messages:
        raise RuntimeError("missing hybrid steps or CPU fallback")
    if "PR_DISABLED" in messages or "PR_UNSUPPORTED" in messages:
        raise RuntimeError("unexpected operator fallback")
    if ("PR_START" in messages) != (selected != "off"):
        raise RuntimeError("unexpected graph activation")
    if ("PR_JOIN CUDA" in messages) != (selected == "join"):
        raise RuntimeError("unexpected CUDA reduction")
    if selected != "off" and "layer_mask=ffffffffff" not in messages:
        raise RuntimeError("incomplete live coverage")
    durations = [float(row[4]) for row in csv.reader(lines)]
    return logits, durations


def parse(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--rank", type=Path, required=True)
    p.add_argument("--device", required=True, help="one CUDA ordinal or GPU UUID")
    p.add_argument(
        "--cores", required=True, help="ordered CPU list, final four are helpers"
    )
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--prefixes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--lock-engram", action="store_true", help="requires sufficient memlock"
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help="trace each mode in a separate Nsight Systems pass",
    )
    p.add_argument(
        "weights", nargs=6, type=Path, help="five GGUF splits, then the Engram shard"
    )
    args = p.parse_args()
    ids = list(map(int, args.cores.split(",")))
    if (
        len(set(ids)) != len(ids)
        or not 6 <= len(ids) <= 196
        or set(ids) - os.sched_getaffinity(0)
    ):
        p.error("use distinct, available CPU IDs")
    if (
        not re.fullmatch(r"(\d+|GPU-[0-9a-fA-F-]+)", args.device)
        or not 1 <= args.steps <= 512
    ):
        p.error("expected one GPU and 1..512 steps")
    for file in (*args.weights, args.capture, args.prefixes, args.rank):
        if not file.is_file():
            p.error(f"missing file {file}")
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    return args, ids


def main():
    args, ids = parse(__doc__)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        temp = Path(tmp)
        baseline = None
        modes = ["off", "graph", "join"]
        if args.trace:
            modes.extend(["off-trace", "graph-trace", "join-trace"])
        with (args.out / "summary.ndjson").open("x", encoding="utf8") as output:
            for mode in modes:
                logits, us = run(args, args.out, mode, temp, ids)
                if baseline is None:
                    baseline = logits
                details = compare(baseline, logits, args.steps)
                print(
                    json.dumps(
                        {"mode": mode, "us": us, "metrics": details},
                        separators=(",", ":"),
                    ),
                    file=output,
                    flush=True,
                )
                print(
                    mode,
                    "top1 matches",
                    sum(v["top1_same"] for v in details),
                    "/",
                    len(details),
                    "max relative L2",
                    max(v["relative_l2"] for v in details),
                    flush=True,
                )


if __name__ == "__main__":
    main()
