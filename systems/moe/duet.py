"""Two simultaneous FFN replays. Align starts, preserve independent devices."""
from argparse import ArgumentParser
import csv
import math
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time


def parse_cores(value):
    cpus = [int(x) for x in value.split(",")]
    if not 2 <= len(cpus) <= 193 or len(set(cpus)) != len(cpus) or min(cpus) < 0:
        raise ValueError("expected an ordered CPU list plus one GPU submission core")
    if not set(cpus).issubset(os.sched_getaffinity(0)):
        raise ValueError("unavailable CPU in mask")
    return cpus


def child_environment(cpus, lane, fd):
    # Keep the GPU submitter off the OpenMP compute team.
    return dict(os.environ, PR_PAIR_FD=str(fd), PR_PAIR_LANE=str(lane),
                OMP_NUM_THREADS=str(len(cpus)-1), OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close",
                OMP_PLACES=",".join("{%d}" % i for i in cpus[:-1]), GOMP_SPINCOUNT="16000",
                DS4_ACT="1")


def align(left, right):
    """Match every iteration, including when an entire branch is empty."""
    if not left or len(left) != len(right):
        raise ValueError("incomplete paired experiment")
    identity = ("layer", "batch", "mode", "layout", "iteration")
    if "host_plan" in left[0]:
        identity += ("host_plan",)
    seen = set()
    for a, b in zip(left, right):
        key = tuple(a[k] for k in identity)
        if key in seen or any(a[k] != b[k] for k in identity) or a["device"] == b["device"]:
            raise ValueError(f"mismatched lanes at {key}")
        seen.add(key)
        origin = min(int(r["start_ns"]) for r in (a, b))
        for lane, row in enumerate((a, b)):
            duration = float(row["total_us"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid timer reading")
            if (float(row["max_schedule_delta"]) != 0 or
                    not 0 <= float(row["oracle_rel_l2"]) <= 2e-6):
                raise ValueError("invalid result")
            # Export only launch offsets from the earliest start of this pair.
            clean = dict(row, lane=lane, start_offset_ns=int(row["start_ns"])-origin)
            del clean["start_ns"]
            yield clean


def launch(binary, captures, placement, ggufs, gpus, masks, rounds, layout,
           *, observer=lambda: None, timeout=300):
    if len(set(gpus)) != 2 or min(gpus) < 0 or set(masks[0]) & set(masks[1]):
        raise ValueError("expected different GPUs and disjoint CPU masks")

    def build(lane, fd):
        cpus = masks[lane]
        env = child_environment(cpus, lane, fd)
        env.pop("GOMP_CPU_AFFINITY", None)
        cmd = ["taskset", "-c", ",".join(map(str, cpus)), str(Path(binary).resolve()),
               str(captures[lane]), str(gpus[lane]), str(len(cpus)-1), str(cpus[-1]),
               str(rounds), "@"+str(placement), layout, *map(str, ggufs)]
        return cmd, env

    rows, _ = paired_commands(build, observer, timeout)
    return list(align(*rows))


def paired_commands(build, observer, timeout):
    """Run two children with a shared barrier and keep their diagnostics private."""
    fd = os.memfd_create("pr-pair-start")
    children, streams, errors = [], [], []
    try:
        os.ftruncate(fd, 4096)
        end = time.monotonic() + timeout
        observer()
        for lane in (0, 1):
            cmd, env = build(lane, fd)
            streams.append(tempfile.TemporaryFile(mode="w+t"))
            errors.append(tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace"))
            children.append(sp.Popen(cmd, env=env, pass_fds=(fd,), stdout=streams[-1],
                                     stderr=errors[-1]))
        while True:
            codes = [p.poll() for p in children]
            for i, rc in enumerate(codes):
                if rc:
                    errors[i].seek(0)
                    raise RuntimeError(f"lane {i} failed ({rc}): {errors[i].read()[-750:]}")
            if all(rc == 0 for rc in codes):
                break
            observer()
            if time.monotonic() > end:
                raise TimeoutError("paired experiment")
            time.sleep(0.1)
        for f in streams:
            f.seek(0)
        for f in errors:
            f.seek(0)
        return [list(csv.DictReader(f)) for f in streams], [f.read() for f in errors]
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=3)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
        for f in streams + errors:
            f.close()
        os.close(fd)


def save(rows, path):
    with Path(path).open("x", encoding="ascii", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, required=True)
    cli.add_argument("--capture", type=Path, nargs=2, required=True)
    cli.add_argument("--placement", type=Path, required=True)
    cli.add_argument("--gpus", nargs=2, type=int, default=(0, 1))
    picks = cli.add_mutually_exclusive_group(required=True)
    picks.add_argument("--epyc-threads", type=int, help="choose this many idle cores plus one spare per EPYC 9654 socket")
    picks.add_argument("--masks", nargs=2, type=parse_cores,
                     help="comma-separated CPU IDs per GPU, last CPU handles submission")
    cli.add_argument("--rounds", type=int, default=31)
    cli.add_argument("--layout", choices=("dense", "packed", "both", "direct", "spans", "mapped", "matrix", "team"), default="both")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("weights", nargs="+", type=Path)
    args = cli.parse_args()
    if not 1 <= args.rounds <= 10000:
        cli.error("rounds must be in 1..10000")
    if args.out.exists():
        cli.error("use a fresh output file")
    if args.epyc_threads is not None:
        if not 1 <= args.epyc_threads <= 95:
            cli.error("expected 1..95 compute threads per EPYC socket")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"runtime"))
        from cores import choose
        ids = choose(2*(args.epyc_threads+1))
        args.masks = [ids[::2],ids[1::2]]
    for lane, mask in enumerate(args.masks):
        print(f"lane {lane} CPU list", ",".join(map(str,mask)), file=sys.stderr)
    rows = launch(args.binary, args.capture, args.placement, args.weights,
                  args.gpus, args.masks, args.rounds, args.layout)
    save(rows, args.out)


if __name__ == "__main__":
    main()
