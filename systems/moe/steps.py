"""ABBA / BAAB CPU-only check on a real decode graph, using fixed input tokens."""
from argparse import ArgumentParser
import filecmp
import math
import os
import re
from pathlib import Path
import sys
import tempfile

if __package__:
    from . import duet
else:
    import duet

# B turns on either the operator or a private copy. Reverse the batches in block 1.
BLOCKS = ((0, 1, 1, 0), (1, 0, 0, 1))


def launch(binary, prefixes, weights, masks, steps, flow, logits, observer, copy_lane):
    def build(lane, fd):
        cpus = masks[lane]
        env = dict(os.environ, PR_PAIR_FD=str(fd), PR_PAIR_LANE=str(lane),
                   PR_HOST_FLOW=str(flow), CUDA_VISIBLE_DEVICES="", DS4_ACT="1",
                   OMP_NUM_THREADS=str(len(cpus)), OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close",
                   OMP_PLACES=",".join("{%d}" % i for i in cpus), GOMP_SPINCOUNT="16000")
        for key in ("GOMP_CPU_AFFINITY", "DS4_LOCAL", "PR_COPY_CPUS"):
            env.pop(key, None)
        if lane == copy_lane:
            env["PR_COPY_CPUS"] = " ".join(map(str, cpus))
        cmd = ["taskset", "-c", ",".join(map(str, cpus)), str(Path(binary).resolve()),
               str(logits[lane]), f"steps={steps}", "2", str(len(cpus)), "--prefixes",
               str(prefixes[lane]), *map(str, weights)]
        return cmd, env

    rows, diagnostics = duet.paired_commands(build, observer, 480)
    for lane in (0, 1):
        if len(rows[lane]) != steps or ("PocketRoute: CPU flow" in diagnostics[lane]) != bool(flow):
            raise ValueError(f"lane {lane}: step count or operator activation mismatch")
        copy = re.search(r"PR_COPY_CPUS: (\d+) tensors, (\d+) bytes copied and verified, (\d+) us",
                         diagnostics[lane])
        if bool(copy) != (lane == copy_lane):
            raise ValueError(f"lane {lane}: copy status mismatch")
        if copy and int(copy.group(1)) != 120:
            raise ValueError("expected all 40 triples of routed weights")
        for row in rows[lane]:
            row["copy_bytes"] = int(copy.group(2)) if copy else 0
            row["copy_us"] = int(copy.group(3)) if copy else 0
        if logits[lane].stat().st_size <= 0 or logits[lane].stat().st_size % (8*steps):
            raise ValueError(f"lane {lane}: bad logits size")
    return rows


def experiment(binary, prefixes, weights, masks, steps, temp, *, observer=lambda: None, copy_lane=None):
    if copy_lane is not None and copy_lane not in (0, 1):
        raise ValueError("expected a single lane")
    if len(masks[0]) != len(masks[1]) or set(masks[0]) & set(masks[1]):
        raise ValueError("use disjoint masks of the same size")
    if steps < 2 or steps > 512:
        raise ValueError("steps outside 2..512")
    batches = Path(prefixes).read_text(encoding="utf-8").splitlines()
    if len(batches) != 4 or not all(batches):
        raise ValueError("expected four input lines")
    results = []
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        folder = Path(tmp)
        files = [folder / f"{i}.txt" for i in (0, 1)]
        for i, f in enumerate(files):
            f.write_text("\n".join(batches[i*2:i*2+2])+"\n", encoding="utf-8")
        for block, order in enumerate(BLOCKS):
            for run, treatment in enumerate(order):
                flow = int(copy_lane is not None or treatment)
                replica = copy_lane if treatment and copy_lane is not None else -1
                observer()
                print(f"block={block} run={run} flow={flow} copy={replica}", file=sys.stderr, flush=True)
                logits = [folder / f"{block}-{run}-{i}.logits" for i in (0, 1)]
                rows = launch(binary, files if not block else files[::-1], weights, masks, steps,
                              flow, logits, observer, replica)
                for lane, f in enumerate(logits):
                    expected = folder / f"0-0-{lane ^ block}.logits"
                    if block or run:
                        if not filecmp.cmp(f, expected, shallow=False):
                            raise ValueError(f"logits changed in block={block} run={run} lane={lane}")
                        f.unlink()
                for j, pair in enumerate(zip(*rows)):
                    start = min(int(r["start_ns"]) for r in pair)
                    for lane, row in enumerate(pair):
                        if int(row["iteration"]) != j or int(row["batch"]) != 2:
                            raise ValueError("unexpected step or width")
                        elapsed = float(row["total_us"])
                        if elapsed <= 0 or not math.isfinite(elapsed):
                            raise ValueError("bad time")
                        results.append(dict(block=block, run=run, flow=flow, lane=lane,
                            iteration=j, batch=2, threads=int(row["threads"]),
                            start_offset_ns=int(row["start_ns"])-start, total_us=elapsed,
                            logits_per_token=(folder/"0-0-0.logits").stat().st_size//(8*steps)))
                        if copy_lane is not None:
                            results[-1].update(copy_lane=replica, copy_us=row["copy_us"],
                                               copy_bytes=row["copy_bytes"])
    return results


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--binary", required=True, type=Path)
    cli.add_argument("--prefixes", default=Path(__file__).with_name("prefixes.txt"), type=Path)
    choose = cli.add_mutually_exclusive_group(required=True)
    choose.add_argument("--masks", nargs=2, type=duet.parse_cores)
    choose.add_argument("--epyc-threads", type=int)
    cli.add_argument("--steps", default=24, type=int)
    cli.add_argument("--copy-lane", type=int, choices=(0,1),
                     help="hold CPU flow on and test a private routed bank on this lane (~123.3 GiB)")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("weights", nargs="+", type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("use a fresh output file")
    if args.epyc_threads is not None:
        if not 2 <= args.epyc_threads <= 96:
            cli.error("expected 2..96 compute threads per EPYC socket")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"runtime"))
        from cores import choose as pick
        ids = pick(2*args.epyc_threads)
        args.masks = [ids[::2], ids[1::2]]
    for lane, mask in enumerate(args.masks):
        print(f"lane {lane} CPU list", ",".join(map(str, mask)), file=sys.stderr)
    rows = experiment(args.binary, args.prefixes, args.weights, args.masks, args.steps, args.out.parent,
                      copy_lane=args.copy_lane)
    duet.save(rows, args.out)


if __name__ == "__main__":
    main()
