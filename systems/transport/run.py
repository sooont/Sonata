"""Run a selected two-socket topology. The output contains no machine names."""
from argparse import ArgumentParser
import csv
from io import StringIO
from pathlib import Path
import random
import subprocess


def cases(round_id, cpus, devices):
    a, b, c, d = cpus
    tasks = []
    if devices:
        tasks += [["pr_links", "h2d", n, card, round_id] for n in (a, b) for card in devices]
        tasks += [["pr_links", mode, n, card, round_id, devices[1-i]]
                  for mode in ("p2p", "staged") for n in (a, b)
                  for i, card in enumerate(devices)]
    tasks += [["pr_host", "copy", x, y, round_id] for x, y in [(a, b), (b, a), (a, a), (b, b)]]
    tasks += [["pr_host", "bounce", x, y, round_id] for x, y in
              [(b, c), (c, b), (b, d), (d, b), (a, b), (b, a)]]
    random.Random(47+round_id).shuffle(tasks)
    return tasks


def topology(cpus):
    if len(set(cpus)) != 4 or not all(0 <= cpu < 1024 for cpu in cpus):
        raise ValueError("expected four distinct physical CPUs")
    roots = [Path(f"/sys/devices/system/cpu/cpu{cpu}") for cpu in cpus]
    groups = [(p/"cache/index3/shared_cpu_list").read_text().strip() for p in roots]
    nodes = [next(p.glob("node[0-9]*")).name for p in roots]
    if nodes[0] == nodes[1] or len(set(nodes[1:])) != 1:
        raise ValueError("A must be on a different NUMA node from B,C,D")
    if groups[1] != groups[2] or groups[1] == groups[3]:
        raise ValueError("B and C must share an L3, D must use another L3")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory with pr_host and optionally pr_links")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", nargs=4, type=int, metavar=("A", "B", "C", "D"), required=True)
    parser.add_argument("--gpus", nargs=2, type=int, help="two CUDA ordinals with peer access")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    topology(args.cpus)
    if not 1 <= args.rounds <= 1024:
        parser.error("expected 1..1024 rounds")
    if args.gpus and (min(args.gpus) < 0 or len(set(args.gpus)) != 2):
        parser.error("expected two distinct CUDA ordinals")
    header = None
    with args.output.open("x", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        for i in range(args.rounds):
            for name, *values in cases(i, args.cpus, args.gpus):
                command = [str((args.build/name).resolve()), *map(str, values)]
                data = subprocess.check_output(command, timeout=90, text=True)
                rows = list(csv.reader(StringIO(data)))
                if not rows or len(rows) < 3 or header and header != rows[0]:
                    raise ValueError(f"invalid output from {name}")
                if not header:
                    header = rows[0]
                    writer.writerow(header)
                writer.writerows(rows[1:])
                f.flush()


if __name__ == "__main__":
    main()
