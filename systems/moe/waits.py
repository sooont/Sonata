"""Decompose layer medians using the actual trial at the median, in milliseconds."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

if __package__:
    from . import report
else:
    import report


FIELDS = ["host_start_us", "cpu_us", "pack_submit_us", "join_us", "tail_us"]


def decompose(rows):
    """For odd repeats select one entire trial per lane, layer and schedule."""
    study = report.summarize(rows, strict=True)
    groups = defaultdict(list)
    for r in rows:
        case = (r["layout"], r["mode"], r.get("host_plan", "graph"))
        lane, layer = int(r["lane"]), int(r["layer"])
        report.check(int(r["host_rows"]) > 0, "requires an active CPU branch")
        times = [float(r[f]) for f in FIELDS]
        total = float(r["total_us"])
        gap = total - sum(times)
        report.check(all(math.isfinite(t) and t >= 0 for t in times), "invalid component")
        # Printed inputs round at ns resolution. Small errors can have either sign.
        report.check(gap >= -0.004, "overlapping components")
        groups[case, lane, layer].append((total, int(r["iteration"]), *times, gap))
    result = {}
    for layout, mode, host, t0, t1, *_ in study["cases"]:
        case = (layout, mode, host)
        for lane, target in enumerate((t0, t1)):
            actual = [sorted(groups[case, lane, layer])[study["reps"]//2]
                      for layer in range(study["layers"])]
            sums = [sum(col)/1000 for col in zip(*actual)]
            report.check(math.isclose(sums[0], target), "different total")
            result[case, lane] = (sums[0], sums[2:], [t[0] for t in actual])
    return result


def compare(data, before, after):
    pairs = [(x, y) for lane in (0, 1)
             for x, y in zip(data[before, lane][2], data[after, lane][2])]
    return sum(y < x for x, y in pairs), len(pairs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, nargs="+")
    args = cli.parse_args()
    for path in args.input:
        print(path.name)
        data = decompose(report.read(path))
        print("layout   mode      plan    lane   total  before     CPU   reply    join    tail     gap")
        for (case, lane), (total, sums, _) in data.items():
            layout, mode, host = case
            print(f"{layout:<8} {mode:<9} {host:<6} {lane:>5d} " +
                  " ".join(f"{t:7.3f}" for t in [total, *sums]))
        ref = ("dense", "serial", "graph")
        async_full = ("dense", "stream", "graph")
        mapped = ("mapped", "stream", "graph")
        fence = ("mapped", "stream", "fence")
        flow = ("mapped", "stream", "flow")
        for x, y in [(ref, async_full), (async_full, mapped), (ref, mapped), (fence, flow)]:
            if (x, 0) in data and (y, 0) in data:
                wins, n = compare(data, x, y)
                print(f"{'/'.join(x)} -> {'/'.join(y)}  faster lane-layer medians {wins}/{n}")


if __name__ == "__main__":
    main()
