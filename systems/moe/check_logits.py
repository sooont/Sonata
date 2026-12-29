"""Check every teacher-forced decode row against the corresponding baseline.

Inputs are aggregate numerical reports. Reading them requires no model, GPU,
or third-party Python modules. Use --allow-difference for a historical error.
"""

import argparse
import json
import math
from pathlib import Path

WIDTH = 129280


def check(records):
    if not records or records[0]["mode"] != "off":
        raise ValueError("missing reference")
    steps = len(records[0]["us"])
    if not 1 <= steps <= 512:
        raise ValueError("invalid number of steps")
    summary = {}
    for record in records:
        mode = record["mode"]
        if mode in summary or mode.removesuffix("-trace") not in (
            "off",
            "graph",
            "join",
        ):
            raise ValueError("duplicate or unknown mode")
        times, rows = record["us"], record["metrics"]
        if len(times) != steps or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("missing or invalid step time")
        if len(rows) != steps * 2:
            raise ValueError("incomplete rows")
        for index, row in enumerate(rows):
            if (row["step"], row["row"]) != divmod(index, 2):
                raise ValueError("unexpected step or batch index")
            diff = row["different"]
            if (
                type(diff) is not int
                or not 0 <= diff <= WIDTH
                or type(row["top1_same"]) is not bool
            ):
                raise ValueError("invalid count or top1 flag")
            for key in ("relative_l2", "max_abs"):
                v = row[key]
                if not math.isfinite(v) or v < 0 or (v == 0) != (diff == 0):
                    raise ValueError("inconsistent numerical metrics")
            if diff == 0 and not row["top1_same"]:
                raise ValueError("unexpected top1 mismatch on equal values")
        summary[mode] = {
            "different": sum(r["different"] for r in rows),
            "values": steps * 2 * WIDTH,
            "top1_equal": sum(r["top1_same"] for r in rows),
            "rows": len(rows),
            "max_l2": max(r["relative_l2"] for r in rows),
        }
    if not {"graph", "join"} <= summary.keys() or summary["off"]["different"]:
        raise ValueError("incomplete comparison")
    return summary


def read(path):
    with path.open(encoding="utf8") as f:
        return check([json.loads(line) for line in f])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "summary",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "data/hybrid-fma.ndjson",
    )
    p.add_argument("--allow-difference", action="store_true")
    args = p.parse_args()
    table = read(args.summary)
    for mode, row in table.items():
        print(
            f"{mode:12} {row['different']}/{row['values']} unequal, "
            f"top1 matches {row['top1_equal']}/{row['rows']}, "
            f"max relative L2 {row['max_l2']:.9g}"
        )
    if not args.allow_difference and any(s["different"] for s in table.values()):
        raise SystemExit("numerical mismatch")


if __name__ == "__main__":
    main()
