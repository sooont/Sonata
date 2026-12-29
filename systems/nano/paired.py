"""Paired strict accuracy from two runs of numeric_eval.py."""

import argparse
import json
import math
from pathlib import Path

from numeric_eval import DIGEST, REV, SUFFIX, sample, summarize
from source import require


def validate(d):
    rows = d["results"]
    require(
        d["dataset"] == "GSM8K"
        and d["revision"] == REV
        and d["sha256"] == DIGEST
        and d["prompt_suffix"] == SUFFIX,
        "unrecognized evaluation",
    )
    require([x["index"] for x in rows] == sample(len(rows)), "wrong question order")
    require(summarize(rows) == d["summary"], "mismatched totals")
    for r in rows:
        require(
            type(r["exact"]) is bool
            and 0 < r["tokens"] <= d["limit"]
            and (not r["exact"] or (r["stopped"] and r["numeric"] and r["last_number_match"])),
            "invalid score",
        )
    return rows


def compare(a, b, policy=False):
    for k in ("temperature", "limit", "effort"):
        require(a[k] == b[k], f"mismatched {k}")
    if not policy:
        require(a["budget"] == b["budget"], "use --policy for different budgets")
    left, right = validate(a), validate(b)
    require(len(left) == len(right), "different sample sizes")
    pairs = list(zip(left, right, strict=True))
    gained = sum(not x["exact"] and y["exact"] for x, y in pairs)
    lost = sum(x["exact"] and not y["exact"] for x, y in pairs)
    changed = gained + lost
    # Two-sided conditional binomial calculation on discordant pairs.
    p = min(
        1.0, 2 * sum(math.comb(changed, i) for i in range(min(gained, lost) + 1)) / (1 << changed)
    )
    return {
        "n": len(left),
        "before": a["summary"]["exact"],
        "after": b["summary"]["exact"],
        "gained": gained,
        "lost": lost,
        "delta_pp": 100 * (gained - lost) / len(left),
        "paired_p": p,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--policy", action="store_true")
    o = p.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in (o.before, o.after)]
    print(json.dumps(compare(*records, policy=o.policy), allow_nan=False))
