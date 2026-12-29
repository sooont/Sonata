"""Four concurrent two-turn code chats plus a full replay of the very same follow-ups.

Uses the real visible text from the first response, held in memory only.
Each trial has fresh cache scopes. Only numeric timing and token metadata persist.
"""

import argparse
import json
import os
import secrets
from pathlib import Path

from bench_http import authorization, trial
from source import require

BRIEF = [
    "先用三句话给出结论，先不展开测试代码。",
    "First give a summary in at most four sentences, without test code.",
    "先写一个四句话的摘要，暂时不展开细节。",
    "Start with the two main conclusions in four sentences or less.",
]
FOLLOW = [
    "把刚才的第一个边界改写成一个最小测试用例，包括预期结果，控制在十行以内。",
    "Give a minimal regression test for the first issue you identified. Include one assertion.",
    "刚才提到的同步点如何测量？只写出三个可以在开发机上执行的步骤。",
    "Sketch a quick benchmark for the first suggestion. Include a control and one metric.",
]


def main(o):
    os.umask(0o077)
    require(
        1024 <= o.port <= 65535 and 1 <= o.runs <= 50 and 128 <= o.limit <= 8192, "invalid options"
    )
    auth = authorization(o.key_file)
    w = json.loads(o.questions.read_text(encoding="utf-8"))
    first = [p + "\n\n" + q for p, q in zip(w["code"][:4], BRIEF, strict=True)]
    require(len(set(first)) == 4, "four distinct code prompts required")
    o.pin, o.fixed, o.kind, o.delays = True, False, "code", None
    records = {name: [] for name in ("source", "follow", "cold")}
    paths = {k: o.result.with_name(o.result.name + k + ".json") for k in records}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("use a fresh result prefix")
    for i in range(o.runs):
        o.capture = [[] for _ in first]
        o.scopes = [secrets.token_hex(24) for _ in first]
        seed = 4370 + i * 8
        source = trial(o, auth, first, seed)
        texts = ["".join(row) for row in o.capture]
        o.capture = None
        require(all(s.strip() for s in texts), "missing first response")
        second = [
            [
                {"role": "user", "content": p},
                {"role": "assistant", "content": s},
                {"role": "user", "content": q},
            ]
            for p, s, q in zip(first, texts, FOLLOW, strict=True)
        ]
        follow = trial(o, auth, second, seed + 4)
        o.scopes = None
        cold = trial(o, auth, second, seed + 4)
        for a, b, c in zip(source["rows"], follow["rows"], cold["rows"], strict=True):
            require(
                a["cache_n"] == c["cache_n"] == 0 and b["cache_n"] > 0,
                "unexpected prefix hit or miss",
            )
            require(b["prompt"] == c["prompt"], "different input sizes")
        for key, record in zip(records, (source, follow, cold), strict=True):
            records[key].append(record)
    for key, runs in records.items():
        data = {
            "kind": o.kind,
            "turn": key,
            "limit": o.limit,
            "pin": o.pin,
            "fixed": o.fixed,
            "model": o.alias,
            "requested_budget": o.budget,
            "corpus": w["corpus"],
            "source_tokens": w["source_tokens"],
            "runs": runs,
        }
        with paths[key].open("x", encoding="ascii", newline="\n") as f:
            print(json.dumps(data, allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path, help="new file prefix for three records")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--limit", type=int, default=1024)
    p.add_argument("--budget", type=int)
    main(p.parse_args())
