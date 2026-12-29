"""Single-client numeric evaluation of a speed-qualified worker and matched controls.

Use the pinned public GSM8K test JSONL. Requests contain only the question
and formatting instruction. Nothing generated, including model reasoning,
is persisted. The primary metric requires a complete numeric reply.
"""

import argparse
import hashlib
import http.client as http
import json
import os
import re
import time
from decimal import Decimal
from pathlib import Path

from bench_http import get
from source import require

REV = "3101c7d5072418e28b9008a6636bde82a006892c"
DIGEST = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
SUFFIX = "Solve the problem. Return only the final answer as a number, without any words or units."
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def sample(count):
    require(1 <= count <= 1319, "invalid sample size")

    def key(i):
        return hashlib.sha256(f"PocketRoute GSM8K v1 {i}".encode("ascii")).digest()

    return sorted(range(1319), key=key)[:count]


def score(reply, target, complete):
    require(NUMBER.fullmatch(target), "non-numeric label")

    def value(text):
        return Decimal(text.replace(",", ""))

    answer = value(target)
    text = reply.strip()
    strict = bool(NUMBER.fullmatch(text))
    values = NUMBER.findall(text)
    last = bool(values and value(values[-1]) == answer)
    return {
        "nonempty": bool(text),
        "numeric": strict,
        "exact": bool(complete and strict and last),
        "last_number_match": bool(complete and last),
    }


def summarize(items):
    fields = ["exact", "last_number_match", "numeric", "nonempty", "forced", "stopped"]
    return {
        "n": len(items),
        **{
            k: (sum(r[k] for r in items) if all(r[k] is not None for r in items) else None)
            for k in fields
        },
        "tokens": sum(r["tokens"] for r in items),
    }


def call(o, key, prompt, i):
    payload = {
        "model": o.alias,
        "messages": [{"role": "user", "content": prompt + "\n\n" + SUFFIX}],
        "temperature": 0,
        "seed": 10000 + i,
        "stream": False,
        "timings_per_token": True,
        "max_tokens": o.limit,
        "reasoning_effort": "low",
        "reasoning_budget": o.budget,
    }
    if o.backend == "llama.cpp":
        # On the pinned server -1 inherits the global default. A budget
        # strictly above max_tokens cannot trigger before the length stop.
        del payload["reasoning_budget"]
        payload["reasoning_budget_tokens"] = o.budget if o.budget >= 0 else o.limit + 1
    if o.slot is not None:
        payload["id_slot"] = o.slot
    c = http.HTTPConnection("127.0.0.1", o.port, timeout=1600)
    try:
        c.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        with c.getresponse() as f:
            require(f.status == 200, f"worker returned {f.status}, sample index {i}")
            response = json.load(f)
        choice = response["choices"][0]
        body = choice["message"].get("content") or ""
        stop = choice["finish_reason"] == "stop"
        require(stop or choice["finish_reason"] == "length", "unrecognized termination")
        t = response["timings"]
        if o.backend in ("sonata", "pocketroute"):
            require(t["reasoning_budget"] == o.budget, "wrong reasoning policy")
        else:
            require(t["predicted_n"] == response["usage"]["completion_tokens"], "wrong count")
        meta = {
            "index": i,
            "tokens": response["usage"]["completion_tokens"],
            "forced": t.get("forced_close"),
            "stopped": stop,
        }
        return body, meta
    finally:
        c.close()


def evaluate(o):
    os.umask(0o077)
    require(
        1024 <= o.port <= 65535 and 32 <= o.limit <= 4096 and -1 <= o.budget <= o.limit,
        "invalid settings",
    )
    raw = o.data.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "wrong test file")
    data = [json.loads(line) for line in raw.splitlines()]
    require(len(data) == 1319 and not o.result.exists(), "unexpected input or destination")
    key = o.key_file
    require(not key.is_symlink() and key.is_file(), "invalid key file")
    if os.name == "posix":
        require(
            key.stat().st_uid == os.getuid() and not key.stat().st_mode & 0o077,
            "key must be owner-only",
        )
    secret = key.read_text(encoding="ascii").strip()
    rows = []
    for index in sample(o.count):
        if o.idle_only:
            while any(
                slot.get("is_processing") for slot in get(o.port, "Bearer " + secret, "/slots")
            ):
                time.sleep(2)
        question = data[index]
        body, meta = call(o, secret, question["question"], index)
        target = question["answer"].rsplit("#### ", 1)[1].strip()
        rows.append({**meta, **score(body, target, meta["stopped"])})
        if len(rows) % 10 == 0:
            print(summarize(rows), flush=True)
    report = {
        "dataset": "GSM8K",
        "backend": o.backend,
        "revision": REV,
        "sha256": DIGEST,
        "prompt_suffix": SUFFIX,
        "temperature": 0,
        "limit": o.limit,
        "budget": o.budget,
        "effort": "low",
        "summary": summarize(rows),
        "results": rows,
    }
    with o.result.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(report, allow_nan=False), file=f)
    print("done", report["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--key-file", required=True, type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--slot", type=int)
    p.add_argument(
        "--idle-only",
        action="store_true",
        help="defer the next question while other requests are active",
    )
    p.add_argument("--backend", choices=("sonata", "pocketroute", "llama.cpp"), default="sonata")
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--budget", type=int, default=96)
    evaluate(p.parse_args())
