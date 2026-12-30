"""Four-client streaming benchmark against a private, local text endpoint.

Every rate is computed from the client's monotonic clock. Saves token counts
and timing, never credentials or returned text. Requires per-token timings
and slots. The shared interval ends at the earliest last generated token.
"""

import argparse
import bisect
import concurrent.futures
import hashlib
import http.client
import itertools
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path

from source import require


def percentile(rows, p):
    return sorted(rows)[math.ceil(len(rows) * p) - 1]


def get(port, auth, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.request("GET", path, headers={"Authorization": auth})
        with c.getresponse() as r:
            require(r.status == 200, f"unavailable {path} ({r.status})")
            return json.load(r)
    finally:
        c.close()


def rate(events, a, b):
    def count(t):
        i = bisect.bisect_right(events, [t, 2**32])
        return events[i - 1][1] if i else 0

    return (count(b) - count(a)) / (b - a) if b > a else None


def stream(port, auth, barrier, start, ordinal, prompt, o, seed, delay):
    data = {
        "model": o.alias,
        "messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
        "timings_per_token": True,
        "max_tokens": o.limit,
        "top_p": 0.95,
        "temperature": 0 if o.fixed else 0.45,
        "seed": seed,
    }
    if o.budget is not None:
        data["reasoning_budget"] = o.budget
    if o.fixed:
        data.update(cache_prompt=False, ignore_eos=True)
    if o.pin:
        data["id_slot"] = ordinal
    if getattr(o, "scopes", None):
        data["prompt_cache_key"] = o.scopes[ordinal]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=650)
    body = json.dumps(data).encode("utf-8")
    events = []
    body_events = []
    visible = hashlib.sha256()
    counters = {}
    first_text = None
    forced_close = None
    budget = None
    finish = None
    done = False
    usage = {}
    first_piece = None
    try:
        barrier.wait(timeout=10)
        if delay:
            time.sleep(delay)
        sent = time.perf_counter() - start[0]
        c.request(
            "POST",
            "/v1/chat/completions",
            body,
            headers={
                "Content-Type": "application/json",
                "Authorization": auth,
                "Connection": "close",
            },
        )
        with c.getresponse() as r:
            require(r.status == 200, f"bad response ({r.status})")
            for line in r:
                now = time.perf_counter() - start[0]
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    done = True
                    break
                obj = json.loads(raw)
                require("error" not in obj, "stream failed")
                usage = obj.get("usage") or usage
                t = obj.get("timings") or {}
                forced_close = t.get("forced_close", forced_close)
                budget = t.get("reasoning_budget", budget)
                n = t.get("predicted_n")
                if n is not None and n > 0 and (not events or n > events[-1][1]):
                    events.append([now, n])
                    if "body_n" in t:
                        counters = {k: t[k] for k in ("body_n", "thinking_n", "cache_n")}
                        body_events.append([now, t["body_n"]])
                for choice in obj.get("choices", []):
                    d = choice.get("delta") or {}
                    if d.get("content"):
                        visible.update(d["content"].encode("utf8"))
                        if first_text is None:
                            first_text = now
                    if d.get("content") and getattr(o, "capture", None) is not None:
                        o.capture[ordinal].append(d["content"])
                    if (d.get("content") or d.get("reasoning_content")) and first_piece is None:
                        first_piece = now
                    finish = choice.get("finish_reason") or finish
            end = time.perf_counter() - start[0]
    finally:
        c.close()
    require(
        done and len(events) >= 2 and first_piece is not None and finish in ("length", "stop"),
        f"client {ordinal}: incomplete SSE stream, events={len(events)}, finish={finish}",
    )
    n = usage.get("completion_tokens")
    require(n == events[-1][1] and (not o.fixed or n == o.limit), "token count mismatch")
    if o.budget is not None:
        require(budget == o.budget, "reasoning budget not acknowledged")
    gaps = [1000 * (t - s) / (b - a) for (s, a), (t, b) in itertools.pairwise(events)]
    t0, n0 = events[0]
    last = events[-1][0]
    if counters:
        require(
            all(type(v) is int and v >= 0 for v in counters.values())
            and counters["body_n"] + counters["thinking_n"] <= n
            and counters["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"]
            and counters["thinking_n"] == usage["completion_tokens_details"]["reasoning_tokens"]
            and counters["cache_n"] < usage["prompt_tokens"],
            "invalid token accounting",
        )
        counters.update(body_e2e_tps=counters["body_n"] / (end - sent), body_events=body_events)
    return {
        **counters,
        "client": ordinal,
        "visible_sha256": visible.hexdigest(),
        "prompt": usage["prompt_tokens"],
        "completion": n,
        "seed": seed,
        "sent": sent,
        "finish": finish,
        "end": end,
        "first": t0,
        "last": last,
        "ttft_s": t0 - sent,
        "first_piece_s": first_piece - sent,
        "first_content_s": None if first_text is None else first_text - sent,
        "first_content": first_text,
        "after_content_tps": rate(events, first_text, last) if first_text is not None else None,
        "forced_close": forced_close,
        "reasoning_budget": budget,
        "decode_tps": (n - n0) / (last - t0),
        "e2e_tps": n / (end - sent),
        "p95_gap_ms": percentile(gaps, 0.95),
        "max_gap_ms": max(gaps),
        "events": events,
    }


def trial(o, auth, prompts, seed):
    jobs = len(prompts)
    require(len(get(o.port, auth, "/slots")) >= jobs, "insufficient slots")
    require(not any(x.get("is_processing") for x in get(o.port, auth, "/slots")), "other traffic")
    start = []
    barrier = threading.Barrier(jobs + 1, action=lambda: start.append(time.perf_counter()))
    delays = o.delays or ([0, 1.5, 3.5, 6.0] if o.kind == "stagger" else [0] * jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        fs = [
            pool.submit(stream, o.port, auth, barrier, start, i, p, o, seed + i, delays[i])
            for i, p in enumerate(prompts)
        ]
        barrier.wait(timeout=10)
        peak = 0
        while not all(f.done() for f in fs):
            peak = max(peak, sum(1 for x in get(o.port, auth, "/slots") if x.get("is_processing")))
            time.sleep(0.1)
        rows = [f.result() for f in fs]
    a = max(x["first"] for x in rows)
    b = min(x["last"] for x in rows)
    elapsed = max(x["end"] for x in rows) - min(x["sent"] for x in rows)
    for x in rows:
        x["overlap_tps"] = rate(x["events"], a, b)
    visible_start = max(x["first_content"] or math.inf for x in rows)
    for row in rows:
        row["visible_overlap_tps"] = rate(row["events"], visible_start, b)
        if "body_events" in row:
            row["body_overlap_tps"] = rate(row["body_events"], visible_start, b)
    valid = b > a and peak == jobs
    passed = valid and all(x["overlap_tps"] >= 100 for x in rows)
    print(
        "active",
        peak,
        "n",
        [r["completion"] for r in rows],
        "common",
        round(max(0, b - a), 3),
        "simultaneous",
        [round(x["overlap_tps"] or 0, 2) for x in rows],
        "decode",
        [round(x["decode_tps"], 2) for x in rows],
        "ttft",
        [round(x["ttft_s"], 3) for x in rows],
        flush=True,
    )
    return {
        "rows": rows,
        "elapsed_s": elapsed,
        "overlap_s": max(0, b - a),
        "visible_overlap_s": max(0, b - visible_start),
        "peak": peak,
        "aggregate_e2e": sum(x["completion"] for x in rows) / elapsed,
        "overlap_valid": valid,
        "all_four_100": jobs == 4 and passed,
    }


def authorization(key):
    require(not key.is_symlink() and key.is_file(), "invalid key path")
    if os.name == "posix":
        require(
            not key.stat().st_mode & 0o077 and key.stat().st_uid == os.getuid(),
            "expected an owner-only key",
        )
    return "Bearer " + key.read_text(encoding="ascii").strip()


def main(o):
    os.umask(0o077)
    require(
        1024 <= o.port <= 65535 and 8 <= o.limit <= 65536 and 1 <= o.runs <= 50,
        "invalid configuration",
    )
    if o.result.exists():
        raise FileExistsError(o.result)
    if o.delays is not None:
        require(
            len(o.delays) == o.clients
            and min(o.delays) == 0
            and all(math.isfinite(x) and 0 <= x <= 600 for x in o.delays),
            "provide a nonnegative start delay per client, with at least one zero",
        )
    require(o.budget is None or -1 <= o.budget <= o.limit, "invalid reasoning budget")
    auth = authorization(o.key_file)
    workload = json.loads(o.questions.read_text(encoding="utf-8"))
    stride = o.clients if o.kind == "daily" else 0
    count = o.clients + stride * (o.runs - 1)
    questions = workload[o.kind][:count]
    require(
        len(questions) == count and (not stride or len(set(questions)) == count),
        "wrong prompt count",
    )
    require(o.alias in [m["id"] for m in get(o.port, auth, "/v1/models")["data"]], "wrong model")
    rows = [
        trial(o, auth, questions[stride * i : stride * i + o.clients], 770 + i * 4)
        for i in range(o.runs)
    ]
    meta = {
        "model": o.alias,
        "kind": o.kind,
        "limit": o.limit,
        "fixed": o.fixed,
        "pin": o.pin,
        "delays": o.delays,
        "requested_budget": o.budget,
        "runs": rows,
        "mean_e2e_tps": statistics.mean(r["aggregate_e2e"] for r in rows),
    }
    if o.kind == "code":
        meta.update(corpus=workload["corpus"], source_tokens=workload["source_tokens"])
    if stride:
        meta["prompts_sha256"] = hashlib.sha256(
            json.dumps(questions, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    with o.result.open("x", encoding="ascii", newline="\n") as f:
        print(json.dumps(meta, allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument(
        "--questions",
        type=Path,
        default=Path(__file__).resolve().parent / "data/prompts.json",
    )
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument(
        "--kind", choices=["chat", "fresh", "stagger", "code", "routine", "daily"], default="chat"
    )
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--clients", type=int, default=4, choices=range(1, 5))
    p.add_argument("--runs", type=int, default=3)
    p.add_argument(
        "--budget", type=int, help="Sonata reasoning budget, -1 leaves thinking uncapped"
    )
    p.add_argument("--delays", type=float, nargs="+", help="per-client launch delays in seconds")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--pin", action="store_true")
    main(p.parse_args())
