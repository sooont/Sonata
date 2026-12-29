"""Portable SSE comparison when an engine has no per-token counters.

Launch one to four requests on loopback. Observe output overlap from actual
reasoning or text chunks. Count tokens only from usage. There is no mapping
from SSE chunks to token counts, so no decode TPS is estimated from events.
"""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import statistics
import threading
import time
from pathlib import Path


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def trial(o, key, prompts, number):
    start = time.perf_counter()
    barrier = threading.Barrier(len(prompts))

    def one(i, prompt):
        data = {
            "model": o.alias,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": o.effort,
            "temperature": 0.45,
            "top_p": 0.95,
            "max_tokens": o.limit,
            "seed": 770 + 4 * number + i,
        }
        if o.budget is not None:
            data["reasoning_budget"] = o.budget
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if key:
            headers["Authorization"] = "Bearer " + key
        cli = http.client.HTTPConnection("127.0.0.1", o.port, timeout=o.timeout)
        pieces = []
        visible = None
        usage = {}
        finish = None
        done = False
        cached = None
        try:
            barrier.wait(timeout=15)
            sent = time.perf_counter() - start
            cli.request("POST", "/v1/chat/completions", body, headers)
            with cli.getresponse() as res:
                check(res.status == 200, f"client {i} HTTP {res.status}")
                for raw in res:
                    stamp = time.perf_counter() - start
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    obj = json.loads(payload)
                    check("error" not in obj, "server reported a stream error")
                    usage = obj.get("usage") or usage
                    cached = (obj.get("timings") or {}).get("cache_n", cached)
                    for choice in obj.get("choices") or []:
                        finish = choice.get("finish_reason") or finish
                        fields = choice.get("delta") or {}
                        if any(
                            fields.get(k) for k in ("reasoning_content", "reasoning", "content")
                        ):
                            pieces.append(stamp)
                        if fields.get("content") and visible is None:
                            visible = stamp
                end = time.perf_counter() - start
        finally:
            cli.close()
        n = usage.get("completion_tokens")
        check(done and pieces and finish in ("length", "stop"), "incomplete stream")
        check(
            type(n) is int and 0 < n <= o.limit and type(usage.get("prompt_tokens")) is int,
            "missing or inconsistent token usage",
        )
        check(cached is None or type(cached) is int, "invalid cached count")
        return {
            "client": i,
            "sent": sent,
            "first": pieces[0],
            "last": pieces[-1],
            "end": end,
            "first_body": visible,
            "finish": finish,
            "completion": n,
            "prompt": usage["prompt_tokens"],
            "seed": data["seed"],
            "pieces": len(pieces),
            "cache_n": cached,
            "e2e_tps": n / (end - sent),
            "first_piece_s": pieces[0] - sent,
            "body_s": None if visible is None else visible - sent,
        }

    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        tickets = [pool.submit(one, i, x) for i, x in enumerate(prompts)]
        rows = [t.result() for t in tickets]
    return reduce_trial(rows)


def reduce_trial(rows):
    check(
        1 <= len(rows) <= 4 and [r["client"] for r in rows] == list(range(len(rows))),
        "invalid stream identities",
    )
    for r in rows:
        check(
            r["sent"] <= r["first"] <= r["last"] <= r["end"]
            and r["completion"] > 0
            and abs(r["e2e_tps"] - r["completion"] / (r["end"] - r["sent"])) < 1e-5,
            "bad request timing",
        )
        check(
            r["first_body"] is None or r["first"] <= r["first_body"] <= r["last"],
            "invalid body timestamp",
        )
    wall = max(r["end"] for r in rows) - min(r["sent"] for r in rows)
    last = min(r["last"] for r in rows)
    common = max(0.0, last - max(r["first"] for r in rows))
    visible = (
        None
        if any(r["first_body"] is None for r in rows)
        else max(0.0, last - max(r["first_body"] for r in rows))
    )
    return {
        "rows": rows,
        "span_s": wall,
        "received_overlap_s": common,
        "body_overlap_s": visible,
        "total_e2e_tps": sum(r["completion"] for r in rows) / wall,
        "min_e2e_tps": min(r["e2e_tps"] for r in rows),
        "all_four_e2e_100": len(rows) == 4
        and common > 0
        and all(r["e2e_tps"] >= 100 for r in rows),
    }


def summary(runs):
    return {
        "overlapped": sum(r["received_overlap_s"] > 0 for r in runs),
        "body_overlapped": sum((r["body_overlap_s"] or 0) > 0 for r in runs),
        "total_e2e_tps": statistics.median(r["total_e2e_tps"] for r in runs),
        "median_slowest_tps": statistics.median(r["min_e2e_tps"] for r in runs),
        "median_client_tps": [
            statistics.median(x["e2e_tps"] for x in rows)
            for rows in zip(*(r["rows"] for r in runs), strict=True)
        ],
    }


def main(o):
    os.umask(0o077)
    check(
        not o.out.exists()
        and 1024 <= o.port <= 65535
        and 8 <= o.limit <= 8192
        and 1 <= o.clients <= 4
        and 1 <= o.runs <= 20
        and o.timeout > 0,
        "invalid workload",
    )
    key = None
    if o.key_file:
        path = o.key_file
        check(
            path.is_file()
            and not path.is_symlink()
            and (
                os.name != "posix"
                or (path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077)
            ),
            "expected private key file",
        )
        key = path.read_text(encoding="ascii").strip()
        check(key and key.isprintable(), "invalid key")
    stride = o.clients if o.kind == "daily" else 0
    count = o.clients + stride * (o.runs - 1)
    prompts = json.loads(o.questions.read_text(encoding="utf-8"))[o.kind][:count]
    check(
        len(prompts) == count and (not stride or len(set(prompts)) == count),
        "insufficient or repeated prompts",
    )
    digest = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()
    runs = []
    for i in range(o.runs):
        result = trial(o, key, prompts[stride * i : stride * i + o.clients], i)
        runs.append(result)
        print(
            i,
            round(result["received_overlap_s"], 4),
            [r["prompt"] for r in result["rows"]],
            [r["completion"] for r in result["rows"]],
            [round(r["e2e_tps"], 3) for r in result["rows"]],
            flush=True,
        )
    totals = summary(runs)
    record = {
        "format": "sonata.sse.v1",
        "clients": o.clients,
        "kind": o.kind,
        "limit": o.limit,
        "requested_budget": o.budget,
        "effort": o.effort,
        "prompts_sha256": digest,
        "runs": runs,
        "summary": totals,
    }
    with o.out.open("x", encoding="utf-8", newline="\n") as out:
        print(json.dumps(record, allow_nan=False), file=out)
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("questions", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--key-file", type=Path)
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--budget", type=int)
    p.add_argument("--effort", choices=("low", "none"), default="low")
    p.add_argument("--kind", choices=("chat", "fresh", "code", "routine", "daily"), default="chat")
    p.add_argument("--timeout", type=int, default=900)
    main(p.parse_args())
