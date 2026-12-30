"""Offline, graph-replayed route calibration using independent four-way conversations.

Only a fixed calibration corpus is read. No endpoint is opened. Stop each group
when its first client finishes, keeping exactly the simultaneous decode steps.
Discard token ids, responses and step-level route ids after aggregation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from cohorts import FORMAT, distribution
from engine import Model
from sampling import Nucleus
from serve import tick
from source import MANIFEST, require
from worker import CHAT, Request, Scheduler, Vocabulary

DATA = Path(__file__).with_name("data")
STEPS = 512


def corpus(path, held_out):
    data = json.loads(path.read_text(encoding="utf-8"))
    parts = ("rank", "validate")
    require(set(data) == set(parts), "expected rank and validate splits")
    seen = {x.strip() for x in held_out}
    for key in parts:
        rows = data[key]
        require(
            isinstance(rows, list) and 4 <= len(rows) <= 64 and len(rows) % 4 == 0,
            "provide one to sixteen four-way groups per split",
        )
        for prompt in rows:
            require(
                isinstance(prompt, str) and prompt.strip() and prompt.strip() not in seen,
                "empty, repeated or held-out calibration prompt",
            )
            seen.add(prompt.strip())
    return data


class DecodeRows:
    """All writes, including the cursor increment, are part of graph replay."""

    def __init__(self, include_prefill=False):
        self.buffers = {}
        self.include_prefill = include_prefill
        self.prompts = {}

    def __call__(self, block, ids):
        if ids.shape != (4, 10):
            if self.include_prefill:
                require(
                    ids.ndim == 2 and ids.shape[0] > 4 and ids.shape[1] == 10,
                    "unexpected non-prefill routing batch",
                )
                self.prompts.setdefault(block, []).append(ids.clone())
            return
        if block not in self.buffers:
            self.buffers[block] = (
                ids.new_empty((STEPS, 4, 10)),
                torch.zeros(1, dtype=torch.long, device=ids.device),
            )
        rows, index = self.buffers[block]
        rows.index_copy_(0, index, ids.unsqueeze(0))
        index.add_(1)

    def take_prompts(self, lengths):
        """Count each live prompt position once, with no window padding."""
        require(len(self.prompts) == 28 and len(lengths) == 4, "incomplete prompt trace")
        out = {}
        for block, rows in self.prompts.items():
            require([len(a) for a in rows] == lengths, "missing or duplicate prompt route")
            ids = np.concatenate([a.cpu().numpy() for a in rows])
            require(
                ids.min() >= 0
                and ids.max() < 512
                and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
                "invalid prompt routes",
            )
            out[str(block)] = np.bincount(ids.reshape(-1), minlength=512)
        self.prompts.clear()
        return out

    def take(self, steps):
        require(0 < steps <= STEPS and len(self.buffers) == 28, "incomplete four-way trace")
        # Routing may run on a different device and a different stream.
        devices = {rows.device for rows, _ in self.buffers.values() if rows.is_cuda}
        for device in devices:
            torch.cuda.synchronize(device)
        result = {}
        for k, (rows, index) in self.buffers.items():
            require(index.item() == steps, "missing or duplicate graph samples")
            result[str(k)] = rows[:steps].cpu().numpy().copy()
            index.zero_()
        for device in devices:
            torch.cuda.synchronize(device)
        return result


def summarize(groups, texts, prefill=None):
    counts, hist = {}, {}
    stats = {}
    for name, sets in groups.items():
        require(len(sets) == len(texts[name]) // 4 and sets, "unexpected group count")
        sizes = []
        for group in sets:
            require(set(group) == set(groups["rank"][0]), "inconsistent routed blocks")
            n = len(next(iter(group.values())))
            require(0 < n <= STEPS and all(len(x) == n for x in group.values()), "unequal steps")
            sizes.append(n)
        stats[name] = {
            "steps": sizes,
            "prompts_sha256": hashlib.sha256(
                json.dumps(texts[name], ensure_ascii=False).encode()
            ).hexdigest(),
        }
    for k in groups["rank"][0]:
        rank = np.concatenate([x[k] for x in groups["rank"]])
        validation = np.concatenate([x[k] for x in groups["validate"]])
        visits = np.bincount(rank.reshape(-1), minlength=512)
        if prefill:
            # Same weight for a route before and after the first output.
            # Validation prompt counts remain diagnostic only.
            visits = visits + prefill["rank"][k]
        counts[k] = visits.tolist()
        hist[k] = distribution(visits, validation)
    result = {
        "format": FORMAT,
        "revision": MANIFEST["revision"],
        "kind": "route_rank",
        "observed_on": "route_validation",
        "samples": sum(stats["validate"]["steps"]),
        "splits": stats,
        "counts": counts,
        "histogram": hist,
    }
    if prefill:
        result["kind"] = "route_joint_rank"
        result["observed_on"] = "route_joint_validation"
        result["prefill"] = {}
        for label in ("rank", "validate"):
            require(set(prefill[label]) == set(counts), "missing prefill blocks")
            sizes = {int(x.sum()) for x in prefill[label].values()}
            require(len(sizes) == 1 and min(sizes) > 0 and min(sizes) % 10 == 0, "bad row totals")
            stats[label]["prefill_tokens"] = min(sizes) // 10
            result["prefill"][label] = {k: v.tolist() for k, v in prefill[label].items()}
    return result


def collect(model, vocab, texts, include_prefill=False):
    recorder = DecodeRows(include_prefill)
    prefill = {"rank": {}, "validate": {}} if include_prefill else None
    model.record(recorder)
    groups = {}
    try:
        with model.context(4, 2048, 2048, True) as ctx:
            app = Scheduler(4, 2048, vocab, "nano", 256, Nucleus(128))
            seed = 19830
            for key in ("rank", "validate"):
                groups[key] = []
                for start in range(0, len(texts[key]), 4):
                    for prompt in texts[key][start : start + 4]:
                        job = Request(
                            app,
                            CHAT,
                            {
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": 1024,
                                "temperature": 0.45,
                                "top_p": 0.95,
                                "seed": seed,
                            },
                        )
                        seed += 1
                        require(4 < len(job.prompt) <= model.cap, "need one unchunked prompt")
                        require(app.assign(job), "no free slot")
                    lengths = [len(job.prompt) for job in app.jobs]
                    tick(app, ctx, app.batch(), model.cap)
                    steps = 0
                    while all(app.jobs) and steps < STEPS:
                        tick(app, ctx, app.batch(), model.cap)
                        steps += 1
                    groups[key].append(recorder.take(steps))
                    if prefill:
                        for k, row in recorder.take_prompts(lengths).items():
                            prefill[key][k] = prefill[key].get(k, 0) + row
                    for job in app.jobs:
                        if job:
                            app.finish(job)
                    print(key, start // 4, steps, flush=True)
    finally:
        model.record(None)
    return summarize(groups, texts, prefill)


@torch.inference_mode()
def main(o):
    os.umask(0o077)
    if o.result.exists():
        raise FileExistsError(o.result)
    daily = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))["daily"]
    holdout = json.loads((DATA / "transfer_prompts.json").read_text(encoding="utf-8"))["daily"]
    texts = corpus(o.questions, daily + holdout)
    torch.backends.cuda.matmul.allow_tf32 = False
    vocab = Vocabulary(o.snapshot / "tekken.json")
    model = Model(
        o.snapshot,
        o.archive,
        o.library,
        o.devices,
        None,
        256,
        asynchronous=True,
        check=not o.trust_verified_files,
        progress=print,
        relay=len(o.devices) > 1,
        relay_router=len(o.devices) > 1,
        fused=True,
        dense_bits=4,
        lanes=True,
        wide_rows=True,
    )
    try:
        report = collect(model, vocab, texts, o.include_prefill)
    finally:
        model.close()
    with o.result.open("x", encoding="utf-8") as out:
        print(json.dumps(report, allow_nan=False), file=out)
    print("verified", report["samples"], "held-out calibration steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    p.add_argument("--questions", type=Path, default=DATA / "route_prompts.json")
    p.add_argument(
        "--include-prefill",
        action="store_true",
        help="rank using all valid prompt positions as well as simultaneous decode",
    )
    p.add_argument("--trust-verified-files", action="store_true")
    main(p.parse_args())
