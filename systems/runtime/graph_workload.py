"""Reproduce the four-client DeepSeek workload against one local server at a time."""

import argparse
import json
from pathlib import Path

import bench4


def review_requests():
    source = (Path(__file__).resolve().parents[1] / "moe/worker.hpp").read_text(
        encoding="utf8"
    )
    prompts = [
        "请逐段评审这份 C++ 任务队列。解释发布与完成之间的可见性，列出关键的 happens-before 关系并给出两个测试。",
        "Review this worker implementation for production use. Walk through the idle protocol, propose a stress test, and give a short code example.",
        "我在排查多线程推理中的长尾。请按调用顺序解释这段 C++，分析线程唤醒、缓存行竞争和异常传播，并给出改进建议。",
        "We need a regression test suite for this C++ queue. Explain the contract, cover shutdown and ticket wraparound, and write a minimal test.",
    ]
    return [f"{p}\n\n```cpp\n{source}\n```" for p in prompts]


def cases(block=0, repeats=3, limit=384, review=True):
    # The fixed arm removes request placement as a variable. The ordinary
    # requests retain the gateway's actual scheduling and allow natural EOS.
    for i in range(repeats):
        j = block * repeats + i
        yield {
            "kind": "chat",
            "limit": limit,
            "seed": 746 + 53 * j,
            "fixed_work": True,
            "pin_slots": True,
        }
        yield {
            "kind": "fresh",
            "limit": limit,
            "seed": 845 + 53 * j,
            "fixed_work": False,
            "pin_slots": False,
        }
    if review:
        yield {
            "kind": "review",
            "limit": limit,
            "seed": 1093 + 53 * block,
            "fixed_work": False,
            "pin_slots": False,
        }


def warmup(port, tag):
    bench4.Q["prep"] = bench4.Q["stagger"]
    return bench4.trial(port, "prep", 128, width=4, tag=tag, seed=2813, fixed_work=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--model", default="ds41")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=384)
    parser.add_argument("--skip-review", action="store_true")
    parser.add_argument(
        "--control", action="store_true", help="add untimed single-slot decode"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 128 <= args.limit <= 8192:
        parser.error("check port and generation limit")
    if not 1 <= args.repeats <= 100 or not 0 <= args.block <= 1000:
        parser.error("check repeats and block number")
    bench4.alias = args.model
    bench4.Q["review"] = review_requests()
    with args.output.open("x", encoding="utf8") as output:
        warmup(args.port, args.tag)
        if args.control:
            bench4.trial(
                args.port,
                "coldcontext",
                64,
                width=1,
                seed=1827,
                tag=args.tag,
                fixed_work=True,
                pin_slots=True,
            )
        for case in cases(args.block, args.repeats, args.limit, not args.skip_review):
            trial, _ = bench4.trial(args.port, width=4, tag=args.tag, **case)
            trial["block"] = args.block
            print(json.dumps(trial, separators=(",", ":")), file=output, flush=True)


if __name__ == "__main__":
    main()
