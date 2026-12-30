"""Create eight code-reading chats from the checked-in, non-generated source files."""

import argparse
import json
from pathlib import Path


def workloads(root):
    files = ["worker.py", "precision_fit.py", "calibrate.py", "history.cu"]
    docs = [f"File {f}\n" + (root / f).read_text(encoding="utf8") for f in files]
    prompts = []
    for cap in (5000, 17000):
        for i, name in enumerate(files):
            source = "\n\n".join(docs[i:] + docs[:i])[:cap].rsplit("\n", 1)[0]
            prompts.append(
                f"请阅读下面的代码节选，重点讲解 {name}。说明一个输入如何改变程序状态，举一个具体例子，列出一个适合写成单元测试的边界情况。忽略截断的后半段。\n\n{source}"
            )
    return {"daily": prompts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "nano")
    args = p.parse_args()
    args.output.write_text(
        json.dumps(workloads(args.source), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
