"""Make real, distinct code-review prompts from versioned PocketRoute files."""

import hashlib
from pathlib import Path

from source import require

FILES = (
    "fit.cu",
    "pack.py",
    "cpu_experts.cpp",
    "experts.cu",
    "cuda_exec.py",
    "codec.py",
    "source.py",
    "measure.py",
    "verify_native.py",
    "fusion.cu",
    "sampling.py",
    "dense_study.py",
)
QUESTIONS = (
    "请阅读下面的推理代码，指出两处需要验证的数值边界，并写出对应的单元测试方案。",
    "I am reviewing this inference engine. Explain two ways to check its memory safety and the trade-offs of each.",
    "这部分代码要交给新的同学维护。请按数据流顺序解释主要步骤，标出最容易产生同步等待的地方。",
    "Review the following inference code for performance. Prioritize two measurable changes and describe the controls for a fair benchmark.",
)


def questions(tok, length, count, root=None):
    require(1 <= count <= 4 and 128 <= length <= 65536, "invalid requested source length")
    root = root or Path(__file__).resolve().parent
    pieces = [f"\n--- {name} ---\n" + (root / name).read_text(encoding="utf-8") for name in FILES]
    corpus = hashlib.sha256("".join(pieces).encode("utf-8")).hexdigest()
    codec = tok.instruct_tokenizer.tokenizer
    out = []
    for i in range(count):
        at = (i * len(FILES)) // count
        code = "".join(pieces[at:] + pieces[:at])
        ids = codec.encode(code, bos=False, eos=False)
        require(len(ids) >= length, "source too short")
        source = codec.decode(ids[:length])
        text = QUESTIONS[i] + "\n\n" + source
        out.append(text)
    return out, corpus


def make_prompts(tok, length, count, root=None):
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    texts, corpus = questions(tok, length, count, root)
    out = []
    for text in texts:
        req = ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort="low")
        out.append(tok.encode_chat_completion(req).tokens)
    return out, corpus


if __name__ == "__main__":
    import argparse
    import json
    import os

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--source-tokens", type=int, default=4096)
    p.add_argument("--root", type=Path, help="directory containing the source files")
    o = p.parse_args()
    os.umask(0o077)
    tokenizer = MistralTokenizer.from_file(str(o.snapshot / "tekken.json"))
    prompts, digest = questions(tokenizer, o.source_tokens, 4, o.root)
    with o.output.open("x", encoding="utf-8", newline="\n") as f:
        print(
            json.dumps(
                {"code": prompts, "source_tokens": o.source_tokens, "corpus": digest},
                ensure_ascii=False,
            ),
            file=f,
        )
    print("corpus", digest)
