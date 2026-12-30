"""Offline checkpoint tools. All non-demo model paths are explicit."""

import argparse
import importlib.util
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

from .mistral import TextConfig, classify, inspect_path, read_config


def catalog():
    return json.loads(Path(__file__).with_name("mistral_models.json").read_bytes())


def models(argv):
    p = argparse.ArgumentParser(
        prog="sonata models", description="View measured scope by snapshot."
    )
    p.add_argument(
        "match", nargs="?", default="", help="case-insensitive name or decoder substring"
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    hits = [v for v in catalog() if args.match.lower() in (v["id"] + " " + v["decoder"]).lower()]
    if args.json:
        print(json.dumps(hits, indent=2))
        return
    print(f"{'Official repository':<59} {'Decoder':<20} Evidence")
    for row in hits:
        print(f"{row['id']:<59} {row['decoder']:<20} {row['evidence']}")
    print(
        f"{len(hits)} entries. Headers verify shapes only. Text generation excludes vision/audio."
    )


def doctor(argv):
    p = argparse.ArgumentParser(
        prog="sonata doctor", description="Check local dependencies and files."
    )
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--headers", action="store_true", help="also validate local text weight headers")
    args = p.parse_args(argv)
    if args.headers and (not args.checkpoint or not args.checkpoint.is_dir()):
        p.error("--headers needs a checkpoint directory")
    mods = {
        n: importlib.util.find_spec(n) is not None
        for n in ("torch", "safetensors", "tokenizers", "transformers", "mistral_common", "numpy")
    }
    out = {
        "python": platform.python_version(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "modules": mods,
        "cuda": [],
    }
    if mods["torch"]:
        try:
            import torch

            out["torch"] = torch.__version__
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                out["cuda"].append(
                    {
                        "id": i,
                        "name": torch.cuda.get_device_name(i),
                        "free_mib": free >> 20,
                        "total_mib": total >> 20,
                    }
                )
        except (ImportError, RuntimeError, OSError) as exc:
            out["torch_error"] = str(exc)
    out["text_requirements_missing"] = [
        k for k in ("torch", "safetensors", "tokenizers") if not mods[k]
    ]
    out["nano_platform_candidate"] = bool(
        sys.platform == "linux" and platform.machine().lower() == "x86_64" and out["cuda"]
    )
    if args.checkpoint:
        item = out["checkpoint"] = inspect_path(args.checkpoint)
        if args.headers:
            if item["route"] != "text":
                p.error("header audit is available for portable text checkpoints only")
            if not item["missing_shards"]:
                from .audit import audit_local

                item["headers"] = audit_local(args.checkpoint)
    print(json.dumps(out, indent=2))
    if args.checkpoint and (
        item["route"] not in ("nano", "text")
        or item.get("missing_shards")
        or (args.headers and "torch_error" in out)
    ):
        raise SystemExit(1)


def raw_ids(tok, text, bos):
    """Respect the tokenizer's own post-processor, including Mamba-Codestral BOS=1."""
    ids = tok.encode(text).ids
    if ids and ids[0] == tok.token_to_id("<s>"):
        return ids
    if bos is not None and ids[:1] != [bos]:
        ids.insert(0, bos)
    return ids


def tokenize(root, prompts, chat):
    from tokenizers import Tokenizer

    path = root / "tokenizer.json"
    from .service import native_tokenizer

    cfg = read_config(root)
    if chat and cfg.get("model_type") == "mamba2":
        raise ValueError("Mamba-Codestral is a completion model. Omit --chat.")
    native = native_tokenizer(root)
    if not path.is_file() and native is None:
        raise ValueError("missing tokenizer.json or official Mistral tokenizer")
    tok = Tokenizer.from_file(str(path)) if path.is_file() else None
    inner = cfg.get("text_config", cfg)

    def special(name, default):
        return cfg.get(name, inner.get(name, default))

    stop = special("eos_token_id", 2)
    if (root / "generation_config.json").is_file():
        stop = read_config(root / "generation_config.json").get("eos_token_id", stop)
    stops = stop if isinstance(stop, list) else [stop]
    if tok is None:
        from .service import TextVocab

        adapter = TextVocab(native)

        class Decoder:
            def decode(self, ids, *, skip_special_tokens=True):
                return adapter.raw.decode([x for x in ids if x != adapter.eos])

        inputs = [
            adapter.chat([{"role": "user", "content": p}], None) if chat else adapter.encode(p)
            for p in prompts
        ]
        return inputs, [adapter.eos], Decoder()
    if chat and native is not None:
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        mistral = MistralTokenizer.from_file(str(native))

        def encode(prompt):
            request = ChatCompletionRequest(messages=[UserMessage(content=prompt)])
            return list(mistral.encode_chat_completion(request).tokens)
    elif chat:
        from transformers import AutoTokenizer

        fmt = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, fix_mistral_regex=True
        )

        def encode(prompt):
            return list(
                fmt.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )
    else:

        def encode(prompt):
            return raw_ids(tok, prompt, special("bos_token_id", 1))

    return [encode(p) for p in prompts], stops, tok


def generate(argv):
    p = argparse.ArgumentParser(prog="sonata generate", description="Greedy local text generation.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--prompt", action="append", required=True, help="repeat for concurrent prompts")
    p.add_argument("--chat", action="store_true", help="use the checkpoint's local chat template")
    p.add_argument("--devices", default="auto", help="auto, cpu, cuda:0, or e.g. cuda:0,cpu,cuda:1")
    p.add_argument("--layers", type=int, nargs="+", help="number of layers per explicit device")
    p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--chunk", type=int, default=256, help="prefill chunk size")
    p.add_argument(
        "--fast-prefill", action="store_true", help="optional CUDA W4 prompt kernels (Triton)"
    )
    p.add_argument("--threads", type=int)
    p.add_argument(
        "--w4",
        type=int,
        choices=(32, 64, 128, 256),
        default=0,
        metavar="GROUP",
        help="experimental CUDA W4A16, group 32/64/128/256",
    )
    p.add_argument(
        "--expert-cache-mib",
        type=int,
        help="per-stage budget for active routed experts, backed by local weights",
    )
    p.add_argument(
        "--cpu-experts",
        choices=["float32", "bfloat16"],
        help="compute routed projections in host memory",
    )
    p.add_argument("--plan-only", action="store_true")
    p.add_argument(
        "--execution",
        choices=("auto", "queued", "batch", "graph", "replicas"),
        default="auto",
        help="queued pipelines requests, batch shares weights, graph captures dense CUDA decode",
    )
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    if min(a.max_new_tokens, a.chunk, a.threads or 1) < 1 or a.threads == 0:
        p.error("token counts and thread counts must be positive")
    if a.layers and a.devices == "auto":
        p.error("--layers needs explicit --devices")
    cfg = read_config(a.checkpoint)
    info = classify(cfg)
    if info["route"] != "text":
        p.error(info.get("reason", "unsupported decoder") + " Use sonata models to inspect scope.")
    import torch

    from .text import TextModel
    from .text_plan import choose, cpu_weight_bytes

    if a.threads:
        torch.set_num_threads(a.threads)
    inputs, stops, tok = tokenize(a.checkpoint, a.prompt, a.chat)
    c = TextConfig(cfg)
    lengths = [len(x) + a.max_new_tokens - 1 for x in inputs]
    if max(lengths) > c.context:
        p.error("prompt plus generation exceeds the model context")
    host = cpu_weight_bytes(c, a.cpu_experts, a.expert_cache_mib, a.w4)
    mode = a.execution
    if mode == "auto":
        mode = (
            "batch"
            if len(inputs) > 1 and max(lengths) * len(inputs) <= 2 * sum(lengths)
            else "queued"
        )
    if c.recurrent:
        if a.execution not in ("auto", "queued"):
            p.error("Mamba 2 supports queued inference")
        mode = "queued"
    tokens = sum(lengths) if mode == "queued" else max(lengths) * len(lengths)
    if c.recurrent:
        tokens = len(inputs)
    if c.experts and mode in ("graph", "replicas"):
        p.error("use queued or batch execution for data-dependent expert routing")
    if mode == "replicas":
        if a.expert_cache_mib is not None:
            p.error("expert caching requires a routed model")
        if a.devices == "auto" or a.layers:
            p.error("replicas require an explicit device list and no layer counts")
        lanes = a.devices.split(",")
        if (
            len(lanes) > len(inputs)
            or len(set(lanes)) != len(lanes)
            or any(not d.startswith("cuda:") for d in lanes)
        ):
            p.error("give distinct CUDA devices and at least one prompt per replica")
        dtype, parts = None, []
        for lane in lanes:
            kind, shards = choose(
                c,
                lane,
                a.dtype,
                None,
                max(lengths) * ((len(inputs) + len(lanes) - 1) // len(lanes)),
                a.w4,
            )
            if dtype and kind != dtype:
                p.error("select a single dtype shared by all replicas")
            dtype = kind
            parts.extend(shards)
    else:
        dtype, parts = choose(
            c, a.devices, a.dtype, a.layers, tokens, a.w4, a.expert_cache_mib, a.cpu_experts
        )
    report = {"decoder": c.family, "dtype": str(dtype), "stages": [asdict(p) for p in parts]}
    report["execution"] = mode
    if a.fast_prefill and not a.w4:
        p.error("--fast-prefill requires --w4")
    report["fast_prefill"] = a.fast_prefill
    report["w4_group"] = a.w4 or None
    report["expert_cache_mib"] = a.expert_cache_mib
    report["host_expert_bytes"] = host
    if a.plan_only:
        print(json.dumps(report, indent=2))
        return
    if not a.json:
        print(json.dumps(report), file=sys.stderr)
    if mode == "replicas":
        from .replicas import Replicas

        net = Replicas.load(
            a.checkpoint,
            lanes,
            dtype,
            len(inputs),
            max(lengths),
            w4=a.w4,
            fast_prefill=a.fast_prefill,
        )
    else:
        net = TextModel.load(
            a.checkpoint,
            devices=[s.device for s in parts],
            counts=[s.end - s.begin for s in parts],
            dtype=dtype,
            w4=a.w4,
            expert_cache_mib=a.expert_cache_mib,
            cpu_experts=a.cpu_experts,
            fast_prefill=a.fast_prefill,
        )
        if mode != "queued":
            from .batch import TextBatch

            net = TextBatch(net, len(inputs), max(lengths), capture=mode == "graph")
    try:
        outputs = net.generate_many(
            inputs, max_new_tokens=a.max_new_tokens, stop=stops, chunk_size=a.chunk
        )
    finally:
        if a.expert_cache_mib is not None:
            model = net if mode == "queued" else net.model
            report["expert_cache"] = model.expert_stats()
            model.close()
    report["outputs"] = [
        {"text": tok.decode(ids, skip_special_tokens=True), "token_ids": ids} for ids in outputs
    ]
    if a.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        for item in report["outputs"]:
            print(item["text"])


def invoke(command, argv):
    try:
        {"models": models, "doctor": doctor, "generate": generate}[command](argv)
    except ModuleNotFoundError as e:
        extra = "chat" if e.name in {"transformers", "mistral_common"} else "text"
        raise SystemExit(
            f"Missing {e.name}. Install the {extra} extra (pip install '.[{extra}]')."
        ) from e
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        raise SystemExit(f"sonata {command}: {e}") from e
