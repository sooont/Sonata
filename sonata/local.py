"""Offline checkpoint tools. All non-demo model paths are explicit."""

import argparse
import importlib.util
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

from .mistral import CHECKPOINT_ROUTES, TextConfig, classify, inspect_path, read_config


def catalog():
    return json.loads(Path(__file__).with_name("mistral_models.json").read_bytes())


def has_run(row):
    return row["evidence"] == "generation" or row["evidence"].endswith("-run")


def summarize(rows, vision_only=False):
    tasks = {}
    for row in rows:
        task = "vision" if vision_only else row.get("task", row["route"])
        counts = tasks.setdefault(task, {"entries": 0, "full_weight": 0})
        counts["entries"] += 1
        counts["full_weight"] += int(has_run(row))
    result = {
        "entries": len(rows),
        "full_weight": sum(has_run(row) for row in rows),
        "tasks": tasks,
    }
    if not vision_only:
        rgb = [row for row in rows if row.get("vision_checked")]
        if rgb:
            result["vision_subset"] = {
                "entries": len(rgb),
                "full_weight": sum(row["vision_evidence"] == "vision-run" for row in rgb),
            }
    return result


def models(argv):
    p = argparse.ArgumentParser(
        prog="sonata models", description="View measured scope by snapshot."
    )
    p.add_argument(
        "match", nargs="?", default="", help="case-insensitive name or decoder substring"
    )
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--task", choices=sorted(CHECKPOINT_ROUTES | {"vision", "score"}), help="show one task"
    )
    p.add_argument(
        "--summary", action="store_true", help="count full-weight runs among the filtered snapshots"
    )
    p.add_argument(
        "--tested", action="store_true", help="require a recorded full-weight run for this task"
    )
    p.add_argument(
        "--max-weight-gib",
        type=float,
        metavar="GiB",
        help="maximum total checkpoint tensor file size on disk",
    )
    p.add_argument(
        "--vision-layout",
        action="store_true",
        help="require an audited image tower on a text checkpoint",
    )
    args = p.parse_args(argv)
    if args.max_weight_gib is not None and not args.max_weight_gib > 0:
        p.error("--max-weight-gib must be positive")
    hits = []
    for v in catalog():
        if args.match.casefold() not in (v["id"] + " " + v["decoder"]).casefold():
            continue
        if args.task == "vision":
            if not v.get("vision_checked"):
                continue
            v = dict(
                v,
                evidence=v["vision_evidence"],
                text_evidence=v["evidence"],
                task="vision",
                primary_task=v.get("task", v["route"]),
            )
        elif args.task and v.get("task", v["route"]) != args.task:
            continue
        if args.tested and not has_run(v):
            continue
        if (
            args.max_weight_gib is not None
            and v.get("weight_bytes", float("inf")) > args.max_weight_gib * 2**30
        ):
            continue
        if args.vision_layout and not v.get("vision_checked"):
            continue
        hits.append(v)
    if args.summary:
        stats = summarize(hits, args.task == "vision")
        if args.json:
            print(json.dumps(stats, indent=2))
            return
        print("Recorded full-weight runs / catalog entries")
        for name, counts in sorted(stats["tasks"].items()):
            print(f"{name:<12} {counts['full_weight']:>3} / {counts['entries']:>3}")
        print(f"{'Total':<12} {stats['full_weight']:>3} / {stats['entries']:>3}")
        if "vision_subset" in stats:
            subset = stats["vision_subset"]
            print(
                f"Image input within text decoders  {subset['full_weight']} / {subset['entries']}"
            )
        print("Each entry is one revision. Runs establish execution only.")
        return
    if args.json:
        print(json.dumps(hits, indent=2))
        return
    print(f"{'Official repository':<58} {'Task':<9} {'Decoder':<21} {'GiB':>7}  Evidence")
    for row in hits:
        size = row.get("weight_bytes", 0) / 2**30
        print(
            f"{row['id']:<58} {row.get('task', row['route']):<9} {row['decoder']:<21} {size:>7.2f}  {row['evidence']}"
        )
    print(f"{len(hits)} entries. GiB measures weight files on disk. Headers verify layout only.")
    if args.task == "vision" and hits:
        print(
            "Use generate --image for text or score --image for Shieldstral. Runs establish execution only."
        )
    elif any(x.get("vision_checked") for x in hits):
        print(
            "Text generation evidence does not certify image quality. See the image probes in systems/mistral."
        )
    if any(x["route"] == "draft" for x in hits):
        print(
            "Each draft needs a matching main checkpoint. Run models --task draft --json for target IDs."
        )


def doctor(argv):
    p = argparse.ArgumentParser(
        prog="sonata doctor", description="Check local dependencies and files."
    )
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--headers", action="store_true", help="also validate local weight headers")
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
            if item["route"] not in CHECKPOINT_ROUTES:
                p.error("header audit is available for supported checkpoints only")
            if not item["missing_shards"]:
                from .audit import audit_local

                item["headers"] = audit_local(args.checkpoint)
    print(json.dumps(out, indent=2))
    if args.checkpoint and (
        item["route"] not in CHECKPOINT_ROUTES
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
    inner = cfg.get("text_config", cfg)

    def special(name, default):
        return cfg.get(name, inner.get(name, default))

    stop = special("eos_token_id", 2)
    if (root / "generation_config.json").is_file():
        stop = read_config(root / "generation_config.json").get("eos_token_id", stop)
    stops = stop if isinstance(stop, list) else [stop]
    # SentencePiece snapshots can contain a tokenizer.json with different
    # leading-space behavior. Match the serving adapter when available.
    if (
        native is not None
        and cfg.get("model_type") != "mamba2"
        and (chat or not path.is_file() or importlib.util.find_spec("mistral_common"))
    ):
        from .service import TextVocab

        adapter = TextVocab(native)

        class Decoder:
            def decode(self, ids, *, skip_special_tokens=True):
                return adapter.raw.decode([x for x in ids if x != adapter.eos])

        inputs = [
            adapter.chat([{"role": "user", "content": p}], None) if chat else adapter.encode(p)
            for p in prompts
        ]
        return inputs, list(dict.fromkeys([adapter.eos, *stops])), Decoder()
    tok = Tokenizer.from_file(str(path))
    if chat:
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
    p.add_argument("--image", type=Path, help="one local image with a single chat prompt (queued)")
    p.add_argument(
        "--mla-scale",
        choices=["base", "yarn"],
        help="Mistral 4 attention scaling. Base (default) for Transformers 5.7, yarn for 5.27.1.",
    )
    p.add_argument("--devices", default="auto", help="auto, cpu, cuda:0, or e.g. cuda:0,cpu,cuda:1")
    p.add_argument("--layers", type=int, nargs="+", help="number of layers per explicit device")
    p.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--chunk", type=int, default=256, help="prefill chunk size")
    p.add_argument(
        "--refine-head",
        type=int,
        default=0,
        metavar="K",
        help="experimental approximate output with --w4. Rescore K candidates in BF16 and retain the BF16 head (0 disables)",
    )
    p.add_argument(
        "--routed-w4",
        action="store_true",
        help="device-side W4 expert dispatch for up to 16 decode rows (Triton)",
    )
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
        "--hot-experts",
        type=int,
        default=0,
        metavar="N",
        help="with CPU experts, keep up to N frequent experts per CUDA layer after first use",
    )
    p.add_argument(
        "--expert-cache-mib",
        type=int,
        help="per-stage budget for active routed experts, backed by local weights",
    )
    p.add_argument(
        "--latent-kv",
        action="store_true",
        help="keep compact Mistral 4 key/value states between steps",
    )
    p.add_argument(
        "--cpu-experts",
        choices=["float32", "bfloat16", "packed", "bf16-fma"],
        help="compute experts in RAM. packed (FP4) and bf16-fma (Mixtral) require Linux and g++",
    )
    p.add_argument("--draft", type=Path, help="matching local Mistral EAGLE checkpoint")
    p.add_argument("--draft-device", default="cpu", help="device for EAGLE, e.g. cpu or cuda:0")
    p.add_argument("--draft-tokens", type=int, default=2, help="EAGLE lookahead per verification")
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
    c = TextConfig(cfg).with_latent_kv(a.latent_kv).with_mla_scale(a.mla_scale)
    if a.draft:
        if (
            a.image
            or len(a.prompt) != 1
            or a.execution not in ("auto", "queued")
            or not 1 <= a.draft_tokens <= 16
        ):
            p.error("--draft requires one text prompt, queued execution and 1 to 16 proposals")
        a.execution = "queued"
    if a.image:
        from .vision import image_prompt

        if len(a.prompt) != 1 or a.execution not in ("auto", "queued"):
            p.error("--image requires one prompt and queued execution")
        if not (cfg.get("vision_config") or cfg.get("vision_encoder")):
            p.error("the selected model has no vision encoder")
        ids, pixels, adapter = image_prompt(a.checkpoint, a.image, a.prompt[0])
        inputs, stops, tok = [ids], [adapter.eos], adapter.raw
        a.execution = "queued"
    else:
        inputs, stops, tok = tokenize(a.checkpoint, a.prompt, a.chat)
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
    if c.individual_cache:
        if a.execution not in ("auto", "queued"):
            p.error(f"{c.family} supports queued inference")
        mode = "queued"
    tokens = sum(lengths) if mode == "queued" else max(lengths) * len(lengths)
    if c.recurrent:
        tokens = len(inputs)
    if a.hot_experts and not a.cpu_experts:
        p.error("--hot-experts requires --cpu-experts")
    if a.routed_w4 and not (c.experts and a.w4):
        p.error("--routed-w4 requires a routed model and --w4")
    if c.experts and (
        mode == "replicas" or (mode == "graph" and not (a.routed_w4 and len(inputs) <= 16))
    ):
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
                refine_head=a.refine_head,
            )
            if dtype and kind != dtype:
                p.error("select a single dtype shared by all replicas")
            dtype = kind
            parts.extend(shards)
    else:
        dtype, parts = choose(
            c,
            a.devices,
            a.dtype,
            a.layers,
            tokens,
            a.w4,
            a.expert_cache_mib,
            a.cpu_experts,
            sequences=len(inputs),
            hot_experts=a.hot_experts,
            refine_head=a.refine_head,
        )
    report = {"decoder": c.family, "dtype": str(dtype), "stages": [asdict(p) for p in parts]}
    report["execution"] = mode
    if c.family == "mistral4" and not c.indexed:
        report["mla_scale"] = a.mla_scale or "base"
    if c.latent_kv:
        report["latent_kv"] = True
        report["kv_bytes_per_token"] = c.describe()["kv_bytes_per_token_bf16"] * (
            2 if dtype == torch.float32 else 1
        )
    if a.fast_prefill and not a.w4:
        p.error("--fast-prefill requires --w4")
    report["fast_prefill"] = a.fast_prefill
    report["routed_w4"] = a.routed_w4
    report["w4_group"] = a.w4 or None
    report["refine_head"] = a.refine_head
    report["expert_cache_mib"] = a.expert_cache_mib
    if a.hot_experts:
        report["hot_experts"] = a.hot_experts
    report["host_expert_bytes"] = host
    report["file_backed_experts"] = a.cpu_experts in ("packed", "bf16-fma")
    if a.draft:
        from .draft import Draft, footprint, speculative, validate
        from .hardware import _host_budget

        draft_params = read_config(a.draft)
        validate(draft_params, c)
        if a.draft_device not in ["cpu", *(f"cuda:{i}" for i in range(torch.cuda.device_count()))]:
            p.error("invalid draft device")
        draft_bytes = footprint(draft_params, dtype, max(lengths))
        occupied = sum(s.bytes for s in parts if s.device == a.draft_device)
        free = (
            _host_budget() - host
            if a.draft_device == "cpu"
            else torch.cuda.mem_get_info(a.draft_device)[0]
        )
        if draft_bytes + occupied > free * 9 // 10:
            p.error("insufficient combined target and draft budget on the selected draft device")
        report["draft"] = {
            "device": a.draft_device,
            "bytes": draft_bytes,
            "lookahead": a.draft_tokens,
        }
    if a.image:
        report["image_shape"] = list(pixels.shape)
        report["vision_device"] = parts[0].device
        report["vision_memory_in_stage_estimate"] = False
    if a.plan_only:
        print(json.dumps(report, indent=2))
        return
    extra = {}
    if a.image:
        from .vision import project

        image = project(a.checkpoint, inputs[0], pixels, parts[0].device, dtype)
        report["image_tokens"] = len(image.positions)
        extra["images"] = [image]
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
            refine_head=a.refine_head,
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
            hot_experts=a.hot_experts,
            refine_head=a.refine_head,
            routed_w4=a.routed_w4,
            latent_kv=a.latent_kv,
            mla_scale=a.mla_scale,
            fast_prefill=a.fast_prefill,
        )
        if mode != "queued":
            from .batch import TextBatch

            net = TextBatch(net, len(inputs), max(lengths), capture=mode == "graph")
    try:
        if a.draft:
            draft = Draft.load(a.draft, net, a.draft_device)
            out, stats = speculative(
                net, draft, inputs[0], a.max_new_tokens, stops, a.chunk, a.draft_tokens
            )
            report["draft"].update(stats)
            outputs = [out]
        else:
            outputs = net.generate_many(
                inputs, max_new_tokens=a.max_new_tokens, stop=stops, chunk_size=a.chunk, **extra
            )
    finally:
        if a.expert_cache_mib is not None:
            model = net if mode == "queued" else net.model
            report["expert_cache"] = model.expert_stats()
            model.close()
        if a.hot_experts:
            model = net if mode == "queued" else net.model
            report["hot_stats"] = model.hot_stats()
    report["outputs"] = [
        {
            "text": (
                tok.decode([i for i in ids if i not in stops])
                if a.image
                else tok.decode(ids, skip_special_tokens=True)
            ),
            "token_ids": ids,
        }
        for ids in outputs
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
