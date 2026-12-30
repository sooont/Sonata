"""Compare reduced, randomly initialized decoders derived from pinned configuration files.

The trials keep the actual attention head widths, grouped-query ratios, RoPE
parameters, tied embeddings, per-layer window types and top-k. They shrink the
hidden size, layer count, vocabulary, expert count, ranks and sliding window.
A position offset crosses the published YaRN boundary without a huge prefix.
No original weight tensor is used. This does not measure model quality or speed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers as hf

from sonata.local import catalog
from sonata.mistral import TextConfig, read_config
from sonata.slots import Slots
from sonata.text import TextModel

FAMILIES = {
    "mistral": "Mistral",
    "mixtral": "Mixtral",
    "mistral4": "Mistral4",
    "ministral3": "Ministral3",
}
PIECES = (1, 7, 3, 11, 1)


class Offset:
    def __init__(self, table, start):
        self.base = table
        self.start = start

    def table(self, start, end, dtype):
        return self.base.table(start + self.start, end + self.start, dtype)


def reduced(c):
    group = c.heads // c.kv
    depth = max(4, c.dense + 1)
    fields = {
        "hidden_size": 128,
        "intermediate_size": 192,
        "head_dim": c.head,
        "num_hidden_layers": depth,
        "vocab_size": 257,
        "num_attention_heads": group * 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": c.eps,
        "tie_word_embeddings": c.tied,
        "max_position_embeddings": c.context,
        "rope_parameters": {**c.rope_args, "rope_type": c.rope, "rope_theta": c.theta},
    }
    fields["rope_parameters"].pop("type", None)
    name = FAMILIES[c.family]
    if name in ("Mixtral", "Mistral"):
        fields.update(sliding_window=7 if c.window else None)
        if len(set(c.windows)) > 1:
            name = "Ministral"
            fields["layer_types"] = [
                "sliding_attention" if w else "full_attention" for w in c.windows[:depth]
            ]
    if c.family == "mistral4":
        fields.update(
            n_routed_experts=2 * c.top,
            n_shared_experts=c.shared,
            num_experts_per_tok=c.top,
            moe_intermediate_size=96,
            kv_lora_rank=24,
            q_lora_rank=32 if c.q_rank else None,
            qk_nope_head_dim=c.plain,
            qk_rope_head_dim=c.rotary,
            v_head_dim=c.value,
            first_k_dense_replace=c.dense,
            rope_interleave=c.interleave,
            routed_scaling_factor=c.multiplier,
        )
    if c.family == "mixtral":
        fields.update(num_local_experts=c.experts, num_experts_per_tok=c.top)
    return name, fields


@torch.inference_mode()
def probe(c, seed, mla_scale):
    torch.manual_seed(seed)
    name, fields = reduced(c)
    config = getattr(hf, name + "Config")(**fields)
    config._attn_implementation = "eager"
    reference = getattr(hf, name + "ForCausalLM")(config).eval()
    # The HF Ministral reference handles alternating full/sliding layers.
    # The local checkpoint identifies this schedule as Mistral with layer_types.
    local = dict(fields, model_type=c.family)
    ids = torch.randint(3, fields["vocab_size"], (1, sum(PIECES)))
    scale = mla_scale if c.family == "mistral4" else None
    record = {
        "mla_scale": scale,
        "reference": name,
        "seed": seed,
        "group": c.heads // c.kv,
        "head": c.head,
        "rotary": c.rotary,
        "windows": [bool(w) for w in c.windows[: fields["num_hidden_layers"]]],
        "rope": c.rope,
        "top_k": c.top,
        "trials": [],
    }
    offsets = [0]
    if c.rope == "yarn":
        offsets += [c.rope_args["original_max_position_embeddings"] - 5, c.context - sum(PIECES)]
    for offset in offsets:
        positions = torch.arange(offset, offset + ids.shape[1]).view(1, -1)
        expected = reference(ids, position_ids=positions, use_cache=False).logits[0]
        for compact in [False, True] if c.family == "mistral4" else [False]:
            net = TextModel(
                local,
                reference.state_dict(),
                devices=["cpu", "cpu"],
                latent_kv=compact,
                mla_scale=scale,
            )
            try:
                net.positions = [Offset(pos, offset) for pos in net.positions]
                cache = net.cache(ids.shape[1])
                output = torch.cat(
                    [net.forward(part.tolist(), cache) for part in ids[0].split(PIECES)]
                )
                row = {
                    "offset": offset,
                    "latent_kv": compact,
                    "max_abs": (output - expected).abs().max().item(),
                    "changes": (output.argmax(-1) != expected.argmax(-1)).sum().item(),
                }
                if scale:
                    # The serving path batches two unequal slot clocks on the same steps.
                    if offset == 0:
                        runner = Slots(net, 2, ids.shape[1], capture=False)
                        for slot, end in [(0, 22), (1, 9)]:
                            runner.prefill(slot, ids[0, :end].tolist(), reset=True)
                        got = runner.step([(1, int(ids[0, 9])), (0, int(ids[0, 22]))])
                        want = expected[[9, 22]]
                        row["slot_max_abs"] = float((got - want).abs().max())
                        torch.testing.assert_close(got, want, atol=4e-5, rtol=2e-5)
                    trial = net.config.with_mla_scale("base" if scale == "yarn" else "yarn")
                    net.config = trial
                    other = net.cache(ids.shape[1])
                    alter = torch.cat(
                        [net.forward(part.tolist(), other) for part in ids[0].split(PIECES)]
                    )
                    row["other_scale_max_abs"] = float((alter - expected).abs().max())
                    row["other_scale_changes"] = int(
                        (alter.argmax(-1) != expected.argmax(-1)).sum()
                    )
                record["trials"].append(row)
                torch.testing.assert_close(output, expected, atol=4e-5, rtol=2e-5)
            finally:
                net.close()
    return record


def main(a):
    torch.set_num_threads(a.threads)
    report = {
        "torch": torch.__version__,
        "transformers": hf.__version__,
        "kind": "reduced-random-fp32",
        "pieces": PIECES,
        "models": {},
    }
    for index, row in enumerate(catalog()):
        if row["decoder"] not in FAMILIES or row["route"] != "text":
            continue
        key = row["id"].split("/")[1]
        if a.model and key not in a.model:
            continue
        path = a.configs / key / row["config"]
        if a.fetch_configs and not path.is_file():
            from huggingface_hub import hf_hub_download

            # Fetch one pinned configuration, never the checkpoint or repository code.
            path = Path(
                hf_hub_download(
                    row["id"], row["config"], revision=row["revision"], local_dir=path.parent
                )
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["config_sha256"]:
            raise ValueError(key + " configuration checksum")
        result = probe(TextConfig(read_config(path)), 13200 + index, a.mla_scale)
        result["config_sha256"] = row["config_sha256"]
        report["models"][key] = result
        print(
            key,
            len(result["trials"]),
            max(r["max_abs"] for r in result["trials"]),
            sum(r["changes"] for r in result["trials"]),
            flush=True,
        )
    if a.model and set(a.model) - set(report["models"]):
        raise ValueError("Unsupported or unknown configuration in --model")
    if not report["models"]:
        raise ValueError("No reduced-decoder trials requested")
    if a.output:
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs", type=Path)
    p.add_argument(
        "--fetch-configs", action="store_true", help="download missing JSON configurations only"
    )
    p.add_argument("--model", nargs="+")
    p.add_argument("--mla-scale", choices=["base", "yarn"], default="base")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", type=Path)
    main(p.parse_args())
