"""Estimate portable text service memory from pinned dimensions, before downloading weights."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from .local import catalog
from .text_plan import cpu_weight_bytes, plan, reserve_host, usable


def shapes():
    return json.loads(Path(__file__).with_name("mistral_memory.json").read_bytes())


def devices(ram, gpus):
    if ram is None and gpus is None:
        from .hardware import _host_budget

        ram = _host_budget()
        try:
            import torch
        except ImportError:
            return ram, []
        return ram, [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    if ram is None:
        raise ValueError("specify --ram-gib alongside --gpu-gib")
    values = [ram, *(gpus or [])]
    if any(not math.isfinite(v) or v <= 0 or v >= 2**30 for v in values):
        raise ValueError("provide positive, finite memory sizes in GiB")
    return int(ram * 2**30), [int(v * 2**30) for v in values[1:]]


def estimate(row, entry, a, ram, gpus):
    if row["config_sha256"] != entry["config_sha256"]:
        raise ValueError("offline dimensions do not match this catalog")
    c = SimpleNamespace(**entry["shape"])
    if not (1 <= a.slots <= 128 and 2 <= a.capacity <= c.context):
        raise ValueError(f"1-128 slots and capacity 2-{c.context} required")
    if a.latent_kv and not c.full_attention:
        raise ValueError("latent KV requires Mistral 4 full attention")
    c.latent_kv = a.latent_kv
    dtype = a.dtype
    if dtype == "auto":
        dtype = "bfloat16" if gpus else "float32"
    itemsize = 4 if dtype == "float32" else 2
    if a.w4 and (not gpus or dtype != "bfloat16"):
        raise ValueError("W4 needs CUDA and BF16")
    if a.replicas and not (gpus and len(gpus) <= a.slots):
        raise ValueError("replicas need at least one GPU and one slot per GPU")
    host = cpu_weight_bytes(c, a.cpu_experts, a.expert_cache_mib, a.w4)
    copies = len(gpus) if a.replicas else 1
    resident = reserve_host(c, host, a.cpu_experts)
    if resident * copies > ram * 9 // 10:
        raise ValueError("host experts exceed the specified RAM budget")
    on_gpu = [(f"cuda:{i}", usable(v)) for i, v in enumerate(gpus)]
    if a.replicas:
        lanes = [([b], len(range(i, a.slots, copies))) for i, b in enumerate(on_gpu)]
    else:
        lanes = [(on_gpu + ([] if a.w4 else [("cpu", usable(ram - resident))]), a.slots)]
    layout = []
    for budgets, count in lanes:
        tokens = count if c.recurrent else (a.capacity + 1) * count
        parts = plan(
            c,
            budgets,
            itemsize,
            tokens,
            None,
            a.w4,
            a.expert_cache_mib,
            a.cpu_experts,
            sequences=count,
            hot_experts=a.hot_experts,
            refine_head=a.refine_head,
            expanded_w4_mib=a.expanded_w4_mib,
        )
        layout.append({"slots": count, "stages": [asdict(x) for x in parts]})
    return {
        "dtype": dtype,
        "lanes": layout,
        "mapped_expert_bytes": host if a.cpu_experts in ("packed", "bf16-fma") else 0,
        "host_expert_reserve": copies * resident,
    }


def main(argv):
    p = argparse.ArgumentParser(prog="sonata fit", description=__doc__)
    p.add_argument("match", nargs="?", default="", help="model name, or part of a name")
    p.add_argument(
        "--ram-gib", type=float, help="available RAM. Supplying RAM alone simulates CPU only"
    )
    p.add_argument("--gpu-gib", nargs="+", type=float, help="available memory on each CUDA device")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    p.add_argument("--replicas", action="store_true")
    p.add_argument("--latent-kv", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--w4", type=int, choices=(32, 64, 128, 256), default=0)
    mode.add_argument("--expert-cache-mib", type=int)
    mode.add_argument("--cpu-experts", choices=("float32", "bfloat16", "packed", "bf16-fma"))
    p.add_argument(
        "--hot-experts",
        type=int,
        default=0,
        metavar="N",
        help="with CPU experts, keep up to N frequent experts per CUDA layer after first use",
    )
    p.add_argument(
        "--expanded-w4-mib",
        type=int,
        default=0,
        help="reserve up to this much per GPU for expanded W4 prompt matrices in serve-text (requires --fast-prefill)",
    )
    p.add_argument(
        "--refine-head",
        type=int,
        default=0,
        metavar="K",
        help="experimental approximate output with --w4. Rescore K candidates in BF16 and retain the BF16 head (0 disables)",
    )
    p.add_argument("--tested", action="store_true")
    p.add_argument("--fits-only", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        ram, gpus = devices(a.ram_gib, a.gpu_gib)
    except ValueError as e:
        p.error(str(e))
    if not (1 <= a.slots <= 128 and a.capacity >= 2):
        p.error("choose 1-128 slots and a capacity of at least 2")
    entries = shapes()
    matches = [
        r
        for r in catalog()
        if r.get("task", r["route"]) == "text"
        and a.match.lower() in r["id"].lower()
        and (not a.tested or r["evidence"] == "generation")
    ]
    exact = [
        r for r in matches if a.match.lower() in (r["id"].lower(), r["id"].split("/")[1].lower())
    ]
    if not matches:
        p.error("no text checkpoints match this filter")
    output = []
    for row in exact or matches:
        item = {k: row[k] for k in ("id", "evidence", "weight_bytes")}
        try:
            item.update(estimate(row, entries[row["id"]], a, ram, gpus))
            item["fits"] = True
        except ValueError as exc:
            if a.fits_only:
                continue
            item.update(fits=False, reason=str(exc))
        output.append(item)
    notice = (
        "Memory estimate only. Assumes BF16-capable GPUs in auto mode. Includes reserved KV positions. "
        "Excludes load-time conversion, runtime workspaces and graphs. Mapped experts may page from disk."
    )
    if a.json:
        print(
            json.dumps(
                {
                    "ram_bytes": ram,
                    "gpu_bytes": gpus,
                    "settings": vars(a),
                    "estimates": output,
                    "notice": notice,
                },
                indent=2,
            )
        )
        return
    print(f"Text service estimate for {a.slots} slots of {a.capacity} positions each (GiB)")
    print(notice)
    for item in output:
        name = item["id"].split("/")[1]
        if not item["fits"]:
            print(f"{name:<49} skip  {item['reason']}")
            continue
        label = []
        for lane in item["lanes"]:
            label.append(
                " + ".join(
                    f"{p['device']}[{p['end'] - p['begin']}L] {p['bytes'] / 2**30:.2f}"
                    for p in lane["stages"]
                )
            )
        if item["mapped_expert_bytes"]:
            label.append(f"mapped experts {item['mapped_expert_bytes'] / 2**30:.2f}")
        elif item["host_expert_reserve"]:
            label.append(f"host experts {item['host_expert_reserve'] / 2**30:.2f}")
        print(f"{name:<49} {item['evidence']:<10} {' / '.join(label)}")
    print(f"{sum(r['fits'] for r in output)} fit the requested memory estimate.")
