"""Lower the Nano weights and cache sizes into a Sonata placement problem."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from calibrate import CONDITIONAL, load_conditional, load_costs
from dense_study import eligible
from engine import layout, plan_profile
from graph import pattern
from pack import dimensions
from source import HEADERS, MANIFEST, ROUTED, header, require

MIB = 1 << 20


def shape(bits, mx_hot=0):
    from mixed import UPGRADE_BYTES

    from sonata import Shape

    return Shape(
        bytes_per_bank=sum(math.prod(dimensions(k)) for k in ("w1", "w2")),
        entries=512,
        selected=10,
        router_bytes=3072 * 512 * 4 + 3072 * 768 * (bits * 4 + 2) // 32 + 512 * 4,
        in_bytes=3072 * 4,
        reduced_bytes=788 * 4,
        out_bytes=768 * 4,
        resident_extra=mx_hot * UPGRADE_BYTES,
        min_resident=mx_hot + 1,
    )


def balance(o, names, batch, sizes, budgets, devices):
    """Project homogeneous, local width-specific traces onto full slot residency."""
    from layer_trace import device_class

    from sonata import partition_costs

    n = len(names)
    require(
        n >= 2
        and batch % n == 0
        and o.resources == "local"
        and o.pipeline
        and not (
            o.cuts
            or o.offload
            or o.calibration
            or o.profile
            or o.mapped
            or o.phase_offload
            or getattr(o, "sweep", None)
        ),
        "use balanced local, resident, equal-width pipeline groups and automatic cuts",
    )
    data = json.loads(o.balance_profile.read_text(encoding="utf-8"))
    trace = data.get("layer_trace") or {}
    target = [device_class(i) for i in devices]
    require(
        trace.get("format") == "sonata.nano.timing.v1"
        and trace.get("revision") == MANIFEST["revision"]
        and all(d == target[0] for d in target)
        and trace.get("devices") == target,
        "need a local layer trace from matching homogeneous processors and checkpoint",
    )
    assignment = [[i, "local"] for i in range(n)]
    require(
        (data.get("core_plan") or {}).get("assignment") == assignment
        and not (data["pipeline"] or data["cold_by_block"] or data["mapped"])
        and data["graphs"]
        and data["asynchronous"]
        and all(
            data[k] == getattr(o, k)
            for k in ("hot", "capacity", "remember", "fused", "dense_bits", "lanes")
        )
        and data.get("wide_rows", False) == o.wide_rows
        and data["head_bits"] == (o.head_bits or o.dense_bits)
        and data["run"]["steady"][0]["batch"] == batch // n,
        "trace width, precision, cache or execution settings do not match",
    )
    values = trace["block_ns"]
    head = trace["head_ns"]
    require(
        len(values) == len(sizes)
        and all(type(v) is int and v > 0 for v in [head, *values])
        and trace["steps"] >= 3,
        "invalid block measurements",
    )
    # One hundred and twenty-eight steady steps. No claims about actual
    # transmission, sampling and feedback gaps are made by this cost model.
    groups = n * 128
    cut = partition_costs([values] * n, [sizes] * n, budgets, groups, [0] * (n - 1) + [head])
    o.cuts = list(cut.stops[:-1])
    return {
        "source": "local_block_medians",
        "microbatch": batch // n,
        "groups": groups,
        "stops": cut.stops,
        "resident": cut.resident,
        "service_ns": cut.service,
        "predicted_ns": cut.makespan(groups),
    }


def inventory(o, owners, batch, budgets=None, devices=None):
    """Verify against pinned header digests before accounting for payloads."""
    from sonata import Stage

    cfg = json.loads((o.snapshot / "params.json").read_text(encoding="utf-8"))
    specs = pattern(cfg["hybrid_layer_pattern"])
    require(sum(m.endswith("E") for _, _, m in specs) == 28, "unexpected MoE layout")
    spans = layout(len(specs), list(range(len(owners))), o.cuts)
    blocks = {sub: k for k, start, op in specs for sub in range(start, start + len(op))}
    weights = [0] * len(specs)
    embedding = 0
    matrices = 0
    for name in HEADERS:
        for t in header(o.snapshot / name, name):
            if t.name == "tok_embeddings.weight":
                embedding = t.size
                continue
            if t.name.startswith("layers.") and not ROUTED.fullmatch(t.name):
                k = blocks[int(t.name.split(".", 2)[1])]
            elif t.name in ("norm.weight", "output.weight", "wide_residual_readout.read_logit"):
                k = len(specs) - 1
            else:
                continue
            n = math.prod(t.shape)
            if eligible(t.name):
                bits = (o.head_bits or o.dense_bits) if t.name == "output.weight" else o.dense_bits
                weights[k] += n * (4 * bits + 2) // 32
                matrices += 1
            else:
                weights[k] += n * 4
    require(matrices == 329 and embedding > 0, "unexpected text checkpoint")
    hot = o.capacity if o.hot is None else o.hot
    require(
        0 <= hot <= o.capacity
        and 0 < o.capacity <= 2**20
        and 1 <= batch <= 16
        and (not o.remember or (o.hot is not None and o.hot > 0)),
        "invalid cache dimensions",
    )
    recurrent = 4 * (3 * 16896 + 24 * 64 * 128)
    sparse = 1024 * hot + 256 * o.capacity
    if o.remember:
        sparse += 4 * (o.capacity + hot)
    o.balance = None
    if getattr(o, "balance_profile", None) is not None:
        bank = shape(o.dense_bits).bytes_per_bank
        sizes = [
            weights[k]
            + batch * (recurrent if m.startswith("M") else sparse)
            + bank * int(m.endswith("E"))
            for k, _, m in specs
        ]
        o.balance = balance(o, owners, batch, sizes, budgets, devices)
        spans = layout(len(specs), list(range(len(owners))), o.cuts)
    stages = []
    for i, start, stop in spans:
        part = specs[start:stop]
        count = sum(m.endswith("E") for _, _, m in part)
        state = sum(recurrent if m.startswith("M") else sparse for _, _, m in part)
        stages.append(Stage(owners[i], start, stop, sum(weights[start:stop]), count, batch * state))
    mapped = (
        0
        if o.hot is None
        else batch * 1024 * o.capacity * sum(m.startswith("*") for _, _, m in specs)
    )
    slots = 2 if getattr(o, "check_prefix", False) else getattr(o, "prefix_checkpoints", 0)
    o.checkpoint_bytes = slots * batch * recurrent * sum(m.startswith("M") for _, _, m in specs)
    return stages, embedding + mapped + o.checkpoint_bytes, specs


@torch.inference_mode()
def resolve(o, batch):
    from meter import measure

    from sonata import solve
    from sonata.hardware import discover

    require(
        not any(
            (
                getattr(o, "serial", False),
                o.relay,
                o.relay_router,
                o.cores,
                o.keep is not None,
                o.cold_counts is not None,
            )
        ),
        "automatic planning cannot be combined with manual placement flags",
    )
    require(
        o.fused or o.resources in ("serial", "local", "late"),
        "enable fused operators for early routing",
    )
    require(0 <= o.reserve_mib and 0 <= o.offload and 0 <= o.helper_limit <= 256, "invalid budget")
    require(not o.wide_rows or o.lanes, "four rows require interleaved weights")
    require(
        o.mx_hot or (o.mx_ranking == "frequency" and not o.mx_allocate),
        "specify an --mx-hot count for precision planning",
    )
    require(
        not o.prefetch_cold or ((o.phase_offload or o.mapped) and not o.direct_cold),
        "prefetch requires staged --mapped or --phase-offload",
    )
    require(
        not o.direct_cold or (o.wide_rows and (o.phase_offload or o.mapped)),
        "direct cold reads require --wide-rows with --mapped or --phase-offload",
    )
    require(
        not o.overlap_cold
        or (
            o.wide_rows and (o.phase_offload or o.mapped) and not (o.direct_cold or o.prefetch_cold)
        ),
        "overlap needs --wide-rows and staged cold experts without other fetch strategies",
    )
    topology = discover(o.devices)
    owners = list(topology.ordinals)
    require(owners, "Nano needs a visible CUDA backend for trunk operations")

    # Keep a quarter of each domain for input preparation and the server.
    def limits(c):
        if c.name not in topology.lanes:
            return c
        width = o.helper_limit or max(1, 3 * c.width // 4)
        return replace(c, width=min(c.width, width))

    cores = [limits(c) for c in topology.cores]
    budgets = {c.name: c.capacity - o.reserve_mib * MIB for c in cores}
    stages, host_bytes, specs = inventory(
        o, owners, batch, [budgets[k] for k in owners], list(topology.ordinals.values())
    )
    dims = shape(o.dense_bits, o.mx_hot)
    costs = None
    variants = {}
    if o.calibration:
        spec = {
            "revision": MANIFEST["revision"],
            "batch": batch,
            "blocks": [s.stop - s.start for s in stages],
            "dense_bits": o.dense_bits,
            "head_bits": o.head_bits or o.dense_bits,
            "lanes": o.lanes,
            **({"wide_rows": True} if o.wide_rows else {}),
            "fused": o.fused,
        }
        data = json.loads(o.calibration.read_text(encoding="utf-8"))
        if data["format"] == CONDITIONAL:
            require(o.resources == "auto", "conditional calibration requires --resources auto")
            require(0 <= o.switch_mib and 0 <= o.margin_pct <= 100, "invalid selector budget")
            widths = data["widths"]
            weights = None
            if o.mix:
                weights = dict(zip(widths, [int(x) for x in o.mix.split(",")], strict=True))
            costs, variants = load_conditional(
                data,
                spec,
                owners,
                stages,
                {i for i, _, m in specs if m.endswith("E")},
                o.switch_mib * MIB // dims.router_bytes,
                round(10000 * o.margin_pct),
                weights,
            )
        else:
            costs = load_costs(data, spec, owners)
    require(
        all(c.capacity > 256 * MIB for c in cores if c.name in owners),
        "insufficient free memory for startup probes",
    )
    rates, links, paths = measure(topology, dims, batch, o.resources not in ("serial", "local"))
    plan = solve(
        cores,
        stages,
        dims,
        batch,
        rates,
        links,
        policy=o.resources,
        offload=o.offload,
        reserve=o.reserve_mib * MIB,
        times=costs,
        transfer_times=paths,
        helper_mode="stage" if o.mapped else "execute",
        share=o.share_experts,
    )
    spill = sum(x.spill for x in plan.paths)
    require(
        not (spill and costs is not None),
        "resident calibration is invalid for offload. Re-plan without --calibration",
    )
    host_bytes += spill * dims.bytes_per_bank // dims.entries * (2 if o.phase_offload else 1)
    require(
        host_bytes <= sum(c.capacity for c in cores if c.name in topology.lanes),
        "insufficient host capacity for embeddings, history, checkpoints and experts",
    )
    lookup = topology.ordinals
    o.devices = list(lookup.values())
    o.assignment = {lookup[x.owner]: (lookup[x.worker], x.mode) for x in plan.paths}
    o.core_lanes = {
        lookup[name]: [cpu for k, i, j in ranges for cpu in topology.lanes[k][i:j]][:256]
        for name, ranges in plan.helpers.items()
    }
    o.relay = any(x.owner != x.worker for x in plan.paths)
    o.relay_router = any(x.mode == "early" for x in plan.paths)
    o.serial = all(x.mode == "serial" for x in plan.paths)
    counts = {x.worker: x.spill for x in plan.paths}
    o.cold_counts = [counts[k] for k in owners] if spill else None
    o.selectors = {
        k: rule for x in plan.paths for k, rule in variants.get((x.owner, x.worker), {}).items()
    }
    o.core_plan = {
        "balance": o.balance,
        "conditional": {k: asdict(rule) for k, rule in o.selectors.items()},
        "selector_replica_bytes": sum(bool(rule.override) for rule in o.selectors.values())
        * dims.router_bytes,
        "source": "measured_stage_spans" if costs is not None else "traffic_estimate",
        "batch": batch,
        "topology": topology.describe(),
        "stages": [asdict(s) for s in stages],
        "assignment": [[owners.index(x.worker), x.mode] for x in plan.paths],
        "paths": [asdict(x) for x in plan.paths],
        "alternatives": [asdict(x) for x in plan.alternatives],
        "helpers": plan.helpers,
        "free_after_reserve": plan.free,
        "reserve_mib": o.reserve_mib,
        "host_bytes": host_bytes,
        "checkpoint_bytes": o.checkpoint_bytes,
        "phase_offload": o.phase_offload,
        "direct_cold": o.direct_cold,
        "prefetch_cold": o.prefetch_cold,
        "overlap_cold": o.overlap_cold,
        "skip_pad_experts": o.skip_pad_experts,
        "overlap_prompts": o.overlap_prompts,
        "stream_prompts": o.stream_prompts,
        "skip_idle_experts": o.skip_idle_experts,
        "group_prefill": getattr(o, "group_prefill", False),
        "prompt_window": getattr(o, "prompt_window", 0),
        "share_experts": o.share_experts,
        "rates_Bps": rates,
        "relay_ns": [[*k, v] for k, v in paths.items()],
        "cold_selection": ("profile" if o.profile else "uniform") if spill else None,
    }
    o.mx_ids = None
    if o.mx_hot:
        from mixed import select

        require(
            o.profile
            and o.lanes
            and o.wide_rows
            and not o.share_experts
            and not o.calibration
            and not o.balance_profile,
            "mixed precision requires --profile, --lanes and --wide-rows without a resident calibration or shards",
        )
        profile = json.loads(o.profile.read_text(encoding="utf-8"))
        require(
            not hasattr(o, "kind") or profile["kind"] != o.kind, "use a held-out routing profile"
        )
        ranking = None
        widths = None
        if o.mx_ranking != "frequency" or o.mx_allocate:
            from precision_fit import allocate, trained

            ranking = trained(profile, o)[o.mx_ranking]
            if o.mx_allocate:
                groups = [
                    [k for k, _, m in specs if m.endswith("E") and stage.start <= k < stage.stop]
                    for stage in stages
                ]
                widths = allocate(profile["score"], groups, o.mx_ranking, o.mx_hot)
                o.core_plan["mx_widths"] = {str(k): v for k, v in widths.items()}
        o.mx_ids, coverage = select(profile["counts"], o.mx_hot, ranking, widths)
        require(
            set(o.mx_ids) == {i for i, _, m in specs if m.endswith("E")},
            "incomplete routing profile",
        )
        o.core_plan["mx_hot"] = o.mx_hot
        o.core_plan["mx_ranking"] = o.mx_ranking
        o.core_plan["mx_profile_mass"] = coverage
        o.core_plan["mx_additional_bytes"] = len(o.mx_ids) * dims.resident_extra
    o.transfer_modes = None
    if o.cold_timing:
        require(
            spill
            and batch == 4
            and o.profile
            and len(o.cold_timing) == len(o.devices)
            and not (o.mx_hot or o.direct_cold or o.overlap_cold or o.prefetch_cold)
            and (o.phase_offload or o.mapped)
            and o.wide_rows
            and o.fused
            and o.dense_bits == 4
            and not getattr(o, "sweep", None),
            "timed placement needs four rows, W4, --phase-offload or --mapped, --wide-rows, a co-routing profile and one timing file per device",
        )
    if not spill:
        return {}, o.core_lanes
    if o.profile:
        profile = json.loads(o.profile.read_text(encoding="utf-8"))
        if hasattr(o, "kind"):
            require(
                o.kind not in (profile["kind"], profile.get("observed_on")),
                "use a held-out routing profile",
            )
        visits = profile["counts"]
    else:
        # Equal counts provide a deterministic capacity-only fallback.
        visits = {str(i): [1] * 512 for i, _, m in specs if m.endswith("E")}
    targets = [o.assignment[i][0] for i in o.devices]
    if o.cold_timing:
        from cold_fit import fit

        times = [json.loads(p.read_text(encoding="ascii")) for p in o.cold_timing]
        plans = []
        for target, stage in zip(targets, stages, strict=True):
            layers = [k for k, _, m in specs if m.endswith("E") and stage.start <= k < stage.stop]
            ordinal = o.devices.index(target)
            plans.append((layers, ordinal, o.cold_counts[ordinal]))
        placement, o.transfer_modes = fit(profile, plans, times)
        o.core_plan["cold_selection"] = "measured_histograms"
        o.core_plan["transfer_modes"] = o.transfer_modes
        o.core_plan["miss_workload"] = profile.get("observed_on", profile["kind"])
        return placement, o.core_lanes
    placement = plan_profile(
        o.snapshot,
        visits,
        None,
        o.devices,
        o.cuts,
        o.cold_counts,
        o.relay,
        targets,
        min_keep=dims.min_resident,
        pinned=o.mx_ids,
    )
    return placement, o.core_lanes


def prepare(o, batch):
    o.mx_ids = None
    o.transfer_modes = None
    require(
        not o.skip_idle_experts
        or (
            3 <= batch <= 4
            and (getattr(o, "merge_gaps", False) or getattr(o, "check_prefill", False))
            and not getattr(o, "collect", None)
        ),
        "skip idle experts only for three or four slots with --merge-gaps or --check-prefill",
    )
    require(
        not o.stream_prompts or o.overlap_prompts,
        "--stream-prompts requires --overlap-prompts",
    )
    require(
        not (o.skip_pad_experts or o.overlap_prompts)
        or (
            o.prompt_window
            and (not hasattr(o, "check_prefill") or o.check_prefill)
            and not getattr(o, "collect", None)
        ),
        "prompt optimizations need an unprofiled window in serve or --check-prefill",
    )
    require(not o.cold_timing or o.resources, "--cold-timing requires a resource plan")
    require(
        o.mx_hot or (o.mx_ranking == "frequency" and not o.mx_allocate),
        "provide an --mx-hot upgrade count",
    )
    if o.mx_hot and not o.resources:
        raise ValueError("mixed precision requires a resource plan")
    if (o.direct_cold or o.prefetch_cold or o.overlap_cold) and not o.resources:
        raise ValueError("cold transfer options require a planned mapping")
    if o.wide_rows and not o.lanes:
        raise ValueError("use --wide-rows together with --lanes")
    if o.share_experts and (
        o.resources != "late"
        or o.mapped
        or o.phase_offload
        or o.profile
        or o.calibration
        or o.offload
        or getattr(o, "pipeline", False)
    ):
        raise ValueError("use --share-experts with resident --resources late")
    if o.phase_offload and (o.mapped or not o.resources):
        raise ValueError("use --phase-offload with planning enabled and without --mapped")
    if o.resources:
        placement, cores = resolve(o, batch)
        print("core plan", json.dumps(o.core_plan, allow_nan=False), flush=True)
        return placement, cores
    if o.offload or o.helper_limit or o.calibration or o.balance_profile or o.reserve_mib != 1536:
        raise ValueError("planning options require --resources")
    o.devices = [0] if o.devices is None else o.devices
    o.assignment = o.core_plan = o.selectors = None
    cores = {} if not o.cores else dict(zip(o.devices, o.cores, strict=True))
    if o.profile is None and (o.cold_counts is not None or o.keep is not None or o.mapped):
        raise ValueError("offload policy requires --profile")
    if not o.profile:
        return {}, cores
    record = json.loads(o.profile.read_text(encoding="utf-8"))
    if hasattr(o, "kind"):
        require(record["kind"] != o.kind, "use held-out requests")
    place = plan_profile(
        o.snapshot, record["counts"], o.keep, o.devices, o.cuts, o.cold_counts, o.relay
    )
    return place, cores


def options(p):
    p.add_argument(
        "--skip-idle-experts",
        action="store_true",
        help="omit expert projections for empty slots during gap-merged decode",
    )
    p.add_argument(
        "--stream-prompts",
        action="store_true",
        help="release the first token for a completed prompt before peers finish prefill",
    )
    p.add_argument(
        "--overlap-prompts",
        action="store_true",
        help="pipeline independent captured prompt windows across model stages",
    )
    p.add_argument(
        "--skip-pad-experts",
        action="store_true",
        help="skip expert projections for right padding in a captured fresh prompt",
    )
    p.add_argument(
        "--cold-timing",
        action="append",
        type=Path,
        help="per-device bench_cold result, repeat in device order for four-row decode",
    )
    p.add_argument(
        "--mx-allocate",
        action="store_true",
        help="optimize the number of promoted experts per layer at a fixed stage budget",
    )
    p.add_argument(
        "--mx-ranking",
        choices=("frequency", "energy", "greedy"),
        default="frequency",
        help="priority rule for upgrading resident experts at fixed capacity",
    )
    p.add_argument(
        "--mx-hot",
        type=int,
        default=0,
        help="resident experts per routed layer kept at source MXFP4 precision, ranked by --profile",
    )
    p.add_argument(
        "--overlap-cold",
        action="store_true",
        help="fetch each missing expert once and run it concurrently with resident experts",
    )
    p.add_argument(
        "--prefetch-cold",
        action="store_true",
        help="stage the down projection on a side stream while computing the up projection",
    )
    p.add_argument(
        "--direct-cold",
        action="store_true",
        help="read mapped interleaved experts in the four-row kernel without a staging copy",
    )
    p.add_argument(
        "--wide-rows",
        action="store_true",
        help="reuse an activation across four rows of a resident --lanes expert",
    )
    p.add_argument(
        "--share-experts",
        type=int,
        default=0,
        help="expert count per bank to keep beside the trunk under --resources late",
    )
    p.add_argument(
        "--balance-profile",
        type=Path,
        help="resident --trace-layers benchmark at the pipeline microbatch width",
    )
    p.add_argument(
        "--phase-offload",
        action="store_true",
        help="use host computation above four rows and stage cold weights at smaller widths",
    )
    p.add_argument(
        "--resources",
        choices=("auto", "serial", "local", "early", "late"),
        help="bind a Sonata execution graph and choose a placement policy",
    )
    p.add_argument(
        "--offload", type=int, default=0, help="minimum nonresident expert count per worker"
    )
    p.add_argument("--reserve-mib", type=int, default=1536, help="workspace reserve per trunk core")
    p.add_argument(
        "--helper-limit", type=int, default=0, help="lanes per auxiliary domain, zero uses 75%%"
    )
    p.add_argument("--calibration", type=Path, help="stage costs from sonata calibrate")
    p.add_argument(
        "--switch-mib", type=int, default=128, help="additional selector budget per stage"
    )
    p.add_argument("--margin-pct", type=float, default=3.0, help="ignore small conditional gains")
    p.add_argument("--mix", help="positive integer frequencies by increasing measured batch width")
    return p


def plan_command(args):
    from bench_native import groups

    p = argparse.ArgumentParser(prog="sonata plan", description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--devices", type=groups)
    p.add_argument("--cuts", type=groups)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--hot", type=int)
    p.add_argument("--remember", action="store_true")
    p.add_argument("--prefix-checkpoints", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--dense-bits", type=int, choices=(4, 8), default=4)
    p.add_argument("--head-bits", type=int, choices=(4, 8))
    p.add_argument("--lanes", action="store_true")
    p.add_argument("--profile", type=Path)
    p.add_argument("--mapped", action="store_true")
    options(p)
    p.set_defaults(
        resources="auto",
        relay=False,
        relay_router=False,
        cores=None,
        keep=None,
        cold_counts=None,
        fused=True,
    )
    o = p.parse_args(args)
    resolve(o, o.batch)
    print(json.dumps(o.core_plan, allow_nan=False, indent=2))
