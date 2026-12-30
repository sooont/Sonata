"""Native text runtime over Sonata's packed expert files.

A stage is a contiguous range of the architecture on a single CUDA device.
An execution context owns both the recurrent states and the cached MQA rows.
Graph captures are private to that context. Calls are serialized at stage
boundaries, with independent expert work inside each stage.
"""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from export import check_archive
from graph import Block, Store, pattern, read_streams, release
from native import Device, History, Linear
from pack import coverage
from relay import Relay
from source import HEADERS, require, verify


def memory(devices):
    return [
        {
            "device": int(i),
            "live_mib": round(torch.cuda.memory_allocated(i) / 2**20, 1),
            "reserved_mib": round(torch.cuda.memory_reserved(i) / 2**20, 1),
            "free_mib": round(torch.cuda.mem_get_info(i)[0] / 2**20, 1),
        }
        for i in devices
    ]


def layout(n, ids, cuts=None):
    if not ids or len(set(ids)) != len(ids) or len(ids) > n or any(i < 0 for i in ids):
        raise ValueError("provide distinct CUDA ordinals")
    if cuts is None:
        cuts = [round(i * n / len(ids)) for i in range(1, len(ids))]
    bounds = [0, *cuts, n]
    if len(bounds) != len(ids) + 1 or any(a >= b for a, b in itertools.pairwise(bounds)):
        raise ValueError("expected increasing, interior block cuts")
    return [(ids[i], bounds[i], bounds[i + 1]) for i in range(len(ids))]


class Stage:
    def __init__(
        self,
        raw,
        archive,
        library,
        index,
        blocks,
        cap,
        placement,
        cores,
        asynchronous=True,
        head=False,
        mapped=False,
        peer=None,
        fused=False,
        dense_bits=8,
        head_bits=None,
        relay_router=False,
        selectors=None,
        phase_offload=False,
        share_experts=0,
        mx_ids=None,
    ):
        self.index = index
        self.dev = Device(library, index, cap, fused=fused, dense_bits=dense_bits)
        self.side = Device(library, index, cap, fused=fused, dense_bits=dense_bits)
        self.compute = torch.cuda.Stream(device=index)
        self.branch = torch.cuda.Stream(device=index) if asynchronous else None
        self.blocks = []
        self.head = None
        self.boundaries = None
        self.team = None
        self.relay = None
        if peer is not None:
            if not asynchronous:
                raise ValueError("relay requires asynchronous execution")
            with torch.cuda.device(peer):
                remote = Device(library, peer, cap, fused=relay_router, dense_bits=dense_bits)
            self.relay = Relay(self.side, remote, cap, relay_router, share_experts)
        for desc in blocks:
            subset = placement.get(desc[0])
            if subset is not None and self.team is None and not mapped:
                if not cores:
                    raise ValueError("CPU expert placement requires a pool")
                execute = (
                    self.relay.peer
                    if self.relay is not None
                    else (self.side if self.branch is not None else self.dev)
                )
                self.team = execute.moe.enable_cpu(len(cores), cores)
            block = Block(
                raw,
                archive,
                desc,
                self.dev,
                self.side if asynchronous else None,
                False,
                subset,
                self.relay,
                (selectors or {}).get(desc[0]),
            )
            if subset is not None and (mapped or phase_offload):
                block.bank.map_cold(library)
            if block.routed and mx_ids and len(mx_ids[desc[0]]):
                from mixed import promote

                promote(block.bank, raw, desc[1], mx_ids[desc[0]])
            self.blocks.append(block)
            if len(self.blocks) % 5 == 0:
                torch.cuda.empty_cache()
        if head:
            self.read = (
                raw.tensor("wide_residual_readout.read_logit")
                .to(self.dev.device, torch.float32)
                .sigmoid()
            )
            self.norm = raw.tensor("norm.weight").to(self.dev.device, torch.float32)
            self.head = Linear(self.dev, raw.tensor("output.weight"), bits=head_bits)
        if self.relay:
            torch.cuda.synchronize(peer)
        torch.cuda.synchronize(index)
        torch.cuda.empty_cache()

    def close(self):
        for layer in self.blocks:
            layer.flow = None
        for dev in [self.dev, self.side]:
            dev.moe.close()
        if self.relay:
            self.relay.peer.moe.close()

    def run(self, z, states, positions, width, output=True, lengths=None):
        events = self.boundaries if z.shape[1] == 1 else None
        if events:
            events[0].record()
        for i, (block, state) in enumerate(zip(self.blocks, states, strict=True)):
            z = block(z, state, positions, width, self.branch)
            if events:
                events[i + 1].record()
        if self.head is not None and output:
            if lengths is not None:
                idx = (lengths.long() - 1)[:, None, None, None]
                z = z.gather(1, idx.expand(-1, 1, z.size(2), z.size(3)))
            z = self.head(read_streams(z[:, -1:], self.read, self.norm)).squeeze(1)
            if events:
                events[-1].record()
        return z


class StageState:
    def __init__(self, stage, b, capacity, hot, remember=False):
        self.stage = stage
        self.b = b
        self.capacity = capacity
        self.cache = []
        self.graphs = {}
        self.ready = set()
        with torch.cuda.device(stage.index):
            try:
                for layer in stage.blocks:
                    self.cache.append(layer.state(b, capacity, hot))
                    if remember and isinstance(self.cache[-1][0], History):
                        self.cache[-1][0].remember()
                self.pos = torch.zeros(b, dtype=torch.int32, device=stage.dev.device)
            except BaseException:
                self.close()
                raise

    def close(self):
        with torch.cuda.device(self.stage.index):
            torch.cuda.synchronize()
            self.graphs.clear()
            release(self.cache)
            self.cache.clear()

    def reset(self, start=0, stop=None):
        with torch.cuda.device(self.stage.index):
            for a, b in self.cache:
                if isinstance(a, History):
                    a.invalidate(start, stop)
                else:
                    a[start:stop].zero_()
                    b[start:stop].zero_()
            self.pos[start:stop].zero_()

    def forward(self, z, width, capture=False, output=True, start=0, lengths=None, idle=()):
        s = self.stage
        n, t = z.shape[:2]
        if (
            start < 0
            or n < 1
            or start + n > self.b
            or width > self.capacity
            or t < 1
            or width < t
            or z.shape[2:] != (3, 3072)
            or z.device != s.dev.device
            or z.dtype != torch.float32
            or n * t > s.dev.moe.capacity
        ):
            raise ValueError("unsupported graph input")
        if capture and (t != 1 or not output):
            raise ValueError("one-step graph only")
        states = self.cache
        positions = self.pos
        if n != self.b:
            stop = start + n
            states = [
                (a.slots(start, n) if isinstance(a, History) else a[start:stop], b[start:stop])
                for a, b in self.cache
            ]
            positions = positions[start:stop]
        key = (start, n, width, idle)
        with torch.cuda.device(s.index):
            prior = torch.cuda.current_stream()
            s.compute.wait_stream(prior)
            with torch.cuda.stream(s.compute):
                if not capture or n not in self.ready:
                    counts = None
                    if lengths is not None:
                        counts = torch.tensor(lengths, device=z.device, dtype=torch.int32)
                        pad = (torch.arange(t, device=z.device)[None, :] >= counts[:, None])[
                            :, :, None
                        ]
                        tail = (
                            counts.long()[:, None, None]
                            + torch.arange(3, device=z.device)[None, :, None]
                        )
                        states = [
                            (a, b) if isinstance(a, History) else (a, b, (pad, tail))
                            for a, b in states
                        ]
                    y = s.run(z, states, positions, width, output, counts)
                    if t == 1 and output:
                        self.ready.add(n)
                    positions.add_(t if counts is None else counts)
                else:
                    if key not in self.graphs:
                        buf = torch.empty_like(z, memory_format=torch.contiguous_format)
                        graph = torch.cuda.CUDAGraph()
                        from prompt_graph import project_valid_rows

                        # Use one immutable mask per captured gap pattern. A
                        # dummy row may advance its cache, never its experts.
                        with project_valid_rows(s, n, bool(idle)) as masks:
                            for device, (_, mask) in masks.items():
                                for hole in idle:
                                    mask[hole].fill_(True)
                                s.compute.wait_stream(torch.cuda.current_stream(device))
                            with torch.cuda.graph(graph, stream=s.compute):
                                out = s.run(buf, states, positions, width, True)
                                positions.add_(1)
                        self.graphs[key] = (buf, out, graph, masks)
                    buf, y, g, _ = self.graphs[key]
                    buf.copy_(z)
                    g.replay()
            prior.wait_stream(s.compute)
            # A result allocated on the computation stream may be read by the
            # caller only until the following invocation (copy to retain it).
            y.record_stream(prior)
            return y


class Model:
    def __init__(
        self,
        snapshot,
        archive,
        library,
        devices,
        cuts=None,
        cap=256,
        placement=None,
        cores=None,
        asynchronous=True,
        check=True,
        progress=None,
        mapped=False,
        relay=False,
        fused=False,
        dense_bits=8,
        head_bits=None,
        relay_router=False,
        group_prefill=False,
        lanes=False,
        wide_rows=False,
        assignment=None,
        selectors=None,
        phase_offload=False,
        share_experts=0,
        direct_cold=False,
        prefetch_cold=False,
        overlap_cold=False,
        transfer_modes=None,
        mx_ids=None,
    ):
        started = time.perf_counter()
        if mx_ids and (not lanes or not wide_rows or share_experts):
            raise ValueError("mixed precision needs interleaved wide expert banks")
        if share_experts and (
            not relay
            or relay_router
            or not asynchronous
            or placement
            or not assignment
            or any(m != "late" for _, m in assignment.values())
        ):
            raise ValueError("shards need a resident late relay on every stage")
        if relay_router and (not fused or not relay):
            raise ValueError("the remote router requires --fused and --relay")
        if assignment is not None:
            if set(assignment) != set(devices) or {i for i, _ in assignment.values()} != set(
                devices
            ):
                raise ValueError("one bank assignment per stage and per worker required")
            for owner, (worker, mode) in assignment.items():
                if mode not in (("serial", "local") if owner == worker else ("early", "late")):
                    raise ValueError("inconsistent assignment")
                if mode == "early" and not fused:
                    raise ValueError("early routing requires fused operators")
        self.devices = devices
        self.cap = cap
        self.stages = []
        if not torch.cuda.is_available() or max(devices) >= torch.cuda.device_count():
            raise ValueError("missing device")
        if check:
            verify(snapshot)
            check_archive(archive, coverage(snapshot)[0])
        raw = Store(snapshot, list(HEADERS), False)
        p = json.loads((Path(snapshot) / "params.json").read_text(encoding="utf-8"))
        specs = pattern(p["hybrid_layer_pattern"])
        self.embeddings = raw.tensor("tok_embeddings.weight")
        self.vocab = self.embeddings.shape[0]
        require(self.embeddings.shape == (262144, 3072), "unexpected embeddings")
        placement = placement or {}
        cores = cores or {}
        if any(i not in {j for j, _, m in specs if m.endswith("E")} for i in placement):
            raise ValueError("unexpected placement block")
        try:
            for offset, (gpu, a, b) in enumerate(layout(len(specs), devices, cuts)):
                peer = devices[(offset + 1) % len(devices)] if relay else None
                parallel, move_router = asynchronous, relay_router
                if assignment is not None:
                    worker, mode = assignment[gpu]
                    peer = None if worker == gpu else worker
                    parallel, move_router = mode != "serial", mode == "early"
                with torch.cuda.device(gpu):
                    self.stages.append(
                        Stage(
                            raw,
                            archive,
                            library,
                            gpu,
                            specs[a:b],
                            cap,
                            placement,
                            cores.get(gpu if peer is None else peer),
                            parallel,
                            b == len(specs),
                            mapped,
                            peer,
                            fused,
                            dense_bits,
                            head_bits,
                            move_router,
                            selectors,
                            phase_offload,
                            share_experts,
                            mx_ids,
                        )
                    )
                    stage = self.stages[-1]
                    if assignment is not None:
                        from stream_queue import bind

                        for layer in stage.blocks:
                            if layer.routed:
                                layer.flow = bind(layer, stage.compute, stage.branch)
                    target = (
                        stage.relay.peer if stage.relay else (stage.side if parallel else stage.dev)
                    )
                    target.moe.group_prefill = group_prefill
                    target.moe.wide_rows = wide_rows
                    target.moe.direct_cold = direct_cold
                    target.moe.prefetch = prefetch_cold
                    target.moe.overlap_cold = overlap_cold
                    stage.expert_queue = target.moe
                    if transfer_modes:
                        for layer in stage.blocks:
                            if layer.routed and layer.index in transfer_modes:
                                layer.bank.transfer = transfer_modes[layer.index]
                    target.moe.split_limit = max(
                        (
                            block.bank.cold_count
                            for block in stage.blocks
                            if block.routed and (overlap_cold or block.bank.transfer == "overlap")
                        ),
                        default=0,
                    )
                    if lanes:
                        for layer in stage.blocks:
                            if layer.routed and (
                                layer.bank.table is None or layer.bank.shard or wide_rows
                            ):
                                layer.bank.repack_lanes(library)
                                if layer.home is not None:
                                    layer.home.repack_lanes(library)
                        torch.cuda.synchronize(target.device)
                        torch.cuda.empty_cache()
                    if progress:
                        progress(
                            "stage",
                            gpu,
                            a,
                            b,
                            round(time.perf_counter() - started, 2),
                            memory([gpu]),
                        )
        except BaseException:
            self.close()
            raise

    def close(self):
        for s in self.stages:
            s.close()
        self.stages.clear()

    def record(self, callback):
        for s in self.stages:
            for layer in s.blocks:
                if layer.routed:
                    layer.recorder = callback

    def offload_stats(self):
        return [stage.expert_queue.offload_stats() for stage in self.stages]

    def context(self, b, capacity, hot=None, remember=False):
        return Context(self, b, capacity, hot, remember)


class Context:
    def __init__(self, model, b, capacity, hot, remember=False):
        if remember and (hot is None or hot < 1):
            raise ValueError("selection caching requires --hot")
        if not 1 <= b <= min(model.cap, 256) or not 1 <= capacity <= 2**20 or b * capacity > 2**24:
            raise ValueError("bad request dimensions")
        self.model = model
        if b > 4 and any(s.relay and s.relay.router for s in model.stages):
            raise ValueError("remote router decode workspace supports at most four requests")
        self.b = b
        self.capacity = capacity
        self.lengths = [0] * b
        self.after_submit = None
        self.ragged_limit = min(capacity, hot or capacity, 2048)
        self.parts = []
        try:
            for s in model.stages:
                self.parts.append(StageState(s, b, capacity, hot, remember))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        for s in self.parts:
            s.close()
        self.parts.clear()

    def reset(self, slot=None):
        if slot is not None and not 0 <= slot < self.b:
            raise ValueError("invalid slot id")
        i, j = (0, self.b) if slot is None else (slot, slot + 1)
        for s in self.parts:
            s.reset(i, j)
        self.lengths[i:j] = [0] * (j - i)

    def run(self, ids, capture=False, width=None, output=True, start=0, lengths=None, idle=()):
        """Optionally batch right-padded, fresh prompts in an initial window.

        The padded suffix is always in the causal future. The initial window
        cannot wrap a K/V ring or take the sparse retrieval path. Each real
        append replaces its row before it becomes visible.
        """
        if (
            not self.parts
            or ids.device.type != "cpu"
            or ids.dtype != torch.long
            or ids.ndim != 2
            or start < 0
            or start + ids.shape[0] > self.b
            or ids.numel() > self.model.cap
            or not ids.numel()
        ):
            raise ValueError("invalid CPU token matrix")
        stop = start + ids.shape[0]
        if type(idle) is not tuple or (
            idle
            and (
                not capture
                or not output
                or ids.shape[1] != 1
                or len(ids) > 4
                or any(type(i) is not int or not 0 < i < len(ids) - 1 for i in idle)
                or tuple(sorted(set(idle))) != idle
            )
        ):
            raise ValueError("only distinct interior holes in a four-row decode may be idle")
        if lengths is not None:
            if (
                capture
                or not output
                or ids.shape[1] < 2
                or ids.shape[1] > self.ragged_limit
                or any(self.lengths[start:stop])
                or len(lengths) != len(ids)
                or any(type(v) is not int or not 1 <= v <= ids.shape[1] for v in lengths)
                or max(lengths) != ids.shape[1]
                or (width is not None and width != ids.shape[1])
            ):
                raise ValueError("ragged prefill requires a fresh contiguous nonsparse window")
            ends = list(lengths)
        else:
            ends = [a + ids.shape[1] for a in self.lengths[start:stop]]
        width = max(ends) if width is None else width
        if max(ends) > width or width > self.capacity:
            raise ValueError("context too small")
        if int(ids.min()) < 0 or int(ids.max()) >= self.model.vocab:
            raise ValueError("token outside vocabulary")
        z = self.model.embeddings[ids].to(
            device=self.parts[0].stage.dev.device, dtype=torch.float32
        )
        z = z.unsqueeze(2).expand(-1, -1, 3, -1).contiguous()
        for part in self.parts:
            z = z.to(part.stage.dev.device)
            z = part.forward(z, width, capture, output, start, lengths, idle)
            if capture and self.after_submit and part is self.parts[0]:
                self.after_submit()
        self.lengths[start:stop] = ends
        return z

    def prefill(self, ids, start=0):
        if (
            ids.ndim != 2
            or not ids.numel()
            or start < 0
            or start + len(ids) > self.b
            or max(self.lengths[start : start + len(ids)]) + ids.shape[1] > self.capacity
        ):
            raise ValueError("invalid prompt")
        step = self.model.cap // len(ids)
        for i in range(0, ids.shape[1], step):
            out = self.run(ids[:, i : i + step], output=(i + step >= ids.shape[1]), start=start)
        return out


class Profile:
    """Accumulate counts on-device. Never serialize prompt ids or text."""

    def __init__(self):
        self.counts = {}
        self.scratch = {}

    def __call__(self, block, ids):
        key = block
        if key not in self.counts:
            self.counts[key] = torch.zeros(512, dtype=torch.long, device=ids.device)
        n = ids.numel()
        if key not in self.scratch or self.scratch[key][0].numel() < n:
            size = max(n, 40)
            self.scratch[key] = (
                torch.empty(size, dtype=torch.long, device=ids.device),
                torch.ones(size, dtype=torch.long, device=ids.device),
            )
        flat, one = self.scratch[key]
        flat[:n].copy_(ids.flatten())
        self.counts[key].scatter_add_(0, flat[:n], one[:n])

    def result(self):
        return {str(k): v.tolist() for k, v in self.counts.items()}


def counts_by_block(profile):
    out = {}
    for k, counts in profile.items():
        a = np.asarray(counts)
        if (
            a.shape != (512,)
            or a.dtype.kind not in "iu"
            or a.min() < 0
            or a.max() > 10**12
            or a.sum() == 0
            or int(k) in out
        ):
            raise ValueError("bad counts")
        out[int(k)] = a.astype(np.int64)
    return out


def placement(profile, keep):
    if not 1 <= keep < 512:
        raise ValueError("expected 1..511 GPU experts")
    return {
        k: np.sort(np.argsort(-a, kind="stable")[:keep])
        for k, a in counts_by_block(profile).items()
    }


def budget_placement(
    profile, devices, cuts, budgets, relay=False, targets=None, min_keep=1, pinned=None
):
    """Minimize total observed misses for fixed counts of equal-sized cold experts.

    The budget order is the physical device order. In relay mode the first
    stage stores its experts on device 1. Keep at least one expert per bank.
    Break equal-frequency ties by filling the fewest partially placed banks
    for that frequency, to avoid paying for extra host dispatches.
    """
    spans = layout(40, devices, cuts)
    require(len(budgets) == len(spans), "provide one cold count per device")
    if targets is not None and sorted(targets) != sorted(devices):
        raise ValueError("target order must be a permutation of device ordinals")
    counts = counts_by_block(profile)
    require(type(min_keep) is int and 1 <= min_keep <= 512, "bad resident minimum")
    require(all(0 <= k < 40 for k in counts), "bad block id")
    require(len({int(a.sum()) for a in counts.values()}) == 1, "inconsistent calibration lengths")
    out = {}
    for i, (_, start, stop) in enumerate(spans):
        index = (i + int(relay)) % len(spans) if targets is None else devices.index(targets[i])
        limit = budgets[index]
        layers = sorted(k for k in counts if start <= k < stop)
        if type(limit) is not int or not 0 <= limit <= (512 - min_keep) * len(layers):
            raise ValueError("impossible per-device cold count")
        if not limit:
            continue
        if pinned is not None:
            require(
                all(k in pinned for k in layers)
                and sum(len(pinned[k]) for k in layers) == (min_keep - 1) * len(layers),
                "protected count disagrees with stage reservation",
            )
        order = {}
        for k in layers:
            ranks = np.argsort(-counts[k], kind="stable")[::-1]
            if pinned is not None:
                ids = np.asarray(pinned[k])
                require(
                    ids.ndim == 1
                    and ids.dtype.kind in "iu"
                    and len(ids) < 512
                    and np.unique(ids).size == len(ids)
                    and np.all((ids >= 0) & (ids < 512)),
                    "invalid protected expert list",
                )
                ranks = ranks[~np.isin(ranks, ids)]
            order[k] = ranks[:-1] if pinned is not None else ranks[: 512 - min_keep]
        by_freq = {}
        for k, ids in order.items():
            for j in ids:
                by_freq.setdefault(int(counts[k][j]), {}).setdefault(k, []).append(j)
        cold = {}
        for _, buckets in sorted(by_freq.items()):
            keys = sorted(buckets, key=lambda k: (k not in cold, -len(buckets[k]), k))
            for k in keys:
                ids = buckets[k][:limit]
                cold.setdefault(k, []).extend(ids)
                limit -= len(ids)
                if not limit:
                    break
            if not limit:
                break
        for k, ids in cold.items():
            keep = np.ones(512, dtype=bool)
            keep[ids] = False
            out[k] = np.flatnonzero(keep)
    require(sum(512 - len(v) for v in out.values()) == sum(budgets), "budget mismatch")
    return out


def plan_profile(
    snapshot, counts, keep, devices, cuts, budgets, relay, targets=None, min_keep=1, pinned=None
):
    p = json.loads((Path(snapshot) / "params.json").read_text(encoding="utf-8"))
    expected = {i for i, _, name in pattern(p["hybrid_layer_pattern"]) if name.endswith("E")}
    require(len(counts) == 28 and {int(k) for k in counts} == expected, "incomplete profile")
    if budgets is None:
        return placement(counts, keep if keep is not None else 496)
    return budget_placement(counts, devices, cuts, budgets, relay, targets, min_keep, pinned)
