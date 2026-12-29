"""Native text runtime over PocketRoute's packed expert files.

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
    ):
        self.index = index
        self.dev = Device(library, index, cap, fused=fused, dense_bits=dense_bits)
        self.side = Device(library, index, cap, fused=fused, dense_bits=dense_bits)
        self.compute = torch.cuda.Stream(device=index)
        self.branch = torch.cuda.Stream(device=index) if asynchronous else None
        self.blocks = []
        self.head = None
        self.team = None
        self.relay = None
        if peer is not None:
            if not asynchronous:
                raise ValueError("relay requires asynchronous execution")
            with torch.cuda.device(peer):
                remote = Device(library, peer, cap, fused=relay_router, dense_bits=dense_bits)
            self.relay = Relay(self.side, remote, cap, relay_router)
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
            )
            if subset is not None and mapped:
                block.bank.map_cold(library)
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
        for dev in [self.dev, self.side]:
            dev.moe.close()
        if self.relay:
            self.relay.peer.moe.close()

    def run(self, z, states, positions, width, output=True):
        for block, state in zip(self.blocks, states, strict=True):
            z = block(z, state, positions, width, self.branch)
        if self.head is not None and output:
            z = self.head(read_streams(z[:, -1:], self.read, self.norm)).squeeze(1)
        return z


class StageState:
    def __init__(self, stage, b, capacity, hot):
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
                if not isinstance(a, History):
                    a[start:stop].zero_()
                    b[start:stop].zero_()
            self.pos[start:stop].zero_()

    def forward(self, z, width, capture=False, output=True, start=0):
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
        key = (start, n, width)
        with torch.cuda.device(s.index):
            prior = torch.cuda.current_stream()
            s.compute.wait_stream(prior)
            with torch.cuda.stream(s.compute):
                if not capture or n not in self.ready:
                    y = s.run(z, states, positions, width, output)
                    if t == 1 and output:
                        self.ready.add(n)
                    positions.add_(t)
                else:
                    if key not in self.graphs:
                        buf = torch.empty_like(z, memory_format=torch.contiguous_format)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=s.compute):
                            out = s.run(buf, states, positions, width, True)
                            positions.add_(1)
                        self.graphs[key] = (buf, out, graph)
                    buf, y, g = self.graphs[key]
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
    ):
        started = time.perf_counter()
        if relay_router and (not fused or not relay):
            raise ValueError("the remote router requires --fused and --relay")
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
                            cores.get(peer if relay else gpu),
                            asynchronous,
                            b == len(specs),
                            mapped,
                            peer,
                            fused,
                            dense_bits,
                            head_bits,
                            relay_router,
                        )
                    )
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

    def context(self, b, capacity, hot=None):
        return Context(self, b, capacity, hot)


class Context:
    def __init__(self, model, b, capacity, hot):
        if not 1 <= b <= min(model.cap, 256) or not 1 <= capacity <= 2**20 or b * capacity > 2**24:
            raise ValueError("bad request dimensions")
        self.model = model
        if b > 4 and any(s.relay and s.relay.router for s in model.stages):
            raise ValueError("remote router decode workspace supports at most four requests")
        self.b = b
        self.capacity = capacity
        self.lengths = [0] * b
        self.parts = []
        try:
            for s in model.stages:
                self.parts.append(StageState(s, b, capacity, hot))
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

    def run(self, ids, capture=False, width=None, output=True, start=0):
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
            z = part.forward(z, width, capture, output, start)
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


def budget_placement(profile, devices, cuts, budgets, relay=False):
    """Minimize total observed misses for fixed counts of equal-sized cold experts.

    The budget order is the physical device order. In relay mode the first
    stage stores its experts on device 1. Keep at least one expert per bank.
    Break equal-frequency ties by filling the fewest partially placed banks
    for that frequency, to avoid paying for extra host dispatches.
    """
    spans = layout(40, devices, cuts)
    require(len(budgets) == len(spans), "provide one cold count per device")
    counts = counts_by_block(profile)
    require(all(0 <= k < 40 for k in counts), "bad block id")
    require(len({int(a.sum()) for a in counts.values()}) == 1, "inconsistent calibration lengths")
    out = {}
    for i, (_, start, stop) in enumerate(spans):
        limit = budgets[(i + int(relay)) % len(spans)]
        layers = sorted(k for k in counts if start <= k < stop)
        if type(limit) is not int or not 0 <= limit <= 511 * len(layers):
            raise ValueError("impossible per-device cold count")
        if not limit:
            continue
        order = {k: np.argsort(-counts[k], kind="stable")[::-1][:-1] for k in layers}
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


def plan_profile(snapshot, counts, keep, devices, cuts, budgets, relay):
    p = json.loads((Path(snapshot) / "params.json").read_text(encoding="utf-8"))
    expected = {i for i, _, name in pattern(p["hybrid_layer_pattern"]) if name.endswith("E")}
    require(len(counts) == 28 and {int(k) for k in counts} == expected, "incomplete profile")
    if budgets is None:
        return placement(counts, keep if keep is not None else 496)
    return budget_placement(counts, devices, cuts, budgets, relay)
