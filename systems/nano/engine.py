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
    ):
        self.index = index
        self.dev = Device(library, index, cap)
        self.side = Device(library, index, cap)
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
                remote = Device(library, peer, cap)
            self.relay = Relay(self.side, remote, cap)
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
            self.head = Linear(self.dev, raw.tensor("output.weight"))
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
    ):
        started = time.perf_counter()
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

    def __call__(self, block, ids):
        key = block
        if key not in self.counts:
            self.counts[key] = torch.zeros(512, dtype=torch.long, device=ids.device)
        flat = ids.flatten()
        self.counts[key].scatter_add_(0, flat, torch.ones_like(flat))

    def result(self):
        return {str(k): v.tolist() for k, v in self.counts.items()}


def placement(profile, keep):
    if not 1 <= keep < 512:
        raise ValueError("expected 1..511 GPU experts")
    out = {}
    for k, counts in profile.items():
        a = np.asarray(counts)
        if (
            a.shape != (512,)
            or a.dtype.kind not in "iu"
            or a.min() < 0
            or a.max() > 10**12
            or a.sum() == 0
        ):
            raise ValueError("bad counts")
        out[int(k)] = np.sort(np.argsort(-a.astype(np.int64), kind="stable")[:keep])
    return out
