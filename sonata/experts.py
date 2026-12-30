"""Bounded, stage-local expert caching backed by read-only checkpoint tensors."""

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import torch


@dataclass
class Entry:
    future: object
    consumed: object = None


class ExpertCache:
    """One producer per stage, one projection triplet of lookahead.

    The owner alone changes the LRU. The producer waits on the last read of an
    evicted entry, not on all work on the device. Only the chosen experts move.
    """

    def __init__(self, device, dtype, slots):
        if slots < 2:
            raise ValueError("at least two experts must fit per cache")
        self.device = torch.device(device)
        self.dtype = dtype
        self.slots = slots
        self.cache = OrderedDict()
        self.lock = Lock()
        self.io = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.producer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sonata-weights")
        self.hits = self.misses = self.source_bytes = 0

    @torch.inference_mode()
    def _load(self, triplet, retired):
        if retired is not None:
            if retired.consumed is not None:
                retired.consumed.synchronize()
            retired.future = None
        if self.io is None:
            return tuple(t.materialize(self.device, self.dtype) for t in triplet), None
        with torch.cuda.stream(self.io):
            rows = tuple(t.materialize(self.device, self.dtype) for t in triplet)
            ready = self.io.record_event()
        return rows, ready

    def _reserve(self, layer, i, experts):
        k = (layer, i)
        if k in self.cache:
            self.hits += 1
            self.cache.move_to_end(k)
            return self.cache[k]
        self.misses += 1
        retired = self.cache.popitem(last=False)[1] if len(self.cache) == self.slots else None
        tensors = experts[i]
        self.source_bytes += sum(w.nbytes for w in tensors)
        entry = Entry(self.producer.submit(self._load, tensors, retired))
        self.cache[k] = entry
        return entry

    def selected(self, layer, experts, ids):
        """Use resident choices before allocating any misses. Borrow until the next step."""
        if not ids:
            return
        with self.lock:
            compute = torch.cuda.current_stream(self.device) if self.io is not None else None
            ids = sorted(ids, key=lambda i: (layer, i) not in self.cache)
            entry = self._reserve(layer, ids[0], experts)
            for j, i in enumerate(ids):
                rows, ready = entry.future.result()
                if compute is not None:
                    compute.wait_event(ready)
                    if entry.consumed is not None:
                        compute.wait_event(entry.consumed)
                following = self._reserve(layer, ids[j + 1], experts) if j + 1 < len(ids) else None
                try:
                    yield i, rows
                finally:
                    if compute is not None:
                        entry.consumed = compute.record_event()
                entry = following

    def stats(self):
        return {
            "device": str(self.device),
            "slots": self.slots,
            "hits": self.hits,
            "misses": self.misses,
            "source_bytes": self.source_bytes,
            "resident": len(self.cache),
        }

    def close(self):
        with self.lock:
            self.producer.shutdown(wait=True)
            for entry in self.cache.values():
                if entry.consumed is not None:
                    entry.consumed.synchronize()
            self.cache.clear()


class HotExperts:
    """Copy a bounded subset of a layer to its accelerator, without paging on misses.

    First-use counts select experts from a prompt chunk. Once filled, the set is
    fixed for the lifetime of the model. CPU copies remain available. Only route
    counts and loaded weights survive the call.
    """

    def __init__(self, device, dtype, limit):
        self.device, self.dtype, self.limit = torch.device(device), dtype, limit
        self.entries = {}
        self.enabled = True
        self.device_rows = self.cpu_rows = self.weight_bytes = 0
        self.ready = None

    def _copy(self, w):
        if isinstance(w, torch.Tensor):
            return w.to(self.device, self.dtype, non_blocking=True)
        return w.materialize(self.device, self.dtype)

    def select(self, experts, picks):
        if not self.enabled:
            return {}
        if self.ready is not None:
            torch.cuda.current_stream(self.device).wait_event(self.ready)
        counts = Counter(picks.flatten().tolist())
        remaining = self.limit - len(self.entries)
        if remaining:
            candidates = sorted(
                (k for k in counts if k not in self.entries), key=lambda k: (-counts[k], k)
            )
            for k in candidates[:remaining]:
                matrices = tuple(self._copy(w) for w in experts[k])
                self.entries[k] = matrices
                self.weight_bytes += sum(w.numel() * w.element_size() for w in matrices)
            if candidates and self.device.type == "cuda":
                self.ready = torch.cuda.current_stream(self.device).record_event()
        for k, n in counts.items():
            if k in self.entries:
                self.device_rows += n
            else:
                self.cpu_rows += n
        return self.entries

    def stats(self):
        return {
            "device": str(self.device),
            "limit": self.limit,
            "resident": len(self.entries),
            "device_rows": self.device_rows,
            "cpu_rows": self.cpu_rows,
            "weight_bytes": self.weight_bytes,
        }


def host_inputs(x, picks, weights, dtype, *, fp32=False):
    """Issue all device-to-host copies before waiting. Hold the fence until the first CPU read."""
    if not x.is_cuda:
        return x.to(dtype), picks, weights if fp32 else weights.to(dtype), None
    host = x.to(device="cpu", dtype=dtype, non_blocking=True)
    ids = picks.to(device="cpu", non_blocking=True)
    scale = weights.to(device="cpu", dtype=torch.float32 if fp32 else dtype, non_blocking=True)
    return host, ids, scale, torch.cuda.current_stream(x.device).record_event()


def dispatch(w, x, picks, weights, project, *, fp32=False, device_x=None):
    """One routing decision transfer per layer, shared by eager and paged experts.

    topk returns distinct experts for each token. Each expert's rows remain
    in token order. Cache hits can execute first without reordering the sum.
    """
    one = len(picks) == 1
    if one:
        columns = {expert: j for j, expert in enumerate(picks[0].tolist())}
        ids = sorted(columns)
    elif picks.device.type == "cpu":
        # CPU nonzero needs no device synchronization or Python token loop.
        ids = picks.unique().tolist()
        routes = {i: torch.where(picks == i) for i in ids}
    else:
        groups = {}
        for row, chosen in enumerate(picks.tolist()):
            for col, expert in enumerate(chosen):
                groups.setdefault(expert, []).append((row, col))
        ids = sorted(groups)
        positions = torch.tensor(
            [loc for expert in ids for loc in groups[expert]], device=x.device, dtype=torch.long
        )
        slices = positions.split([len(groups[i]) for i in ids])
        routes = {i: v.unbind(1) for i, v in zip(ids, slices, strict=True)}
    group = w["experts"]
    result = torch.zeros_like(x, dtype=torch.float32 if fp32 else x.dtype)
    pending = {}
    cold = ids
    transfers = {}
    ready = None
    if "hot" in w:
        resident = w["hot"].select(group, picks)
        cold = []
        for i in ids:
            if i not in resident:
                cold.append(i)
                continue
            if one:
                value, scale = device_x, weights[:, columns[i], None]
            else:
                row, col = routes[i]
                value = device_x.index_select(0, row.to(device_x.device, non_blocking=True))
                scale = weights[row, col, None]
            part = project(value, resident[i])
            transfers[i] = (part.to(result.device, result.dtype, non_blocking=True), scale)
        if transfers and device_x.is_cuda:
            ready = torch.cuda.current_stream(device_x.device).record_event()
    selected = (
        w["pool"].selected(w["layer_id"], group, cold)
        if "pool" in w
        else ((i, group[i]) for i in cold)
    )
    for i, matrices in selected:
        if one:
            value, scale = x, weights[:, columns[i], None]
        else:
            row, col = routes[i]
            value, scale = x.index_select(0, row), weights[row, col, None]
        part = project(value, matrices)
        del matrices
        pending[i] = part.to(result.dtype) * scale
    if ready is not None:
        ready.synchronize()
    for i, (part, scale) in transfers.items():
        pending[i] = part * scale
    for i in ids:
        if one:
            result.add_(pending.pop(i))
        else:
            result.index_add_(0, routes[i][0], pending.pop(i))
    return result
