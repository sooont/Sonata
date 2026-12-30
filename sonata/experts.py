"""Bounded, stage-local expert caching backed by read-only checkpoint tensors."""

from collections import OrderedDict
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


def dispatch(w, x, picks, weights, project, *, fp32=False):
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
    selected = (
        w["pool"].selected(w["layer_id"], group, ids)
        if "pool" in w
        else ((i, group[i]) for i in ids)
    )
    result = torch.zeros_like(x, dtype=torch.float32 if fp32 else x.dtype)
    pending = {}
    for i, matrices in selected:
        if one:
            value, scale = x, weights[:, columns[i], None]
        else:
            row, col = routes[i]
            value, scale = x.index_select(0, row), weights[row, col, None]
        part = project(value, matrices)
        del matrices
        pending[i] = part.to(result.dtype) * scale
    for i in ids:
        if one:
            result.add_(pending.pop(i))
        else:
            result.index_add_(0, routes[i][0], pending.pop(i))
    return result
