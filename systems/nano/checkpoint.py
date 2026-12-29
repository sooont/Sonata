"""Two-tier, slot-private reuse of exact prompt prefixes.

The K/V and sparse index rows before a checkpoint are immutable while
the slot is extended. Only the recurrent and convolutional states require
snapshot copies. Store these in bounded pinned host buffers. Token ids,
user keys and completions are never stored in the index.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from native import History


@dataclass(frozen=True, slots=True)
class Entry:
    length: int
    position: int
    digest: bytes


def fingerprint(ids, length):
    return hashlib.sha256(np.asarray(ids[:length], dtype="<i4").tobytes()).digest()


class Slot:
    """Retain the first common boundary and optionally a later boundary."""

    def __init__(self, count):
        if type(count) is not int or count not in (1, 2):
            raise ValueError("expect one or two checkpoints per slot")
        self.count = count
        self.key = None
        self.entries = []

    def begin(self, key, ids):
        if key is None or self.key != key:
            self.entries.clear()
            self.key = key
            return None
        # A strict prefix leaves at least one token to produce fresh logits.
        while self.entries:
            last = self.entries[-1]
            if last.length < len(ids) and fingerprint(ids, last.length) == last.digest:
                return last
            self.entries.pop()
        return None

    def append(self, ids, length):
        if (
            self.key is None
            or type(length) is not int
            or not 0 < length < len(ids)
            or (self.entries and length <= self.entries[-1].length)
        ):
            raise ValueError("invalid checkpoint boundary")
        if len(self.entries) == self.count:
            self.entries.pop()
        mark = Entry(length, len(self.entries), fingerprint(ids, length))
        self.entries.append(mark)
        return mark


class StageCopies:
    """Save only mutable state. All transfers run in the ordering stream for this device."""

    def __init__(self, part, count):
        self.part = part
        self.device = part.pos.device
        self.states = []
        self.kv = []
        for a, b in part.cache:
            if isinstance(a, History):
                self.kv.append(a)
            else:
                self.states.extend([a, b])
        if any(
            t.dtype != torch.float32 or not t.is_contiguous() or t.shape[0] != part.b
            for t in self.states
        ):
            raise ValueError("incompatible recurrent state")
        self.sizes = [t[0].numel() for t in self.states]
        self.host = torch.empty(
            (part.b, count, sum(self.sizes)),
            dtype=torch.float32,
            pin_memory=self.device.type == "cuda",
        )

    def copy(self, slot, mark, restore):
        # The caller's current stream waits on the completed stage. Later
        # stage invocations wait on that stream before writing the slot.
        # Different devices may perform these transfers concurrently.
        if self.states:
            rows = self.host[slot, mark.position].split(self.sizes)
            for state, cpu in zip(self.states, rows, strict=True):
                row = state[slot].view(-1)
                dst, src = (row, cpu) if restore else (cpu, row)
                dst.copy_(src, non_blocking=True)
        if restore:
            for history in self.kv:
                history.rewind(slot, mark.length)
            self.part.pos[slot].fill_(mark.length)


class Checkpoints:
    def __init__(self, ctx, count, chunk):
        if not 1 <= chunk <= ctx.model.cap:
            raise ValueError("checkpoint chunks must fit the model workspace")
        self.ctx = ctx
        self.chunk = chunk
        self.indices = [Slot(count) for _ in range(ctx.b)]
        self.copies = [StageCopies(p, count) for p in ctx.parts]
        self.host_bytes = sum(p.host.numel() * p.host.element_size() for p in self.copies)

    def begin(self, slot, key, ids):
        mark = self.indices[slot].begin(key, ids)
        if mark is None:
            self.ctx.reset(slot)
            start = 0
        else:
            for part in self.copies:
                part.copy(slot, mark, True)
            start = mark.length
            self.ctx.lengths[slot] = start
        end = (len(ids) - 1) // self.chunk * self.chunk
        target = end if key is not None and end >= max(256, self.chunk) and end > start else None
        return start, target

    def commit(self, slot, ids, length):
        if self.ctx.lengths[slot] != length or length % self.chunk:
            raise ValueError("only commit completed chunk boundaries")
        mark = self.indices[slot].append(ids, length)
        for part in self.copies:
            part.copy(slot, mark, False)
