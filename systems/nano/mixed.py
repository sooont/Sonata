"""Replace selected IQ2 rows with the publisher's original MXFP4 data.

A map entry below zero addresses the cold partition. Entries [0,512)
index compact resident IQ2 weights. Entries 512 and up index native
MXFP4 weights. The selected projections are stored once on the device.
"""

import numpy as np
import torch
from codec import check
from pack import K, dimensions, load_slice
from source import require

NATIVE_BYTES = 4096 * 768 * 17 // 32
UPGRADE_BYTES = 2 * NATIVE_BYTES - sum(int(np.prod(dimensions(k)[1:])) for k in K)


def select(counts, number, order=None, widths=None):
    from engine import counts_by_block

    require(type(number) is int and 1 <= number < 512, "invalid upgrade count")
    scores = counts_by_block(counts)
    require(len({int(a.sum()) for a in scores.values()}) == 1, "inconsistent calibration lengths")
    widths = {k: number for k in scores} if widths is None else widths
    require(
        set(widths) == set(scores)
        and all(type(v) is int and 0 <= v < 512 for v in widths.values())
        and sum(widths.values()) == len(scores) * number,
        "invalid layer allocations",
    )
    ids = {k: np.argsort(-a, kind="stable")[: widths[k]] for k, a in scores.items()}
    if order is not None:
        require(set(order) == {str(k) for k in scores}, "missing layer ranking")
        for k in ids:
            v = order[str(k)]
            require(
                isinstance(v, list)
                and len(v) == 512
                and all(type(i) is int for i in v)
                and sorted(v) == list(range(512)),
                "invalid expert ranking",
            )
            ids[k] = np.array(v[: widths[k]], dtype=np.int64)
    mass = sum(int(scores[k][v].sum()) for k, v in ids.items())
    return ids, mass / sum(int(a.sum()) for a in scores.values())


def remap(table, ids):
    table = np.arange(512, dtype=np.int32) if table is None else table.copy()
    ids = np.asarray(ids)
    require(
        table.shape == (512,)
        and table.dtype == np.int32
        and ids.ndim == 1
        and ids.dtype.kind in "iu"
        and 0 < len(ids) < 512
        and ids.min() >= 0
        and ids.max() < 512
        and np.unique(ids).size == len(ids),
        "invalid mixed expert selection",
    )
    require((table[ids] >= 0).all(), "an upgraded expert must remain resident")
    table[ids] = 512 + np.arange(len(ids), dtype=np.int32)
    keep = np.flatnonzero((table >= 0) & (table < 512))
    require(len(keep) > 0, "retain at least one IQ2 row")
    src = table[keep].astype(np.int64)
    table[keep] = np.arange(len(keep), dtype=np.int32)
    return table, src


def native(store, layer, ids, proj):
    payload = np.empty((len(ids), NATIVE_BYTES), dtype=np.uint8)
    for i, j in enumerate(ids):
        w, s = load_slice(store.table, store.maps, layer, int(j), proj)
        check(w, s)
        payload[i, : w.size] = w.reshape(-1)
        payload[i, w.size :] = s.reshape(-1)
    return torch.from_numpy(payload)


def promote(bank, store, layer, ids):
    require(not bank.lanes and not bank.shard and not bank.mx, "expected original row order")
    table, src = remap(bank.route if bank.table is not None else None, ids)
    idx = torch.from_numpy(src).to(bank.device)
    # Compact before copying in the native rows to keep peak VRAM bounded.
    bank.up = bank.up.index_select(0, idx)
    bank.down = bank.down.index_select(0, idx)
    bank.mx = [native(store, layer, ids, p).to(bank.device) for p in K]
    bank.route = table
    bank.table = torch.from_numpy(table).to(bank.device)
    require(
        bank.up.size(0) + len(ids) + int((table < 0).sum()) == 512, "mixed bank capacity mismatch"
    )
