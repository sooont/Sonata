"""Differential test of a changed suffix after a slot has advanced past a snapshot."""

import time

import torch
from checkpoint import Checkpoints
from source import require


@torch.inference_mode()
def verify_prefix(model, prompts, o):
    batch = len(prompts)
    chunk = min(o.cap, 128)
    steps = 8
    cuts = [(len(p) - 1) // chunk * chunk for p in prompts]
    require(min(cuts) >= 256, "use prompts long enough to exercise a checkpoint")
    # Change the first suffix token even for identical prompts. Both comparison
    # paths see precisely the same new prompts and use identical chunk shapes.
    changed = []
    for p, cut in zip(prompts, cuts, strict=True):
        suffix = [(p[cut] + 1) % model.vocab, *p[-42:]]
        changed.append([*p[:cut], *suffix])
    require(max(map(len, prompts + changed)) + steps <= o.capacity, "insufficient capacity")
    width = min(o.capacity, 1 << (max(map(len, prompts + changed)) + steps - 1).bit_length())
    with model.context(batch, o.capacity, o.hot, o.remember) as ctx:
        store = Checkpoints(ctx, 2, chunk)
        if o.core_plan:
            require(store.host_bytes == o.core_plan["checkpoint_bytes"], "wrong host budget")

        def sync():
            for dev in model.devices:
                torch.cuda.synchronize(dev)

        def run(seqs, reuse):
            sync()
            prefs = []
            heads = []
            start = time.perf_counter()
            for slot, ids in enumerate(seqs):
                if reuse:
                    offset, save = store.begin(slot, bytes([slot]), ids)
                else:
                    ctx.reset(slot)
                    offset, save = 0, None
                prefs.append(offset)
                for left in range(offset, len(ids), chunk):
                    right = min(left + chunk, len(ids))
                    last = right == len(ids)
                    out = ctx.run(
                        torch.tensor([ids[left:right]], dtype=torch.long), start=slot, output=last
                    )
                    if right == save:
                        store.commit(slot, ids, right)
                heads.append(out.clone())
            sync()
            elapsed = time.perf_counter() - start
            sequence = [torch.cat(heads)]
            for _ in range(steps):
                x = sequence[-1].argmax(-1, keepdim=True).cpu()
                sequence.append(ctx.run(x, width=width).clone())
            expected = [len(p) + steps for p in seqs]
            require(ctx.lengths == expected, "wrong CPU positions")
            for part in ctx.parts:
                require(part.pos.tolist() == expected, "wrong GPU positions")
            values = torch.stack(sequence).cpu()
            require(
                values.dtype == torch.float32 and torch.isfinite(values).all().item(),
                "expected finite FP32 logits",
            )
            return values, elapsed, prefs

        _, build, misses = run(prompts, True)
        require(misses == [0] * batch, "expected empty cache")
        restored, hot, hits = run(changed, True)
        require(hits == cuts, "missed a matching prefix")
        fresh, cold, misses = run(changed, False)
        require(torch.equal(fresh, restored), "prefix replay changed logits")
        require(torch.equal(fresh.argmax(-1), restored.argmax(-1)), "prediction mismatch")
        return {
            "host_bytes": store.host_bytes,
            "chunk": chunk,
            "cached_n": hits,
            "suffix_n": [len(p) - k for p, k in zip(changed, cuts, strict=True)],
            "predictions": (steps + 1) * batch,
            "logits_checked": fresh.numel(),
            "full_logits_equal": True,
            "build_s": build,
            "cold_s": cold,
            "restored_s": hot,
        }
