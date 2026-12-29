import argparse
import json
from pathlib import Path

import numpy as np
import torch
from codec import Reference
from cuda_exec import Bank, CUDAExperts


def reference(bank, ref, x, ids, coef, quant):
    def q(a):
        if not quant:
            return a
        rows = a.reshape(-1, 32)
        s = np.max(np.abs(rows), axis=1, keepdims=True) * np.float32(1 / 127)
        return (np.rint(rows / np.where(s > 0, s, np.float32(1))) * s).reshape(a.shape)

    result = np.zeros_like(x)
    for i in range(len(x)):
        for e, c in zip(ids[i], coef[i], strict=True):
            up, down = (ref.decode(m[e]) for m in bank.host)
            act = np.maximum(0, 16 * np.tanh((up @ q(x[i])) * (1 / 16)))
            result[i] += c * (down @ q(act * act))
    return result


def run(o):
    ref = Reference(o.ggml)
    dev = f"cuda:{o.gpu}"
    torch.cuda.set_device(dev)
    bank = Bank(o.archive, o.block, dev)
    cuda = CUDAExperts(o.library, dev)
    rng = np.random.default_rng(1234)
    steps = []
    for n in (1, 4, 16):
        x = rng.normal(0, 0.75, (n, 768)).astype(np.float32)
        ids = np.stack([rng.choice(512, 10, replace=False) for _ in range(n)]).astype(np.int32)
        c = rng.uniform(0, 1, ids.shape).astype(np.float32)
        c = 3.16 * c / c.sum(1, keepdims=True)
        tx, ti, tc = [torch.from_numpy(t).to(dev) for t in (x, ids, c)]
        anchor = None
        for approx in (False, True):
            cuda.approximate = approx

            def forward(tx=tx, ti=ti, tc=tc):
                return cuda.project(bank, tx, ti, tc)

            y = forward().cpu().numpy()
            if anchor is None:
                anchor = y
            exact = reference(bank, ref, x, ids, c, approx) if n <= 4 else None
            error = (
                float(np.linalg.norm(y - exact) / np.linalg.norm(exact))
                if exact is not None
                else None
            )
            delta = float(np.linalg.norm(y - anchor) / np.linalg.norm(anchor))
            print("numeric", n, approx, error, delta, flush=True)
            if (
                not np.isfinite(y).all()
                or error is not None
                and error > (0.01 if approx else 0.00002)
            ):
                raise RuntimeError("reference mismatch")
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(8):
                    forward()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = forward()
                graph.replay()
                stream.synchronize()
                if not np.array_equal(out.cpu().numpy(), y):
                    raise RuntimeError("replay differs")
                frames = []
                for _ in range(6):
                    start, end = [torch.cuda.Event(enable_timing=True) for _ in (0, 1)]
                    start.record()
                    for i in range(o.repeats):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    frames.append(start.elapsed_time(end) * 1000 / o.repeats)
            rows = len(np.unique(ids)) * 2 * 4096 * 768 * 66 // 256
            print(
                "us",
                n,
                approx,
                round(float(np.median(frames)), 3),
                "unique",
                len(np.unique(ids)),
                flush=True,
            )
            steps.append(
                {
                    "b": n,
                    "q8": approx,
                    "nrms": error,
                    "activation_delta": delta,
                    "unique_bytes": rows,
                    "us": frames,
                }
            )
    if o.result:
        with o.result.open("x") as f:
            json.dump({"block": o.block, "repeats": o.repeats, "steps": steps}, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--result", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--ggml", type=Path, required=True)
    p.add_argument("--gpu", default=0, type=int)
    p.add_argument("--block", default=7, type=int)
    p.add_argument("--repeats", default=120, type=int)
    run(p.parse_args())
