"""Temperature and nucleus sampling with optional CUDA replay.

Only deterministic tensor work is captured. Each job retains its own random
stream on the host. Graphs and their staging buffers have a single owner.
"""

import random


def _cutoff(values, ids, top_p, r):
    cdf = values.cumsum(-1)
    end = (cdf < top_p).sum(-1, keepdim=True).clamp_max(ids.shape[1] - 1)
    target = cdf.gather(1, end) * r
    idx = (cdf <= target).sum(-1, keepdim=True).minimum(end)
    return ids.gather(1, idx), cdf[:, -1:] < top_p


def _shortlist(logits, controls):
    t, p, u = controls.split(1, dim=-1)
    probs = (logits.float() / t).softmax(-1)
    weights, ids = probs.topk(min(128, probs.shape[1]), dim=-1)
    samples, missing = _cutoff(weights, ids, p, u)
    return samples.masked_fill_(missing, -1), probs


class _Replay:
    def __init__(self, device, rows, vocab, dtype):
        import torch

        with torch.cuda.device(device):
            self.logits = torch.zeros((rows, vocab), device=device, dtype=dtype)
            self.controls = torch.ones((rows, 3), device=device, dtype=torch.float32)
            self.host = torch.empty((rows, 3), dtype=torch.float32, pin_memory=True)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _shortlist(self.logits, self.controls)
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = _shortlist(self.logits, self.controls)
            stream.synchronize()

    def run(self, logits, settings):
        import torch

        with torch.cuda.device(logits.device):
            self.host.copy_(torch.tensor(settings, dtype=torch.float32, device="cpu"))
            self.controls.copy_(self.host, non_blocking=True)
            self.logits.copy_(logits, non_blocking=True)
            self.graph.replay()
            return self.output[0], self.output[1], self.controls


def _sample(logits, jobs, replay):
    import torch

    if all(j.temperature == 0 for j in jobs):
        return logits.argmax(-1).tolist()
    controls = []
    greedy = False
    for job in jobs:
        if job.generator is None:
            job.generator = random.Random(job.seed)
        if job.temperature == 0:
            greedy = True
            controls.append((1.0, 0.0, 0.0))
        else:
            controls.append((job.temperature, job.top_p, job.generator.random()))
    if replay is None:
        params = torch.tensor(controls, dtype=torch.float32, device=logits.device)
        samples, probs = _shortlist(logits, params)
    else:
        samples, probs, params = replay.run(logits, controls)
    _, p, u = params.split(1, dim=-1)
    if greedy:
        samples = torch.where(p == 0, logits.argmax(-1, keepdim=True), samples)
    # Always collect before reusing any of the scratch buffers, including host.
    result = samples.flatten().tolist()
    for i, value in enumerate(result):
        if value < 0:
            values, ids = probs[i : i + 1].sort(descending=True)
            sampled, _ = _cutoff(values, ids, p[i : i + 1], u[i : i + 1])
            result[i] = int(sampled.item())
    return result


def sample(logits, jobs):
    return _sample(logits, jobs, None)


class Sampler:
    """Capture single-row and full batches. Use eager steps for other shapes."""

    def __init__(self, device, dtype, vocab, count):
        import torch

        if count < 1 or vocab < 1 or torch.device(device).type != "cuda":
            raise ValueError("capture-sampling needs CUDA output and positive dimensions")
        self.graphs = {n: _Replay(device, n, vocab, dtype) for n in sorted({1, count})}

    def __call__(self, logits, jobs):
        replay = self.graphs.get(len(jobs))
        if logits.ndim != 2 or len(logits) != len(jobs) or not jobs:
            raise ValueError("expected a score row per active request")
        if replay is not None and (
            logits.shape != replay.logits.shape
            or logits.dtype != replay.logits.dtype
            or logits.device != replay.logits.device
        ):
            replay = None
        return _sample(logits, jobs, replay)
