"""Static replicas for independent short requests that fit on individual devices."""

import threading
from concurrent.futures import ThreadPoolExecutor

from .batch import TextBatch
from .text import TextModel


class Replicas:
    def __init__(self, models, rows, capacity, *, capture=True):
        if not models or len(models) > rows:
            raise ValueError("each replica needs at least one request")
        devices = [m.stages[0][0] for m in models]
        if any(len(m.stages) != 1 for m in models) or len(set(devices)) != len(devices):
            raise ValueError("each replica must own one distinct device")
        self.rows = rows
        self.config = models[0].config
        self.groups = [list(range(i, rows, len(models))) for i in range(len(models))]
        self.runners = [
            TextBatch(m, len(g), capacity, capture=capture)
            for g, m in zip(self.groups, models, strict=True)
        ]
        self.lock = threading.Lock()
        self.warm = not capture

    @classmethod
    def load(
        cls,
        path,
        devices,
        dtype,
        rows,
        capacity,
        *,
        capture=True,
        w4=0,
        fast_prefill=False,
        refine_head=0,
    ):
        if not 1 <= len(devices) <= rows or len(set(devices)) != len(devices):
            raise ValueError("choose distinct devices and provide at least as many prompts")
        return cls(
            [
                TextModel.load(
                    path,
                    devices=[d],
                    dtype=dtype,
                    w4=w4,
                    fast_prefill=fast_prefill,
                    refine_head=refine_head,
                )
                for d in devices
            ],
            rows,
            capacity,
            capture=capture,
        )

    def generate_many(self, prompts, *, on_token=None, **options):
        if len(prompts) != self.rows:
            raise ValueError("wrong number of requests")
        result = [None] * self.rows

        def work(i):
            idx = self.groups[i]

            def emit(j, token):
                on_token(idx[j], token)

            out = self.runners[i].generate_many(
                [prompts[k] for k in idx],
                on_token=emit if on_token is not None else None,
                **options,
            )
            for j, v in zip(idx, out, strict=True):
                result[j] = v

        with self.lock:
            if not self.warm:
                # Graph capture must not race CUDA work in another host thread.
                for runner in self.runners:
                    if runner.capacity > 1:
                        runner.generate_many([[0] for _ in range(runner.rows)], max_new_tokens=2)
                self.warm = True
            with ThreadPoolExecutor(max_workers=len(self.groups)) as pool:
                list(pool.map(work, range(len(self.groups))))
        return result
