"""Execution of data dependencies on asynchronous queues.

The backend owns the completion objects. No wait on the calling thread
is needed to submit the graph, including joins. Each submitted operation
has exactly one output. An input can be a tuple for multi-output kernels.
"""

import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    key: str
    op: str
    lane: str
    needs: tuple[str, ...] = ()


class Program:
    """Validate a DAG once, then submit it repeatedly in dependency order."""

    def __init__(self, tasks, output):
        rows = tuple(tasks)
        lookup = {x.key: x for x in rows}
        if len(lookup) != len(rows) or output not in lookup:
            raise ValueError("duplicate task or missing output")
        children = {name: [] for name in lookup}
        degree = {}
        for task in rows:
            if (
                not task.key
                or not task.op
                or not task.lane
                or any(k not in lookup for k in task.needs)
            ):
                raise ValueError("unknown dependency or invalid task")
            degree[task.key] = len(task.needs)
            for k in task.needs:
                children[k].append(task.key)
        ready = deque(k for k, d in degree.items() if d == 0)
        order = []
        while ready:
            k = ready.popleft()
            order.append(lookup[k])
            for c in children[k]:
                degree[c] -= 1
                if degree[c] == 0:
                    ready.append(c)
        if len(order) != len(rows):
            raise ValueError("cyclic graph")
        if [k for k, c in children.items() if not c] != [output]:
            raise ValueError("every task must feed the output")
        self.order = tuple(order)
        self.output = output

    def bind(self, queues, ops):
        commands = []
        ids = {}
        for t in self.order:
            if t.lane not in queues or t.op not in ops:
                raise ValueError("missing queue or implementation")
            ids[t.key] = len(commands)
            commands.append((queues[t.lane], ops[t.op], tuple(ids[p] for p in t.needs)))
        # Emit completion markers only for actual cross-queue edges.
        export = {
            p for queue, _, parents in commands for p in parents if commands[p][0] is not queue
        }
        return Bound(tuple((*cmd, i in export) for i, cmd in enumerate(commands)))


@dataclass(frozen=True)
class Bound:
    commands: tuple

    def submit(self, *inputs):
        values = []
        for q, op, edges, export in self.commands:
            values.append(q.submit(op, tuple(values[p] for p in edges), inputs, export))
        return values[-1]


class ThreadQueue:
    """Reference event-driven executor for ordinary callables.

    A worker is acquired only when every input has completed. Input
    failures propagate to consumers without running their kernels.
    """

    def __init__(self, name, width=1):
        self.pool = ThreadPoolExecutor(max_workers=width, thread_name_prefix=name)
        self.idle = threading.Condition()
        self.pending = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        with self.idle:
            self.closed = True
            self.idle.wait_for(lambda: not self.pending)
        self.pool.shutdown(wait=True)

    def _retire(self, future):
        with self.idle:
            self.pending -= 1
            if not self.pending:
                self.idle.notify_all()

    def submit(self, fn, parents, inputs, export=False):
        parents = tuple(parents)
        if any(not isinstance(p, Future) for p in parents):
            raise ValueError("expected future inputs")
        done = Future()
        lock = threading.Lock()
        missing = len(parents)
        with self.idle:
            if self.closed:
                raise RuntimeError("queue closed")
            self.pending += 1
        done.add_done_callback(self._retire)

        def execute():
            if not done.set_running_or_notify_cancel():
                return
            try:
                values = [p.result() for p in parents]
                result = fn(*values, *inputs)
            except BaseException as exc:  # noqa: BLE001 - forward failures to the future
                done.set_exception(exc)
            else:
                done.set_result(result)

        def launch():
            if done.cancelled():
                return
            try:
                self.pool.submit(execute)
            except RuntimeError as exc:
                if done.set_running_or_notify_cancel():
                    done.set_exception(exc)

        def arrived(_):
            nonlocal missing
            with lock:
                missing -= 1
                if missing:
                    return
            launch()

        for p in parents:
            p.add_done_callback(arrived)
        if not parents:
            launch()
        return done


# The shortcut and the main path have the same predecessor. Keep this
# topology separate from weight placement and queue implementation.
def parallel_paths():
    return Program(
        [
            Task("input", "input", "main"),
            Task("branch", "branch", "side", ("input",)),
            Task("trunk", "trunk", "main", ("input",)),
            Task("result", "merge", "main", ("trunk", "branch")),
        ],
        "result",
    )
