"""CPU-only tests of Sonata's placement and event-driven executor."""

import itertools
import random
import tempfile
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path

from sonata import (
    Choice,
    Core,
    Link,
    Program,
    Shape,
    Stage,
    Task,
    ThreadQueue,
    allocate_helpers,
    match,
    parallel_paths,
    partition_costs,
    solve,
)
from sonata.hardware import cpulist, discover, host_groups

ALL = frozenset(("trunk", "merge", "select", "bank"))
AUX = frozenset(("auxiliary",))
SHAPE = Shape(1000, 10, 2, 20, 64, 16, 8)


def problem(n, size=4096):
    cores = [Core(str(i), ALL, size, i) for i in range(n)]
    stages = [Stage(c.name, i, i + 1, 500, 1) for i, c in enumerate(cores)]
    rates = {c.name: 10**9 for c in cores}
    links = {
        (a.name, b.name): Link(a.name, b.name, 3, 10**9) for a in cores for b in cores if a != b
    }
    return cores, stages, SHAPE, 1, rates, links


class Transfer(unittest.TestCase):
    def test_service_curves(self):
        from sonata.offload import ServiceCurve

        times = {(0, 0): 10, (1, 1): 14, (4, 4): 26, (4, 1): 17}
        for reuse in (False, True):
            curve = ServiceCurve(times, reuse=reuse)
            self.assertEqual(curve(4, 1), 17)
            self.assertAlmostEqual(curve(2, 2), 18)
            self.assertAlmostEqual(curve(3, 1), 16 if reuse else 22)
            for pair in [(5, 2), (4, 5), (2, 0), (1.0, 1), (-1, 0)]:
                with self.assertRaises(ValueError):
                    curve(*pair)
        for extra in [{(0, 1): 5}, {(1, 1): float("nan")}, {(2, 1): -1}]:
            with self.assertRaises(ValueError):
                ServiceCurve(times | extra)

    def test_bank_dispatch(self):
        from sonata.offload import ServiceCurve, place_banks

        stage = ServiceCurve({(0, 0): 10, (1, 1): 13, (4, 4): 22})
        parallel = ServiceCurve({(0, 0): 12, (1, 1): 14, (4, 4): 25, (4, 1): 16}, reuse=True)
        curves = {"stage": stage, "split": parallel}
        common = {0: [[0, 0, 2]], 16: [[0, 0, 1], [1, 1, 1]]}
        rows = [common | {32: [[4, 1, 2]]}, common | {32: [[4, 4, 2]]}]

        def plan(budget):
            return place_banks(rows, budget, 10, curves, 2, 16)

        p = plan(48)
        self.assertEqual([i.entries for i in p], [32, 16])
        self.assertEqual([i.policy for i in p], ["split", "stage"])
        self.assertEqual(sum(i.time for i in p), 27.5)
        self.assertEqual([i.entries for i in plan(32)], [16, 16])
        self.assertEqual([i.policy for i in plan(0)], ["resident", "resident"])
        for b in [17, 80]:
            with self.assertRaises(ValueError):
                plan(b)
        for bad in [[[1, 2, 2]], [[1, 1, 1]], [[0, 0, -1], [1, 1, 3]]]:
            with self.assertRaises(ValueError):
                place_banks([{1: bad}], 1, 10, curves, 2)


class Placement(unittest.TestCase):
    def test_layer_budget(self):
        from sonata.precision import allocate_widths

        rng = random.Random(14)
        for n in range(1, 6):
            rows = [{i: rng.randrange(1, 50) for i in (0, 1, 3, 4)} for _ in range(n)]
            for limit in range(4 * n + 1):
                scores = [
                    (sum(row[k] for row, k in zip(rows, choice, strict=True)), choice)
                    for choice in itertools.product(*rows)
                    if sum(choice) == limit
                ]
                if scores:
                    self.assertEqual(allocate_widths(rows, limit), min(scores)[1])
                else:
                    with self.assertRaises(ValueError):
                        allocate_widths(rows, limit)
        for row in ({}, {2: float("nan")}, {-2: 1.0}, {3: -1.0}):
            with self.assertRaises(ValueError):
                allocate_widths([row], 2)

    def test_error_aware_upgrades(self):
        from sonata.precision import upgrade_order

        # High individual errors can cancel exactly in the routed sum.
        gram = [[100, -100, 0], [-100, 100, 0], [0, 0, 1]]
        self.assertEqual(upgrade_order(gram), [2, 0, 1])
        for bad in ([], [[0, 1]], [[0, 1], [2, 0]], [[-1]], [[float("nan")]]):
            with self.assertRaises(ValueError):
                upgrade_order(bad)
        rng = random.Random(708)
        for width in range(1, 18):
            d = [[rng.randrange(-4, 5) for _ in range(9)] for _ in range(width)]
            gram = [[sum(x * y for x, y in zip(a, b, strict=True)) for a in d] for b in d]
            left = set(range(width))
            for picked in upgrade_order(gram):

                def loss(i, rows=left, terms=d):
                    return sum(sum(terms[j][k] for j in rows - {i}) ** 2 for k in range(9)), i

                self.assertEqual(picked, min(left, key=loss))
                left.remove(picked)

    def test_upgraded_bank_reservations(self):
        from dataclasses import replace

        a, stages, base, n, rates, links = problem(1, 1500)
        a.append(Core("ram", AUX, 5000, 0, 8))
        rates["ram"] = 10**9
        upgrade = replace(base, resident_extra=235, min_resident=7)
        plan = solve(a, stages, upgrade, n, rates, links)
        self.assertEqual(plan.paths[0].spill, 3)
        self.assertEqual(plan.paths[0].resident, 935)
        self.assertEqual(plan.free["0"], 65)
        with self.assertRaises(ValueError):
            solve(a, stages, replace(upgrade, min_resident=8), n, rates, links)
        for kw in ({"resident_extra": -1}, {"min_resident": 0}, {"min_resident": 11}):
            with self.assertRaises(ValueError):
                replace(base, **kw)

    def test_against_exhaustive_search(self):
        rng = random.Random(1167)
        for n in range(1, 6):
            for m in (n, n + 1):
                for _ in range(30):
                    rows = [f"s{i}" for i in range(n)]
                    cols = [f"d{i}" for i in range(m)]
                    edges = [
                        Choice(i, j, "local", rng.randrange(50))
                        for i in rows
                        for j in cols
                        if rng.random() < 0.7
                    ]
                    cost = {(x.owner, x.worker): x.ns for x in edges}
                    options = []
                    for p in itertools.permutations(cols, n):
                        pairs = list(zip(rows, p, strict=True))
                        if all(k in cost for k in pairs):
                            options.append(sum(cost[k] for k in pairs))
                    if not options:
                        with self.assertRaises(ValueError):
                            match(rows, cols, edges)
                        continue
                    output = match(rows, cols, edges)
                    self.assertEqual([x.owner for x in output], rows)
                    self.assertEqual(len({x.worker for x in output}), n)
                    self.assertEqual(sum(x.ns for x in output), min(options))

    def test_different_widths_and_latencies(self):
        for n in (1, 2, 3, 4, 8):
            args = problem(n)
            p = solve(*args)
            self.assertEqual(len(p.paths), n)
            self.assertEqual(set(p.free), {str(i) for i in range(n)})
            self.assertTrue(all(x.mode == ("local" if n == 1 else "early") for x in p.paths))
            # Slow links make local execution preferable, even with idle peers.
            links = {k: Link(*k, 9999, 10**8) for k in args[-1]}
            self.assertTrue(all(x.mode == "local" for x in solve(*args[:-1], links).paths))

    def test_dual_expert_shards(self):
        args = problem(2, 1500)
        for local in (1, 4, 9):
            plan = solve(*args, policy="late", share=local)
            self.assertEqual(plan.free, {"0": 0, "1": 0})
            self.assertEqual([p.resident for p in plan.paths], [(10 - local) * 100] * 2)
            self.assertEqual([p.spill for p in plan.paths], [0, 0])
        for local in (-1, 10, False):
            with self.assertRaises(ValueError):
                solve(*args, policy="late", share=local)
        with self.assertRaises(ValueError):
            solve(*problem(2, 1499), policy="late", share=1)
        with self.assertRaises(ValueError):
            solve(*args, policy="early", share=2)
        with self.assertRaises(ValueError):
            solve(*args, policy="late", share=2, offload=2)

    def test_measurements_and_missing_edges(self):
        args = problem(2)
        costs = {
            ("0", "1", "early"): 20,
            ("1", "0", "late"): 30,
            ("0", "0", "local"): 5,
            ("1", "1", "serial"): 400,
        }
        out = solve(*args, times=costs)
        self.assertEqual(out.ns, 50)
        self.assertEqual([p.mode for p in out.paths], ["early", "late"])
        self.assertEqual(solve(*args, times=costs, start={"1": 1000}).ns, 405)
        self.assertEqual(solve(*args[:-1], {}).paths[0].mode, "local")
        with self.assertRaises(ValueError):
            solve(*args, times={("0", "0", "local"): 10})
        with self.assertRaises(ValueError):
            solve(*args, policy="bogus")

    def test_capacity_and_locality(self):
        args = problem(2, 1400)
        with self.assertRaises(ValueError):
            solve(*args)
        cores, _, _, _, rates, links = args
        for i in range(2):
            name = f"h{i}"
            cores.append(Core(name, AUX, 4096, i, 5))
            rates[name] = 10**9
            links[name, str(i)] = Link(name, str(i), 1, 2 * 10**9)
        result = solve(*args, policy="local", reserve=50)
        self.assertEqual([x.spill for x in result.paths], [2, 2])
        self.assertEqual(result.free, {"0": 50, "1": 50})
        self.assertEqual(result.helpers, {"0": (("h0", 0, 5),), "1": (("h1", 0, 5),)})
        self.assertFalse(solve(*args, helper_mode="stage").helpers)
        with self.assertRaises(ValueError):
            solve(*args, offload=10)
        with self.assertRaises(ValueError):
            solve(*args, reserve=950)
        with self.assertRaises(ValueError):
            solve(*args, offload=-1)

    def test_disjoint_lanes(self):
        workers = [Core(str(i), ALL, 100, i % 2) for i in range(4)]
        helpers = [Core("a", AUX, 100, 0, 7), Core("b", AUX, 100, 1, 4)]
        assignments = allocate_helpers(workers, helpers)
        lanes = [
            (name, i)
            for values in assignments.values()
            for name, a, b in values
            for i in range(a, b)
        ]
        self.assertEqual(len(lanes), 11)
        self.assertEqual(len(set(lanes)), 11)
        with self.assertRaises(ValueError):
            allocate_helpers(workers, [Core("a", AUX, 100, 0, 3)])

    def test_no_unsupported_operation(self):
        args = problem(2)
        args[0][0] = Core("0", ALL - {"select"}, 4096)
        with self.assertRaises(ValueError):
            solve(*args, policy="local")
        self.assertEqual([x.mode for x in solve(*args).paths], ["early", "late"])
        args[0][0] = Core("0", AUX, 4096)
        with self.assertRaises(ValueError):
            solve(*args)
        with self.assertRaises(ValueError):
            Link("a", "a", 5, 10)
        self.assertEqual(Link("a", "b", 11, 3 * 10**9).time(10), 15)

    def test_uneven_stage_size(self):
        args = problem(3)
        args[1][:] = [
            Stage("0", 0, 4, 700, 2),
            Stage("1", 4, 9, 1100, 2),
            Stage("2", 9, 11, 450, 1),
        ]
        result = solve(*args)
        self.assertGreater(min(result.free.values()), 0)
        args[1][0] = Stage("0", 0, 3, 700, 2)
        with self.assertRaises(ValueError):
            solve(*args)


class Cuts(unittest.TestCase):
    def test_against_all_cuts(self):
        rng = random.Random(819)
        for m in range(1, 5):
            for n in range(m, 9):
                for groups in (1, 7, 128):
                    costs = [[rng.randrange(40) for _ in range(n)] for _ in range(m)]
                    sizes = [[rng.randrange(5) for _ in range(n)] for _ in range(m)]
                    capacity = [rng.randrange(5, 17) for _ in range(m)]
                    fixed = [rng.randrange(20) for _ in range(m)]
                    expected = []
                    for cuts in itertools.combinations(range(1, n), m - 1):
                        spans = tuple(itertools.pairwise((0, *cuts, n)))
                        if any(sum(sizes[j][a:b]) > capacity[j] for j, (a, b) in enumerate(spans)):
                            continue
                        t = [sum(costs[j][a:b]) + fixed[j] for j, (a, b) in enumerate(spans)]
                        expected.append((sum(t) + (groups - 1) * max(t), max(t)))
                    args = (costs, sizes, capacity, groups, fixed)
                    if not expected:
                        with self.assertRaisesRegex(ValueError, "feasible"):
                            partition_costs(*args)
                        continue
                    got = partition_costs(*args)
                    self.assertEqual((got.makespan(groups), got.period), min(expected))
                    self.assertEqual(got.stops[-1], n)
                    for j, (a, b) in enumerate(itertools.pairwise((0, *got.stops))):
                        self.assertLess(a, b)
                        self.assertEqual(got.service[j], sum(costs[j][a:b]) + fixed[j])
                        self.assertEqual(got.resident[j], sum(sizes[j][a:b]))
                        self.assertLessEqual(got.resident[j], capacity[j])

    def test_capacity_and_projection(self):
        times = [[1] * 8] * 2
        sizes = [[2] * 8] * 2
        self.assertEqual(partition_costs(times, sizes, [16, 16], 20).stops, (4, 8))
        self.assertEqual(partition_costs(times, sizes, [16, 16], 20, [0, 4]).stops, (6, 8))
        self.assertEqual(partition_costs(times, sizes, [6, 16], 20, [0, 4]).stops, (3, 8))
        for args in (
            ([], [], [], 1),
            (times, sizes, [10], 1),
            (times, sizes, [1, 1], 1),
            (times, sizes, [20, 20], 0),
            ([[False]], [[1]], [1], 1),
            ([[1]], [[1]], [10], 1, [-1]),
        ):
            with self.assertRaises(ValueError):
                partition_costs(*args)


class Flow(unittest.TestCase):
    def test_parallelism_without_sleep(self):
        both = threading.Barrier(2, timeout=4)

        def compute(x, _):
            both.wait()
            return x + 1

        ops = {
            "input": lambda x: x * 2,
            "trunk": compute,
            "branch": compute,
            "merge": lambda a, b, x: a + b + x,
        }
        with ThreadQueue("a") as a, ThreadQueue("b") as b:
            program = parallel_paths().bind({"main": a, "side": b}, ops)
            self.assertEqual([line[3] for line in program.commands], [True, True, False, False])
            self.assertEqual(program.submit(5).result(timeout=5), 27)
            serial = parallel_paths().bind({"main": a, "side": a}, ops)
            self.assertFalse(any(line[3] for line in serial.commands))

    def test_pending_inputs_do_not_consume_workers(self):
        source = Future()
        with ThreadQueue("a") as a:
            later = a.submit(lambda x: x + 1, [source], ())
            ready = a.submit(lambda: 7, [], ())
            source.set_result(ready.result(timeout=4))
        self.assertEqual(later.result(timeout=1), 8)
        with self.assertRaises(RuntimeError):
            a.submit(int, [], ())

    def test_cancel_and_error(self):
        attempted = []
        f = Future()
        with ThreadQueue("a") as a:
            cancelled = a.submit(attempted.append, (f,), ())
            self.assertTrue(cancelled.cancel())
            broken = a.submit(attempted.append, (f,), ())
            f.set_exception(ValueError("bad input"))
            with self.assertRaisesRegex(ValueError, "bad input"):
                broken.result(timeout=4)
        self.assertTrue(cancelled.cancelled())
        self.assertFalse(attempted)

    def test_three_queues_out_of_order(self):
        tasks = [
            Task("sum", "sum", "c", ("two", "inc")),
            Task("inc", "inc", "b", ("x",)),
            Task("x", "x", "a"),
            Task("two", "twice", "c", ("x",)),
        ]
        program = Program(tasks, "sum")
        with ThreadQueue("a", 2) as a, ThreadQueue("b") as b, ThreadQueue("c") as c:
            q = program.bind(
                {"a": a, "b": b, "c": c},
                {
                    "x": lambda x: x,
                    "inc": lambda z, x: z + 1,
                    "twice": lambda z, x: z * 2,
                    "sum": lambda l, r, x: l + r,
                },
            )
            jobs = [q.submit(i) for i in range(250)]
        self.assertEqual([x.result() for x in jobs], [3 * i + 1 for i in range(250)])

    def test_invalid(self):
        a = Task("a", "a", "x")
        for tasks in (
            [a, a],
            [a, Task("b", "b", "x")],
            [Task("a", "a", "x", ("a",))],
            [Task("a", "a", "x", ("b",))],
        ):
            with self.assertRaises(ValueError):
                Program(tasks, "a")
        with self.assertRaises(ValueError):
            Program([a], "a").bind({}, {})


class Selection(unittest.TestCase):
    def test_joint_selection_exhaustive(self):
        from sonata import by_shape

        rng = random.Random(99)
        names = ["early", "late"]
        widths = (1, 2, 4)
        weights = {1: 1, 2: 2, 4: 5}
        alternatives = list(itertools.product(names, repeat=3))
        for budget in (0, 1, 2, 3):
            for _ in range(12):
                data = {
                    i: {w: {k: rng.randrange(50) for k in names} for w in widths} for i in range(3)
                }
                choice = by_shape(data, budget, weights=weights)
                best = min(
                    sum(
                        data[i][w][name] * weights[w]
                        for i, combo in enumerate(all_ops)
                        for w, name in zip(widths, combo, strict=True)
                    )
                    for all_ops in itertools.product(alternatives, repeat=3)
                    if sum(len(set(x)) > 1 for x in all_ops) <= budget
                )
                self.assertEqual(sum(rule.weighted_ns for rule in choice.values()), best)
                self.assertLessEqual(sum(bool(rule.override) for rule in choice.values()), budget)
                for i, rule in choice.items():
                    self.assertEqual(rule.choose(8), rule.fallback)
                    self.assertEqual(
                        rule.weighted_ns,
                        sum(weights[w] * data[i][w][rule.choose(w)] for w in widths),
                    )

    def test_margin_and_invalid_shapes(self):
        from sonata import by_shape

        data = {"x": {1: {"a": 101, "b": 100}, 4: {"a": 50, "b": 100}}}
        self.assertEqual(by_shape(data, 1)["x"].choose(1), "b")
        self.assertEqual(by_shape(data, 1, margin_ppm=20000)["x"].choose(1), "a")
        with self.assertRaises(ValueError):
            by_shape(data, -1)
        with self.assertRaises(ValueError):
            by_shape(data, 1, weights={1: 1})
        with self.assertRaises(ValueError):
            by_shape({"a": {1: {"a": 10}}}, 1)


class Adapters(unittest.TestCase):
    def test_siblings_and_affinity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "node/node0"
            path.mkdir(parents=True)
            (path / "cpulist").write_text("0-7", encoding="ascii")
            for i in range(8):
                sub = root / f"cpu/cpu{i}/topology"
                sub.mkdir(parents=True)
                (sub / "thread_siblings_list").write_text(f"{i % 4},{i % 4 + 4}", encoding="ascii")
            self.assertEqual(
                list(host_groups(cpulist("0,2-3,5-8"), root)), [(0, (0, 2, 3, 5)), (None, (8,))]
            )
        topo = discover(accelerators=False)
        self.assertTrue(topo.cores)
        self.assertFalse(topo.ordinals)
        self.assertTrue(all(x.width > 0 for x in topo.cores))


class Interleaved(unittest.TestCase):
    def test_fill_and_drain(self):
        from sonata.pipeline import Batch, Pipeline, partition

        for n in range(1, 6):
            for width in range(n, 9):
                groups = partition(width, n)
                self.assertEqual(
                    [i for a, b in groups for i in range(a, a + b)], list(range(width))
                )
                sizes = [count for _, count in groups]
                self.assertLessEqual(max(sizes) - min(sizes), 1)

                def stage(i):
                    return lambda current: current.payload + [i]

                pipe = Pipeline([stage(i) for i in range(n)], width)
                actual = []
                for tick in range(6 * n + n - 1):
                    submit = Batch(*groups[tick % n], [tick]) if tick < 6 * n else None
                    ready = pipe.advance(submit)
                    if ready is not None:
                        actual.append(ready)
                        self.assertTrue(pipe.occupied.isdisjoint(ready.slots))
                self.assertEqual(
                    actual, [Batch(*groups[t % n], [t, *range(n)]) for t in range(6 * n)]
                )
                self.assertEqual(pipe.occupied, frozenset())
                self.assertIsNone(pipe.advance())

    def test_pipeline_exclusion_and_failure(self):
        from sonata.pipeline import Batch, Pipeline, partition

        seen = []

        def stage(b):
            seen.append(b.payload)
            if b.payload == 1:
                raise ArithmeticError()
            return b.payload

        pipe = Pipeline([stage] * 3, 4)
        pipe.advance(Batch(0, 2, 0))
        for b in [Batch(1, 2, 0), Batch(3, 2, 0), Batch(-1, 1, 0), Batch(2, 0, 0)]:
            with self.assertRaises(ValueError):
                pipe.advance(b)
        self.assertEqual(seen, [0])
        with self.assertRaises(ArithmeticError):
            pipe.advance(Batch(2, 2, 1))
        with self.assertRaises(RuntimeError):
            pipe.advance()
        for width, n in [(0, 0), (1, 2), (2, True)]:
            with self.assertRaises(ValueError):
                partition(width, n)


if __name__ == "__main__":
    unittest.main()
