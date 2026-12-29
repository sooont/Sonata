"""Topology, admission and local HTTP integration. No GPU, model or credentials."""

import contextlib
import os
import random
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import compare
import fanout
import launch
import pair_server as gw
import test_pair_server as mock_http
import topology as topo
from test_pair_server import Echo, arg, chat


def machine(sockets=2, gpu_nodes=(1, 1), per=96):
    cores = tuple(topo.Core(i, i // per, i // per, i // 8) for i in range(sockets * per))
    gpus = tuple(topo.GPU(i, str(i + 6), n, "test", 8192) for i, n in enumerate(gpu_nodes))
    return topo.Host(cores, gpus, len(cores), {})


class Planning(unittest.TestCase):
    def test_detect_partial_smt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in (1, 2, 3, 17):
                cpu = root / f"cpu/cpu{i}"
                top = cpu / "topology"
                top.mkdir(parents=True)
                (top / "thread_siblings_list").write_text(
                    "0,1" if i == 1 else "2-3" if i < 4 else "16-17"
                )
                (top / "physical_package_id").write_text("9")
                (cpu / f"node{7 if i < 4 else 14}").mkdir()
                llc = cpu / "cache/index3"
                llc.mkdir(parents=True)
                (llc / "level").write_text("3")
                (llc / "shared_cpu_list").write_text("0-3" if i < 4 else "16-17")
            cores = topo.physical_cores({1, 2, 3, 17}, root)
            self.assertEqual(
                [(c.cpu, c.socket, c.node, c.llc) for c in cores],
                [(1, 9, 7, 0), (2, 9, 7, 0), (17, 9, 14, 16)],
            )
            (root / "cgroup").write_text("0::/group/job\n")
            (root / "cpu.max").write_text("max 100000")
            (root / "group").mkdir()
            (root / "group/cpu.max").write_text("250000 100000")
            self.assertEqual(topo.cpu_limit(3, root, root / "cgroup"), 2)

    def test_two_gpus_share_a_socket(self):
        workers = topo.plan(machine(), replicas="auto", threads=120, slots=4)
        self.assertEqual(
            [(w.nodes, len(w.cpus), w.slots) for w in workers], [([1], 60, 2), ([0], 60, 2)]
        )
        self.assertEqual(len({c.llc for c in workers[0].cores[:12]}), 12)

    def test_one_replica_uses_no_gateway(self):
        o = launch.parser().parse_args([])
        w = launch.make_plan(o, machine())
        self.assertFalse(launch.needs_gateway(o, w))
        o.replicas = "auto"
        self.assertTrue(launch.needs_gateway(o, launch.make_plan(o, machine())))
        o.gateway = True
        self.assertTrue(launch.needs_gateway(o, w))

    def test_driver_and_binary(self):
        with (
            patch.object(launch, "discover", return_value=machine()),
            patch.object(launch.subprocess, "check_output") as devices,
        ):
            devices.return_value = "Available devices:\n  (none)\n"
            self.assertFalse(launch.inventory("auto", Path("server")).gpus)
            self.assertEqual(len(launch.inventory("0", Path("server")).gpus), 2)
            self.assertEqual(devices.call_count, 1)
            devices.return_value = "Available devices:\n  CUDA0: example GPU\n"
            with self.assertRaises(ValueError):
                launch.inventory("auto", Path("server"))
            devices.return_value += "  CUDA1: another GPU\n"
            self.assertEqual(len(launch.inventory("auto", Path("server")).gpus), 2)

    def test_visible_order_and_cli(self):
        host = machine(2, (1, 0, 1, 0), 8)
        o = launch.parser().parse_args(
            [
                "--gpus",
                "3,1,2,0",
                "--replicas",
                "2",
                "--threads",
                "8",
                "--slots",
                "5",
                "--capacities",
                "3,2",
                "--ctx-per-slot",
                "1024",
                "--server",
                "server",
                "--key-file",
                "keys",
                "--model",
                "model.gguf",
            ]
        )
        w = launch.make_plan(o, host)
        with patch.dict(
            os.environ,
            {
                "LLAMA_ARG_API_KEY": "unused",
                "PR_HOST_FLOW": "1",
                "DS4_PAIR_CPUS": "1",
                "LLAMA_API_KEY": "unused",
            },
        ):
            args, env = launch.command(o, w[0], 8081)
        for k in ("LLAMA_ARG_API_KEY", "LLAMA_API_KEY", "PR_HOST_FLOW", "DS4_PAIR_CPUS"):
            self.assertNotIn(k, env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "9,7")
        self.assertEqual(arg(args, "--device"), "CUDA0,CUDA1")
        self.assertEqual(arg(args, "--split-mode"), "layer")
        self.assertEqual((arg(args, "-np"), arg(args, "-c")), ("3", "3072"))
        self.assertEqual([x.nodes for x in w], [[0], [1]])
        o.gpus = "none"
        args, env = launch.command(o, launch.make_plan(o, host)[1], 40001)
        self.assertEqual(
            (env["CUDA_VISIBLE_DEVICES"], arg(args, "--device"), arg(args, "-ngl")),
            ("", "none", "0"),
        )
        o.direct = True
        with self.assertRaises(ValueError):
            launch.make_plan(o, host)

    def test_live_expert_graph(self):
        host = machine(2, (1, 0, 1), 16)
        options = launch.parser().parse_args(
            [
                "--gpus",
                "0,1,2",
                "--replicas",
                "3",
                "--threads",
                "12",
                "--slots",
                "6",
                "--graph-lanes",
                "2",
                "--expert-cache-mib",
                "24000",
                "--graph-check",
                "--model",
                "deep.gguf",
                "--ple",
                "table.gguf",
                "--server",
                "bin/llama-server",
                "--key-file",
                "key",
            ]
        )
        workers = launch.make_plan(options, host)
        for worker in workers:
            args, env = launch.command(options, worker, 8081)
            self.assertEqual(env["PR_GRAPH_CPUS"], ",".join(map(str, worker.cpus)))
            self.assertEqual((env["PR_GRAPH_LANES"], env["PR_GRAPH_CHECK"]), ("2", "1"))
            self.assertEqual((env["DS4_FIXED"], env["PR_HOST_FLOW"]), ("ticket", "1"))
            self.assertEqual((arg(args, "-ngl"), arg(args, "--moe-cache-mib")), ("41", "24000"))
            self.assertEqual(arg(args, "--moe-cache-cpu-share"), "1")
        for key, value in (
            ("graph_lanes", 0),
            ("graph_lanes", 5),
            ("ple", None),
            ("expert_cache_mib", 0),
            ("replicas", "1"),
        ):
            with (
                self.subTest(key=key, value=value),
                patch.object(options, key, value),
                self.assertRaises(ValueError),
            ):
                launch.make_plan(options, host)
        with patch.dict(os.environ, {"PR_GRAPH_CPUS": "99", "PR_COPY_CPUS": "99"}):
            self.assertNotIn("PR_GRAPH_CPUS", launch.base_environment())
            self.assertNotIn("PR_COPY_CPUS", launch.base_environment())

    def test_inventory_matrix(self):
        for sockets in (1, 2, 3, 4, 8):
            for cards in (0, 1, 2, 3, 5, 8, 16):
                host = machine(sockets, [i % sockets for i in range(cards)], 16)
                for n in {1, "auto", max(1, cards // 2), cards or sockets}:
                    for slots in (17, 32):
                        workers = topo.plan(host, replicas=n, slots=slots)
                        self.assertEqual(sum(w.slots for w in workers), slots)
                        self.assertEqual(
                            sorted(d.index for w in workers for d in w.devices), list(range(cards))
                        )
                        self.assertEqual(
                            sorted(c for w in workers for c in w.cpus), list(range(host.limit))
                        )
                        self.assertTrue(
                            all(w.cpus and w.slots and (not cards or w.devices) for w in workers)
                        )

    def test_invalid(self):
        host = machine()
        for kw in (
            {"gpus": "0,0"},
            {"gpus": "2"},
            {"threads": 193},
            {"threads": 0},
            {"replicas": "3"},
            {"capacities": [2]},
            {"capacities": [-1, 5], "replicas": "2"},
            {"threads": 1, "replicas": "2"},
            {"replicas": "0"},
            {"gpus": "none", "replicas": "5"},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                topo.plan(host, slots=4, **kw)

    def test_expert_teams(self):
        for sockets, ng in [(1, 0), (1, 4), (2, 1), (2, 2), (4, 8)]:
            host = machine(sockets, [sockets - 1] * ng, 12)
            for gpu_only in [True, False] if ng else [False]:
                c, teams = fanout.teams(host, gpu_only=gpu_only)
                cpus = [c]
                devices = []
                for t in teams:
                    name, weight, mask = t.split(":")
                    self.assertEqual(weight, "1")
                    cpus += list(map(int, mask.split(",")))
                    if name != "cpu":
                        devices.append(int(name))
                self.assertEqual(devices, list(range(ng)))
                self.assertEqual(len(set(cpus)), len(cpus))
                self.assertEqual(len(cpus), ng + 1 if gpu_only else host.limit)
        for kw in ({"shares": [1]}, {"gpus": "none", "gpu_only": True}, {"threads": 3}):
            with self.assertRaises(ValueError):
                fanout.teams(machine(), **kw)


class Routing(unittest.TestCase):
    def test_measurement_checks(self):
        spec, groups = compare.read_report(Path(__file__).parent / "data/compare-pool4.ndjson.gz")
        self.assertAlmostEqual(
            compare.summarize(groups, spec)["pool"]["e2e_total"], 879.30, places=2
        )
        with self.assertRaises(ValueError):
            compare.summarize(groups[:-1], spec)
        item = groups[0]["rows"][0]
        for key in ("overlap_n", "ttft", "overlap_tps", "processed", "n"):
            with patch.dict(item, {key: item[key] + 1}), self.assertRaises(ValueError):
                compare.validate(groups[0], spec)
        item["events"][1][1] = 0
        with self.assertRaises(ValueError):
            compare.validate(groups[0], spec)

    def test_assignments(self):
        rng = random.Random(346)
        for count in (1, 2, 5, 8, 64):
            for _ in range(45):
                capacities = [rng.randint(1, 5) for _ in range(count)]
                busy = [rng.randint(0, n) for n in capacities]
                req = [
                    (rng.randrange(10000), rng.randrange(count))
                    for _ in range(rng.randint(0, sum(capacities) - sum(busy)))
                ]
                picks = gw.distribute(busy, [0] * count, req, rng.randrange(count), capacities)
                self.assertEqual(len(picks), len(req))
                for i in picks:
                    busy[i] += 1
                self.assertTrue(all(a <= b for a, b in zip(busy, capacities)))
        with self.assertRaises(ValueError):
            gw.distribute([1], [0], [(1, None)], 0, [1])

    def test_backpressure(self):
        d = gw.Dispatch(0, [1, 2, 1])

        def task(i):
            with d.acquire(size=100 + i, timeout=4):
                with d.lock:
                    self.assertTrue(all(a <= b for a, b in zip(d.busy, d.capacities)))
                time.sleep(0.003)

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(task, range(80)))
        self.assertEqual((d.busy, d.cost, d.batch), ([0, 0, 0], [0, 0, 0], []))
        with d.acquire(owner=0):
            with self.assertRaises(TimeoutError), d.acquire(owner=0, timeout=0.015):
                self.fail("capacity exceeded")
            d.remember(b"x", 0)
            with d.acquire(b"x") as owner:
                self.assertNotEqual(owner, 0)
        self.assertFalse(d.batch)

    def test_layout(self):
        for caps in ([], [0], [2, True], [-1]):
            with self.assertRaises(ValueError):
                gw.Layout(caps)
        layout = gw.Layout([3, 1, 2])
        for i in (-1, 6, True, 1.2):
            with self.assertRaises(ValueError):
                layout.locate(i)
        self.assertEqual(
            [layout.locate(i) for i in range(6)], [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1)]
        )


class IrregularService(unittest.TestCase):
    request = mock_http.Gateway.request

    def test_six_streams(self):
        barrier = threading.Barrier(6)
        with contextlib.ExitStack() as stack:

            def serve(s):
                stack.enter_context(s)
                t = threading.Thread(target=s.serve_forever, daemon=True, args=(0.02,))
                t.start()
                stack.callback(t.join, 2)
                stack.callback(s.shutdown)
                return s

            capacities = [3, 1, 2]
            ports = []
            for i, c in enumerate(capacities):
                s = serve(gw.hs.ThreadingHTTPServer((gw.ROOT, 0), Echo))
                s.idx, s.capacity, s.status, s.busy, s.barrier = i, c, "ok", False, barrier
                ports.append(s.server_port)
            self.front = serve(gw.Front((gw.ROOT, 0), ports, capacities))
            self.assertEqual(self.request(None, "/props")["total_slots"], 6)
            self.assertEqual([r["id"] for r in self.request(None, "/slots")], list(range(6)))
            self.assertEqual(self.request(chat("slot", id_slot=5))[:2], [2, 1])
            self.assertEqual(self.request(chat("slot", id_slot=6)), 400)
            self.assertEqual(
                self.request(chat("slot"), "/slots/3?action=erase"),
                [1, None, "/slots/0?action=erase"],
            )
            with ThreadPoolExecutor(6) as pool:
                owners = list(
                    pool.map(lambda j: self.request(chat(str(j), block=True))[0], range(6))
                )
            self.assertEqual(sorted(owners), [0, 0, 0, 1, 2, 2])
            s.capacity = 3
            self.assertEqual(self.request(None, "/slots"), 503)


if __name__ == "__main__":
    unittest.main()
