"""No model, network account, GPU or stored credentials are required."""

import contextlib
import http.client
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from live import ROOT, Switch, commit, credential, promote, request

AUTH = "Bearer " + "a" * 44
ALIAS = "mistral-5-nano"


class Fixture(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.headers.get("Authorization") != AUTH:
            self.send_error(401)
            return
        value = {
            "/health": {"status": "ok"},
            "/slots": [{"id": i} for i in range(4)],
            "/v1/models": {"data": [{"id": self.server.alias}]},
        }[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b"data: " + self.server.tag + b"\n\n")
        self.wfile.flush()
        self.server.waiter.wait(timeout=8)
        self.wfile.write(b"data: [DONE]\n\n")


@contextlib.contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(4)


class TestSwitch(unittest.TestCase):
    def test_switch_keeps_old_stream_and_rejects_bad_candidate(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            path = Path(tmp) / "active.json"
            front = stack.enter_context(running(Switch(0, path, AUTH, ALIAS, 4)))
            workers = []
            for char in (b"a", b"b"):
                s = stack.enter_context(
                    running(http.server.ThreadingHTTPServer((ROOT, 0), Fixture))
                )
                s.alias = ALIAS
                s.tag = char
                s.waiter = threading.Event()
                stack.callback(s.waiter.set)
                workers.append(s)
            a, b = workers
            b.waiter.set()
            addr = front.server_port
            options = SimpleNamespace(
                worker=a.server_port, port=addr, alias=ALIAS, slots=4, route=path, wait=0
            )

            def send(key=AUTH):
                c = http.client.HTTPConnection(ROOT, addr, timeout=5)
                stack.callback(c.close)
                c.request("POST", "/v1/chat/completions", b"{}", {"Authorization": key})
                rsp = c.getresponse()
                stack.callback(rsp.close)
                return rsp

            self.assertEqual(send("bad").status, 401)
            self.assertEqual(send().status, 503)
            promote(options, AUTH)
            first = send()
            self.assertEqual(first.readline(), b"data: a\n")
            self.assertEqual(front.status()["requests"][str(a.server_port)], 1)
            options.worker = b.server_port
            b.alias = "wrong"
            with self.assertRaises(ValueError):
                promote(options, AUTH)
            self.assertEqual(front.status()["port"], a.server_port)
            b.alias = ALIAS
            with self.assertRaises(TimeoutError):
                promote(options, AUTH)
            second = send()
            self.assertEqual(second.read(), b"data: b\n\ndata: [DONE]\n\n")
            a.waiter.set()
            self.assertEqual(first.read(), b"\ndata: [DONE]\n\n")
            self.assertEqual(request(addr, "/health", AUTH)["status"], "ok")
            self.assertEqual(len(request(addr, "/slots", AUTH)), 4)
            path.write_bytes(b"invalid")
            self.assertEqual(front.status()["port"], b.server_port)
            commit(path, a.server_port, 4, ALIAS)
            self.assertEqual(send().read(), b"data: a\n\ndata: [DONE]\n\n")

    def test_private_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "key"
            f.write_text(AUTH.split(" ")[1] + "\n")
            f.chmod(0o600)
            self.assertEqual(credential(f), AUTH)
            f.write_text("bad")
            with self.assertRaises(ValueError):
                credential(f)


if __name__ == "__main__":
    unittest.main()
