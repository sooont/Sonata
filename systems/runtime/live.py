"""Serve one loopback URL and move *new* requests to a checked local worker.

Start a worker with four slots, the same alias, and --api-key-file. Run
`live.py serve` and then `live.py promote --worker PORT`. An operator can
run promote again for a candidate. Keep the previous worker alive until it
has drained. No remote endpoint changes routing. Python standard library.
"""

import argparse
import contextlib
import hmac
import http.client as http
import http.server as web
import json
import os
import re
import secrets
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from pair_server import ROOT, Dispatch, Handler

ROUTES = {
    "GET": {"/health", "/v1/health", "/v1/models", "/slots", "/sonata/status", "/pocketroute/status"},
    "POST": {"/v1/chat/completions", "/v1/completions", "/completion", "/tokenize", "/detokenize"},
}


def check_port(number):
    if type(number) is not int or not (1024 <= number <= 65535):
        raise ValueError("expected an unprivileged TCP port")
    return number


def credential(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("use a private, regular key file")
    if os.name == "posix" and (path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid()):
        raise PermissionError("expected an owner-only key file")
    key = path.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{32,180}", key):
        raise ValueError("invalid key file")
    return "Bearer " + key


def request(port, path, auth):
    conn = http.HTTPConnection(ROOT, check_port(port), timeout=15)
    try:
        conn.request("GET", path, headers={"Authorization": auth, "Connection": "close"})
        with conn.getresponse() as r:
            if r.status != 200:
                raise ValueError(f"check failed on {path} ({r.status})")
            return json.loads(r.read())
    finally:
        conn.close()


def validate(worker, alias, slots, auth):
    if request(worker, "/health", auth).get("status") != "ok":
        raise ValueError("candidate is loading")
    metadata = request(worker, "/v1/models", auth)
    if alias not in [r["id"] for r in metadata["data"]]:
        raise ValueError("candidate has a different alias")
    rows = request(worker, "/slots", auth)
    if len(rows) != slots or sorted(r["id"] for r in rows) != list(range(slots)):
        raise ValueError("candidate slot count mismatch")


def commit(path, port, slots, alias):
    state = {"port": check_port(port), "alias": alias, "slots": slots}
    tmp = path.with_name(path.name + "." + secrets.token_hex(10))
    with tmp.open("x", encoding="ascii") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class Switch(web.ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True

    def __init__(self, port, route, auth, alias, slots):
        if slots < 1 or slots > 256 or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", alias):
            raise ValueError("invalid service shape")
        super().__init__((ROOT, port), Live)
        self.route = route
        self.auth = auth.encode("ascii")
        self.alias = alias
        self.slots = slots
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.busy = {}
        self.current = None

    def handle_error(self, *_):
        # Never emit a traceback containing a user request.
        pass

    def refresh(self):
        # Called under lock. An incomplete or stale update must not take the
        # previous in-memory route away.
        try:
            row = json.loads(self.route.read_text(encoding="ascii"))
            if row["alias"] != self.alias or row["slots"] != self.slots:
                raise ValueError("mismatched version")
            port = check_port(row["port"])
            if port == self.server_port:
                raise ValueError("loop detected")
        except (OSError, KeyError, TypeError, ValueError):
            return
        if self.current != port:
            if port not in self.busy:
                dispatch = Dispatch(0, (self.slots,))
                self.busy[port] = SimpleNamespace(
                    ports=(port,),
                    dispatch=dispatch,
                    layout=dispatch.layout,
                    stop=self.stop,
                    count=0,
                )
            self.current = port

    def status(self):
        with self.lock:
            self.refresh()
            return {
                "model": self.alias,
                "slots": self.slots,
                "port": self.current,
                "requests": {str(port): row.count for port, row in self.busy.items()},
            }

    @contextlib.contextmanager
    def reserve(self):
        with self.lock:
            self.refresh()
            target = self.busy.get(self.current)
            if target:
                target.count += 1
        try:
            yield target
        finally:
            if target:
                with self.lock:
                    target.count -= 1


class Live(Handler):
    def proxy(self):
        self.close_connection = True
        self.started = False
        gate = self.server
        auth = self.headers.get_all("Authorization") or []
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("latin1"), gate.auth):
            self.fail(401, "authentication required")
            return
        if self.path not in ROUTES.get(self.command, set()):
            self.fail(404, "unknown route")
            return
        if self.path in ("/sonata/status", "/pocketroute/status"):
            self.respond(200, gate.status())
            return
        with gate.reserve() as target:
            if not target:
                self.fail(503, "no active backend")
                return
            self.server = target
            try:
                # Reuse the stream framing, request size limits and slot
                # admission code. Never retry a partially delivered stream.
                super().proxy()
            finally:
                self.server = gate


def promote(o, auth):
    if check_port(o.worker) == check_port(o.port):
        raise ValueError("front and backend need separate ports")
    status = "/pocketroute/status"
    before = request(o.port, status, auth)
    if (before["model"], before["slots"]) != (o.alias, o.slots):
        raise ValueError("wrong model or slot count at front")
    validate(o.worker, o.alias, o.slots, auth)
    commit(o.route, o.worker, o.slots, o.alias)
    current = request(o.port, status, auth)
    if current["port"] != o.worker:
        raise RuntimeError("front did not confirm the switch")
    print(json.dumps(current), flush=True)
    old = before["port"]
    if old is not None and old != o.worker:
        end = time.monotonic() + o.wait
        while current["requests"].get(str(old), 0):
            if time.monotonic() >= end:
                raise TimeoutError("switch active, old worker still serving requests")
            time.sleep(0.2)
            current = request(o.port, status, auth)
            if current["port"] != o.worker:
                raise RuntimeError("another promotion is active")
        print("drained", old)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("serve", "promote", "status"))
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--worker", type=int)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--route", type=Path, required=True)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument("--wait", type=int, default=3600)
    o = p.parse_args()
    auth = credential(o.key_file)
    if o.mode == "status":
        print(json.dumps(request(o.port, "/pocketroute/status", auth)))
    elif o.mode == "promote":
        promote(o, auth)
    else:
        with Switch(check_port(o.port), o.route, auth, o.alias, o.slots) as server:

            def stop(*_):
                server.stop.set()
                threading.Thread(target=server.shutdown, daemon=True).start()

            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            server.serve_forever(0.2)


if __name__ == "__main__":
    os.umask(0o077)
    main()
