"""A local OpenAI-compatible gateway and the original two-worker entry point.

The Docker host publishes the front port on loopback only. Workers are private
to the container. Each worker authenticates each forwarded request itself.
No request/response body, generated token or authorization header is logged.
Requires Python 3.10+, no third-party modules. Not an Internet-facing server.
"""
import collections
import contextlib
from bisect import bisect_right
import hashlib
import http.client as hc
import http.server as hs
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

MAX_BODY = 16 * 1024 * 1024
WORKERS = (8081, 8082)
ROOT = "127.0.0.1"
GENERATE = frozenset(("/completion", "/completions", "/v1/completions",
    "/chat/completions", "/v1/chat/completions", "/v1/responses",
    "/responses", "/v1/messages", "/infill", "/v1/infill",
    "/embedding", "/embeddings", "/v1/embeddings", "/rerank", "/v1/rerank"))
# Forward only application headers. Transport and framing are local to each hop.
REQ = ("Authorization","X-API-Key","Content-Type","Accept","Origin",
    "Anthropic-Version","Anthropic-Beta","Access-Control-Request-Method",
    "Access-Control-Request-Headers","X-Request-ID")
RESP = frozenset(("content-type","cache-control","access-control-allow-origin",
    "access-control-allow-methods","access-control-allow-headers",
    "access-control-allow-credentials","access-control-expose-headers",
    "access-control-max-age","www-authenticate","retry-after","x-request-id",
    "server-timing","vary"))

def affinity(data):
    """Short-lived prefix hint for follow-up chat. Never a routing requirement."""
    msgs = data.get("messages")
    if not isinstance(msgs, list):
        return None
    for entry in msgs[:32]:
        if isinstance(entry, dict) and entry.get("role") == "user":
            value = entry.get("content")
            if not isinstance(value, str) or not value:
                return None
            return hashlib.blake2s(value[:8192].encode("utf-8"), digest_size=16).digest()
    return None

def assignment(busy, costs, requests, turn):
    """Enumerate at most 16 mappings of a short group of new requests.

    First balance streams. Then prefer prefix reuse and a lower byte
    count for the larger queue. A byte count is a hint, not a token count.
    """
    if not (1 <= len(requests) <= 4):
        raise ValueError("batch size")
    best = None
    for bits in range(1 << len(requests)):
        counts, pending = list(busy), list(costs)
        missed = 0
        ids = []
        for j, (size, pref) in enumerate(requests):
            i = ((bits >> j) & 1) ^ turn
            counts[i] += 1
            pending[i] += size
            missed += int(pref is not None and pref != i)
            ids.append(i)
        score = (max(counts), missed, max(pending), bits)
        if best is None or score < best[0]:
            best = (score, ids)
    return best[1]

class Layout:
    """Stable global slot IDs even when replicas have different capacities."""
    def __init__(self, capacities):
        self.capacities = tuple(capacities)
        if not self.capacities or any(type(c) is not int or c < 1 for c in self.capacities):
            raise ValueError("expected positive worker capacities")
        self.offsets = []
        self.total = 0
        for c in self.capacities:
            self.offsets.append(self.total)
            self.total += c

    def locate(self, slot):
        if type(slot) is not int or not 0 <= slot < self.total:
            raise ValueError("invalid slot")
        i = bisect_right(self.offsets, slot) - 1
        return i, slot - self.offsets[i]


def distribute(busy, costs, requests, turn, capacities):
    """Place an admissible batch without enumerating all W**B mappings."""
    if len(requests) > sum(capacities) - sum(busy):
        raise ValueError("batch exceeds free capacity")
    if tuple(capacities) == (2, 2) and requests:
        return assignment(busy, costs, requests, turn)
    counts, pending = list(busy), list(costs)
    choices = [None] * len(requests)
    width = len(capacities)
    for j in sorted(range(len(requests)), key=lambda k: -requests[k][0]):
        size, pref = requests[j]
        def score(i, size=size, pref=pref, turn=turn):
            return ((counts[i] + 1) / capacities[i], pref is not None and i != pref,
                    (pending[i] + size) / capacities[i], (i - turn) % width)
        owner = min((i for i, c in enumerate(capacities) if counts[i] < c), key=score)
        counts[owner] += 1
        pending[owner] += size
        choices[j] = owner
        turn = (owner + 1) % width
    return choices


class Dispatch:
    def __init__(self, delay_ms=None, capacities=(2, 2)):
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.layout = Layout(capacities)
        self.capacities = self.layout.capacities
        self.busy = [0] * len(self.capacities)
        self.cost = [0] * len(self.capacities)
        self.turn = 0
        self.prefix = collections.OrderedDict()
        self.batch = []
        if delay_ms is None:
            delay_ms = int(os.environ.get("DS4_QUEUE_MS", "0"))
        if not 0 <= delay_ms <= 20:
            raise ValueError("invalid grouping delay")
        self.delay = delay_ms * .001

    def reserve(self, owner, size):
        self.turn = (owner + 1) % len(self.capacities)
        self.busy[owner] += 1
        self.cost[owner] += size

    def flush(self):
        if not self.batch:
            return
        # Explicit slot requests cannot migrate. Don't block unrelated workers.
        rest = []
        for r in self.batch:
            target = r[3]
            if target is not None and self.busy[target] < self.capacities[target]:
                self.reserve(target, r[0])
                r[2] = target
            else:
                rest.append(r)
        free = self.layout.total - sum(self.busy)
        todo = [r for r in rest if r[3] is None][:free]
        requests = [(r[0],self.prefix.get(r[1])) for r in todo]
        owners = distribute(self.busy, self.cost, requests, self.turn, self.capacities)
        for r,i in zip(todo, owners):
            self.reserve(i,r[0])
            r[2] = i
        waiting = [r for r in rest if r[2] is None]
        if len(waiting) < len(self.batch):
            self.batch = waiting
            self.cv.notify_all()

    @contextlib.contextmanager
    def acquire(self, key=None, owner=None, size=0, timeout=120):
        with self.cv:
            if owner is not None and not 0 <= owner < len(self.capacities):
                raise ValueError("unknown worker")
            preferred = self.prefix.get(key) if owner is None else owner
            group = owner is None and self.delay and size >= 2048 and preferred is None
            full = owner is not None and self.busy[owner] >= self.capacities[owner]
            if self.batch or group or full or sum(self.busy) == self.layout.total:
                if len(self.batch) >= max(64, self.layout.total * 2):
                    raise TimeoutError("queue full")
                r = [size, key, None, owner]
                now = time.monotonic()
                expires = now + timeout
                if not self.batch:
                    self.deadline = now + (self.delay if group else 0)
                self.batch.append(r)
                if not group or len(self.batch) >= self.layout.total - sum(self.busy):
                    self.deadline = now
                    self.flush()
                while r[2] is None:
                    now = time.monotonic()
                    if now >= expires:
                        self.batch = [p for p in self.batch if p is not r]
                        raise TimeoutError("no free inference slot")
                    if now >= self.deadline:
                        self.flush()
                        if r[2] is None:
                            self.cv.wait(expires - now)
                    else:
                        self.cv.wait(min(expires, self.deadline) - now)
                owner = r[2]
            else:
                if preferred is not None and self.busy[preferred] < self.capacities[preferred]:
                    owner = preferred
                else:
                    owner = distribute(self.busy, self.cost, [(size, None)], self.turn, self.capacities)[0]
                self.reserve(owner, size)
        try:
            yield owner
        finally:
            with self.cv:
                self.busy[owner] -= 1
                self.cost[owner] -= size
                if self.batch:
                    self.flush()

    def remember(self, key, owner):
        if key is not None:
            with self.lock:
                self.prefix[key] = owner
                self.prefix.move_to_end(key)
                if len(self.prefix) > max(32, 8 * self.layout.total):
                    self.prefix.popitem(last=False)

class Front(hs.ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True
    def __init__(self, bind, ports=WORKERS, capacities=(2, 2), delay_ms=None):
        self.ports = tuple(ports)
        self.dispatch = Dispatch(delay_ms, capacities)
        self.layout = self.dispatch.layout
        if len(self.ports) != len(self.layout.capacities) or len(set(self.ports)) != len(self.ports):
            raise ValueError("expected one distinct port per worker")
        self.stop = threading.Event()
        super().__init__(bind, Handler)
    def handle_error(self, *args):
        pass

class Handler(hs.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 60
    def log_message(self, *args):
        pass

    def respond(self, status, data, headers=()):
        if not isinstance(data, bytes):
            data = json.dumps(data,separators=(",",":"),ensure_ascii=False).encode()
        self.begin(status,headers,len(data))
        if self.command != "HEAD":
            self.wfile.write(data)

    def begin(self, status, headers=(), length=None, replica=None):
        self.started = True
        self.send_response_only(status)
        found = False
        for key, val in headers:
            if key.lower() in RESP:
                self.send_header(key,val)
                found |= key.lower() == "content-type"
        if not found:
            self.send_header("Content-Type","application/json; charset=utf-8")
        if length is not None:
            self.send_header("Content-Length",str(length))
        elif self.command != "HEAD" and status not in (204,304):
            self.send_header("Transfer-Encoding","chunked")
        if replica is not None:
            self.send_header("X-Inference-Replica",str(replica))
        self.send_header("Connection","close")
        self.end_headers()

    def fail(self, status, message):
        if not self.started:
            self.respond(status,{"error":{"code":status,"message":message}})

    @contextlib.contextmanager
    def upstream(self, worker, path, body, wait):
        conn = hc.HTTPConnection(ROOT, self.server.ports[worker], timeout=wait)
        headers = {name: self.headers[name] for name in REQ if name in self.headers}
        headers["Connection"] = "close"
        try:
            conn.request(self.command, path, body=body, headers=headers)
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def aggregate(self, path, slots):
        data = []
        layout = self.server.layout
        for i, capacity in enumerate(layout.capacities):
            with self.upstream(i,path,None,6) as res:
                buf = res.read()
                if res.status != 200:
                    self.respond(res.status,buf,res.getheaders())
                    return
                item = json.loads(buf)
                if slots:
                    if (not isinstance(item,list) or len(item) != capacity
                            or sorted(row["id"] for row in item) != list(range(capacity))):
                        self.fail(503,"unexpected worker slot layout")
                        return
                    for row in item:
                        row["id"] += layout.offsets[i]
                    data.extend(item)
                elif item.get("status") != "ok":
                    self.fail(503,"model is loading")
                    return
        self.respond(200,data if slots else {"status":"ok"},res.getheaders())

    def proxy(self):
        self.started = False
        self.close_connection = True
        if self.server.stop.is_set():
            self.fail(503,"shutting down")
            return
        if not self.path.startswith("/") or self.path.startswith("//") or "#" in self.path:
            self.fail(400,"expected a local API path")
            return
        path = self.path
        route = path.split("?",1)[0].rstrip("/") or "/"
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Encoding","identity") != "identity":
            self.fail(400,"send uncompressed input with Content-Length")
            return
        lengths = self.headers.get_all("Content-Length") or ["0"]
        if len(lengths)!=1 or not re.fullmatch("[0-9]{1,9}",lengths[0]):
            self.fail(400,"invalid body length")
            return
        n = int(lengths[0])
        if n > MAX_BODY:
            self.fail(413,"request too large")
            return
        if self.command == "GET" and route in ("/slots","/health","/v1/health"):
            # Query the union before testing for a free slot.
            self.aggregate("/slots" if route == "/slots" else path,route=="/slots")
            return
        body = self.rfile.read(n) if n else None
        if n and len(body)!=n:
            self.fail(400,"incomplete body")
            return
        key = owner = None
        tracked = self.command == "POST" and route in GENERATE
        slotop = re.fullmatch(r"/slots/([0-9]+)",route)
        if slotop:
            slot = int(slotop.group(1))
            if not 0 <= slot < self.server.layout.total:
                self.fail(400,"invalid slot")
                return
            owner, local = self.server.layout.locate(slot)
            path = "/slots/"+str(local)+path[len(route):]
        if tracked and body is not None:
            data = json.loads(body)
            if isinstance(data,dict):
                key = None if data.get("cache_prompt") is False else affinity(data)
                slot = data.get("id_slot",-1)
                if type(slot) is not int or not -1 <= slot < self.server.layout.total:
                    self.fail(400,"invalid id_slot")
                    return
                if slot>=0:
                    owner, data["id_slot"] = self.server.layout.locate(slot)
                    body = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
            del data
        router = self.server.dispatch
        context = router.acquire(key,owner,n) if tracked else contextlib.nullcontext(owner or 0)
        with context as i, self.upstream(i,path,body,3600 if tracked else 120) as res:
            if tracked and 200<=res.status<300:
                router.remember(key,i)
            if self.command=="GET" and route=="/props" and res.status==200:
                obj = json.loads(res.read())
                if "total_slots" in obj:
                    obj["total_slots"] = self.server.layout.total
                self.respond(200,obj,res.getheaders())
                return
            self.begin(res.status,res.getheaders(),replica=i)
            if self.command=="HEAD" or res.status in (204,304):
                return
            while chunk := res.read1(32768):
                self.wfile.write(b"%x\r\n"%len(chunk)+chunk+b"\r\n")
            self.wfile.write(b"0\r\n\r\n")

    def handle_api(self):
        try:
            self.proxy()
        except (ValueError,TypeError,RecursionError,UnicodeError):
            self.fail(400,"invalid input")
        except (OSError,hc.HTTPException,KeyError,AttributeError):
            self.fail(503,"worker unavailable")
    do_GET = do_HEAD = do_POST = do_OPTIONS = do_DELETE = handle_api

def worker_options(args,env,i):
    args, env = list(args), dict(env)
    def value(a):
        if args.count(a)!=1:
            raise ValueError("missing or duplicate "+a)
        return args.index(a)+1
    if (len(WORKERS)!=2 or i not in (0,1) or args[value("-np")]!="4"
        or args[value("--port")]!="8080" or args[value("--host")]!="0.0.0.0"
        or "--api-key-file" not in args or "--offline" not in args):
        raise ValueError("expected local authenticated four-slot profile")
    ctx, t = int(args[value("-c")]), int(args[value("-t")])
    if ctx%4 or t%4 or t<8 or args[value("-tb")]!=str(t):
        raise ValueError("invalid worker partition")
    all_ids = [int(x) for x in env.pop("DS4_PAIR_CPUS").split(",")]
    if len(all_ids)!=t+16 or len(set(all_ids))!=len(all_ids):
        raise ValueError("overlapping CPU groups")
    n = t//2
    cpus = all_ids[i::2]
    if any(c<0 or c>=192 or c//96!=1-i for c in cpus):
        raise ValueError("expected alternating cores of sockets 1 and 0")
    places = [cpus[:1]+cpus[-4:]] + [[k] for k in cpus[1:n]]
    env.update(OMP_PLACES=",".join("{"+",".join(map(str,a))+"}" for a in places),
               OMP_PROC_BIND="close", OMP_DYNAMIC="FALSE",
               DS_SAMPLE_CPUS=",".join(map(str,cpus[n:n+3])),CUDA_VISIBLE_DEVICES=str(i))
    if env.get("PR_GRAPH_LANES","0")!="0":
        env["PR_GRAPH_CPUS"]=",".join(map(str,cpus[:n]))
    if env.get("DS4_LOCAL")=="1":
        env.update(DS4_SOCKET=str(1-i),DS4_LOCAL_CPUS=" ".join(map(str,cpus[:n])))
    for a,v in (("-t",n),("-tb",n),("-np",2),("-c",ctx//2),
                ("--port",WORKERS[i]),("--host",ROOT)):
        args[value(a)] = str(v)
    return args,env

def main(args):
    workers = []
    with Front(("0.0.0.0",8080)) as front:
        def stop(*_):
            front.stop.set()
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        front.timeout = .25
        try:
            for i in range(2):
                cmd,env = worker_options(args,os.environ,i)
                proc = subprocess.Popen(["/opt/engine/llama-server",*cmd],env=env,
                                        stdin=subprocess.DEVNULL)
                workers.append(proc)
                print("DS4_PAIR: launched private worker",i,"with two slots",flush=True)
            while not front.stop.is_set():
                if any(p.poll() is not None for p in workers):
                    raise RuntimeError("a model worker exited")
                front.handle_request()
        finally:
            front.stop.set()
            deadline = time.monotonic()+105
            for p in workers:
                if p.poll() is None:
                    p.terminate()
            for p in workers:
                try:
                    p.wait(timeout=max(1.,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=10)

if __name__ == "__main__":
    main(sys.argv[1:])
