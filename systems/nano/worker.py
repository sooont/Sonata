"""Loopback text worker. A single owner advances independent request slots.

All token positions and sampled tokens are request-private. The HTTP threads
do not touch CUDA. Only text chat, plain text completion and tokenization are
supported. No tools, media, structured decoding or persistent prompt cache.
"""

import codecs
import contextlib
import hashlib
import hmac
import http.server as web
import json
import math
import os
import queue
import re
import secrets
import threading
import time

ADDRESS = "127.0.0.1"
CHAT = "/v1/chat/completions"
PLAIN = "/v1/completions"
DONE = b"data: [DONE]\n\n"


class Vocabulary:
    def __init__(self, source):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.encoder = MistralTokenizer.from_file(str(source))
        self.raw = self.encoder.instruct_tokenizer.tokenizer
        self.eos = self.raw.eos_id
        self.enter = self.raw.get_special_token("[THINK]")
        self.leave = self.raw.get_special_token("[/THINK]")
        self.size = self.raw.n_words

    def chat(self, messages, effort):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        try:
            req = ChatCompletionRequest.model_validate(
                {"messages": messages, "reasoning_effort": effort}
            )
            return self.encoder.encode_chat_completion(req).tokens
        except Exception as exc:
            raise ValueError("invalid text chat") from exc

    def encode(self, text, bos=True):
        if not isinstance(text, str):
            raise TypeError("expected text")
        return self.raw.encode(text, bos=bos, eos=False)

    def bytes(self, token):
        return self.raw.id_to_byte_piece(token)


def integer(v, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError("invalid integer")
    return v


def number(v, lo, hi):
    if type(v) not in (float, int) or not lo <= v <= hi or not math.isfinite(v):
        raise ValueError("out of range")
    return float(v)


class Request:
    def __init__(self, app, path, payload):
        self.route = path
        self.chat = path == CHAT
        self.stream = payload.get("stream", False)
        self.ignore_eos = payload.get("ignore_eos", False)
        self.timings = payload.get("timings_per_token", False)
        opts = payload.get("stream_options") or {}
        if not isinstance(opts, dict):
            raise TypeError("invalid stream options")
        self.usage = opts.get("include_usage", False)
        if any(
            type(v) is not bool for v in (self.stream, self.ignore_eos, self.timings, self.usage)
        ):
            raise ValueError("expected boolean flags")
        if any(
            payload.get(k)
            for k in (
                "tools",
                "tool_choice",
                "response_format",
                "stop",
                "logprobs",
                "logit_bias",
                "presence_penalty",
                "frequency_penalty",
            )
        ):
            raise ValueError("unsupported generation controls")
        integer(payload.get("n", 1), 1, 1)
        if payload.get("model", app.alias) != app.alias:
            raise ValueError("unknown model")
        self.seed = integer(payload.get("seed", secrets.randbits(62)), 0, 2**63 - 1)
        self.temperature = number(payload.get("temperature", 0.6), 0, 2)
        self.top_p = number(payload.get("top_p", 0.95), 1e-8, 1)
        self.index = integer(payload.get("id_slot", -1), -1, app.slots - 1)
        self.cache_scope = None
        self.cached = 0
        self.checkpoint_at = None
        scope = payload.get("prompt_cache_key")
        if scope is not None:
            if not isinstance(scope, str) or not 1 <= len(scope) <= 256:
                raise ValueError("expected a nonempty cache key of at most 256 characters")
            if app.prefix and payload.get("cache_prompt", True) is True:
                self.cache_scope = hashlib.sha256(scope.encode("utf-8")).digest()
        self.vocab = app.vocab
        if self.chat:
            msgs = payload["messages"]
            if (
                not isinstance(msgs, list)
                or not msgs
                or len(msgs) > 1024
                or not all(
                    isinstance(m, dict)
                    and m.get("role") in ("user", "system", "assistant")
                    and isinstance(m.get("content"), str)
                    for m in msgs
                )
            ):
                raise ValueError("expected text messages")
            self.prompt = self.vocab.chat(msgs, payload.get("reasoning_effort") or "low")
        else:
            p = payload["prompt"]
            if isinstance(p, list):
                self.prompt = [integer(x, 0, self.vocab.size - 1) for x in p]
            else:
                self.prompt = self.vocab.encode(p)
        left = app.capacity - len(self.prompt)
        if not self.prompt or left < 1:
            raise ValueError("empty or long prompt")
        self.limit = integer(
            payload.get("max_completion_tokens", payload.get("max_tokens", min(left, 1024))),
            1,
            left,
        )
        self.reasoning_budget = -1
        self.thinking = False
        self.reasoning_tokens = 0
        self.forced_at = None
        if self.chat:
            if "reasoning_budget" in payload:
                self.reasoning_budget = integer(payload["reasoning_budget"], -1, 2**20)
            elif (payload.get("reasoning_effort") or "low") == "low" and app.reasoning_budget >= 0:
                # Keep space for the closing marker and the visible answer.
                self.reasoning_budget = min(app.reasoning_budget, max(0, self.limit // 2 - 2))
        self.identifier = ("chatcmpl-" if self.chat else "cmpl-") + secrets.token_hex(10)
        self.created = int(time.time())
        self.start = time.perf_counter()
        self.prompt_cursor = 0
        self.prev = None
        self.generator = None
        self.generated = 0
        self.first = None
        self.canceled = threading.Event()
        self.output = queue.Queue(maxsize=1024)

    def send(self, item):
        try:
            self.output.put_nowait(item)
        except queue.Full:
            self.canceled.set()

    def accept(self, token, now, defer_to=None):
        self.generated += 1
        if self.chat:
            if (
                self.thinking
                and token != self.vocab.leave
                and self.reasoning_budget >= 0
                and self.reasoning_tokens >= self.reasoning_budget
            ):
                token = self.vocab.leave
                self.forced_at = self.generated
            if token == self.vocab.enter:
                self.thinking = True
            elif token == self.vocab.leave:
                self.thinking = False
            elif self.thinking:
                self.reasoning_tokens += 1
        self.prev = token
        if self.first is None:
            self.first = now
        end = None
        if token == self.vocab.eos and not self.ignore_eos:
            end = "stop"
        elif self.generated >= self.limit:
            end = "length"
        item = (token, self.generated, end, now, self.first)
        if defer_to is not None and end is None and self.generated > 1:
            defer_to.append((self, item))
        else:
            self.send(item)
        return end is not None


def response(job, alias):
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    section = "content"
    accumulated = {"content": [], "reasoning_content": []}
    counts = {"content": 0, "reasoning_content": 0}
    ident = {
        "id": job.identifier,
        "created": job.created,
        "model": alias,
        "object": ("chat.completion" if job.chat else "text_completion")
        + (".chunk" if job.stream and job.chat else ""),
    }
    while True:
        item = job.output.get(timeout=600)
        if item is None:
            raise RuntimeError("generation aborted")
        token, n, finish, now, first = item
        if job.chat and token in (job.vocab.enter, job.vocab.leave):
            section = "reasoning_content" if token == job.vocab.enter else "content"
        elif token != job.vocab.eos:
            counts[section] += 1
        piece = decoder.decode(job.vocab.bytes(token), final=finish is not None)
        if not job.stream:
            accumulated[section].append(piece)
        pp = max(1e-9, first - job.start)
        gen = max(1e-9, now - first)
        stats = {
            "prompt_n": len(job.prompt),
            "cache_n": job.cached,
            "body_n": counts["content"],
            "thinking_n": counts["reasoning_content"],
            "prompt_ms": 1000 * pp,
            "prompt_per_second": len(job.prompt) / pp,
            "predicted_n": n,
            "predicted_ms": gen * 1000,
            "predicted_per_second": (n - 1) / gen,
            "reasoning_budget": job.reasoning_budget,
            "forced_close": job.forced_at is not None and n >= job.forced_at,
        }
        if job.stream or finish:
            choice = {"index": 0, "finish_reason": finish}
            if job.chat:
                if job.stream:
                    part = {"role": "assistant"} if n == 1 else {}
                    if piece:
                        part[section] = piece
                    choice["delta"] = part
                else:
                    msg = {"role": "assistant", "content": "".join(accumulated["content"])}
                    if accumulated["reasoning_content"]:
                        msg["reasoning_content"] = "".join(accumulated["reasoning_content"])
                    choice["message"] = msg
            else:
                choice["text"] = piece if job.stream else "".join(accumulated["content"])
            obj = {**ident, "choices": [choice]}
            if job.timings:
                obj["timings"] = stats
            if finish:
                usage = {
                    "prompt_tokens": len(job.prompt),
                    "completion_tokens": n,
                    "total_tokens": len(job.prompt) + n,
                    "prompt_tokens_details": {"cached_tokens": job.cached},
                    "completion_tokens_details": {"reasoning_tokens": counts["reasoning_content"]},
                }
                if not job.stream:
                    obj["usage"] = usage
            yield obj
            if finish and job.stream and job.usage:
                yield {**ident, "choices": [], "usage": usage}
        if finish:
            return


class Scheduler:
    def __init__(
        self,
        slots,
        capacity,
        vocab,
        alias,
        reasoning_budget=-1,
        sampler=None,
        join_ms=0,
        prefix=False,
    ):
        self.sampler = sampler
        self.prefix = prefix
        self.scopes = [None] * slots
        self.join_s = number(join_ms, 0, 50) / 1000
        self.reasoning_budget = integer(reasoning_budget, -1, 2**20)
        self.slots = slots
        self.capacity = capacity
        self.vocab = vocab
        self.alias = alias
        self.cond = threading.Condition()
        self.jobs = [None] * slots
        self.online = True

    def assign(self, job):
        with self.cond:
            if not self.online:
                return False
            order = range(self.slots)
            if self.prefix and job.index == -1:
                # Keep a conversation on its previous slot if available.
                order = sorted(
                    order,
                    key=lambda i: (self.scopes[i] != job.cache_scope, self.scopes[i] is not None),
                )
            for i in order:
                if self.jobs[i] is None and job.index in (-1, i):
                    self.scopes[i] = job.cache_scope
                    job.index = i
                    self.jobs[i] = job
                    self.cond.notify()
                    return True
            return False

    def finish(self, job):
        with self.cond:
            if self.jobs[job.index] is job:
                self.jobs[job.index] = None

    def batch(self):
        with self.cond:
            self.cond.wait_for(lambda: not self.online or any(self.jobs))
            if (
                self.join_s
                and self.online
                and None in self.jobs
                and all(j is None or (j.prev is None and j.prompt_cursor == 0) for j in self.jobs)
            ):
                # Bound the delay to one initial batch. Never wait for new requests
                # while an existing slot has either prefill or decode work in flight.
                self.cond.wait_for(
                    lambda: not self.online or None not in self.jobs, timeout=self.join_s
                )
            return [job for job in self.jobs if job] if self.online else []

    def status(self):
        with self.cond:
            return [
                {"id": i, "is_processing": r is not None, "n_ctx": self.capacity}
                for i, r in enumerate(self.jobs)
            ]

    def stop(self):
        with self.cond:
            self.online = False
            for job in self.jobs:
                if job:
                    job.send(None)
            self.cond.notify_all()


class Server(web.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(self, port, key, app):
        if port != 0 and not 1024 <= port <= 65535:
            raise ValueError("invalid port")
        if (
            key.is_symlink()
            or not key.is_file()
            or (
                os.name == "posix"
                and (key.stat().st_mode & 0o077 or key.stat().st_uid != os.getuid())
            )
        ):
            raise ValueError("use an owner-only key file")
        value = key.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[a-zA-Z0-9_-]{32,180}", value):
            raise ValueError("invalid key file")
        self.expected = b"Bearer " + value.encode("ascii")
        self.app = app
        super().__init__((ADDRESS, port), Handler)

    def handle_error(self, *args):
        pass


class Handler(web.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def log_message(self, *args):
        pass

    def begin(self, status, mime, size=None):
        self.started = True
        self.send_response(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def reply(self, status, data):
        raw = json.dumps(data, allow_nan=False).encode("utf-8")
        self.begin(status, "application/json", len(raw))
        self.wfile.write(raw)

    def fail(self, status, message):
        if not self.started:
            self.reply(status, {"error": {"message": message, "code": status}})

    def dispatch(self):
        self.close_connection = True
        self.started = False
        try:
            auth = self.headers.get_all("Authorization") or []
            if len(auth) != 1 or not hmac.compare_digest(
                auth[0].encode("latin1"), self.server.expected
            ):
                return self.fail(401, "authentication required")
            app = self.server.app
            if not app.online:
                return self.fail(503, "worker unavailable")
            if self.command == "GET":
                if self.path in ("/health", "/v1/health"):
                    return self.reply(200, {"status": "ok"})
                if self.path == "/slots":
                    return self.reply(200, app.status())
                if self.path == "/v1/models":
                    return self.reply(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": app.alias,
                                    "object": "model",
                                    "created": 0,
                                    "owned_by": "sonata",
                                }
                            ],
                        },
                    )
                return self.fail(404, "unknown route")
            lengths = self.headers.get_all("Content-Length") or []
            if self.headers.get("Transfer-Encoding") or len(lengths) != 1:
                return self.fail(400, "expected one content length")
            n = integer(int(lengths[0]), 1, 4 << 20)
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                return self.fail(400, "bad payload")
            if self.path == "/tokenize":
                return self.reply(
                    200,
                    {"tokens": app.vocab.encode(data["content"], data.get("add_special", False))},
                )
            if self.path == "/detokenize":
                ids = [integer(t, 0, app.vocab.size - 1) for t in data["tokens"]]
                return self.reply(200, {"content": app.vocab.raw.decode(ids)})
            if self.path not in (CHAT, PLAIN):
                return self.fail(404, "unsupported route")
            job = Request(app, self.path, data)
            if not app.assign(job):
                return self.fail(503, "no available slot")
            try:
                for item in response(job, app.alias):
                    if not job.stream:
                        return self.reply(200, item)
                    if not self.started:
                        self.begin(200, "text/event-stream; charset=utf-8")
                    raw = json.dumps(item, allow_nan=False, ensure_ascii=False).encode("utf-8")
                    self.wfile.write(b"data: " + raw + b"\n\n")
                self.wfile.write(DONE)
            finally:
                job.canceled.set()
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            self.fail(400, "invalid request or unsupported options")
        except (OSError, queue.Empty, RuntimeError):
            self.fail(503, "worker failed")

    do_GET = dispatch
    do_POST = dispatch


@contextlib.contextmanager
def listen(scheduler, port, key):
    with Server(port, key, scheduler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            scheduler.stop()
            server.shutdown()
            thread.join()
