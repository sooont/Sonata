"""Local streaming client for Sonata's authenticated loopback service."""

import argparse
import http.client
import json
import re
import sys
from pathlib import Path


def complete(args, messages):
    secret = args.key_file.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{32,180}", secret):
        raise ValueError("invalid key file")
    payload = {"messages": messages, "stream": True, "temperature": args.temperature}
    if args.model:
        payload["model"] = args.model
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Authorization": "Bearer " + secret, "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            hint = {
                400: "check model name, prompt length and generation options",
                401: "check the local key file",
                403: "check the local key file",
                503: "check available slots and worker status",
            }.get(response.status, response.reason)
            raise RuntimeError(f"HTTP {response.status}, {hint}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            for choice in json.loads(data).get("choices", []):
                chunk = choice.get("delta", {}).get("content")
                if chunk:
                    yield chunk
                if choice.get("finish_reason") == "length":
                    print("\n[response limit reached]", file=sys.stderr)
        raise RuntimeError("stream ended before the completion marker")
    finally:
        conn.close()


def main(argv):
    p = argparse.ArgumentParser(prog="sonata chat", description=__doc__)
    p.add_argument(
        "prompt",
        nargs="?",
        help="omit to chat interactively. /reset clears history and /quit exits",
    )
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--key-file", type=Path, default=Path.home() / ".sonata" / "access.key")
    p.add_argument("--model")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int)
    args = p.parse_args(argv)
    if (
        not 1024 <= args.port <= 65535
        or not 0 <= args.temperature <= 2
        or (args.max_tokens is not None and args.max_tokens < 1)
    ):
        p.error("invalid port, temperature or generation limit")
    messages = []
    try:
        while True:
            prompt = args.prompt if args.prompt is not None else input("> ")
            if args.prompt is None:
                if prompt == "/quit":
                    return
                if prompt == "/reset":
                    messages.clear()
                    continue
                if not prompt.strip():
                    continue
            messages.append({"role": "user", "content": prompt})
            pieces = []
            for piece in complete(args, messages):
                pieces.append(piece)
                print(piece, end="", flush=True)
            print()
            if args.prompt is not None:
                return
            messages.append({"role": "assistant", "content": "".join(pieces)})
    except (EOFError, KeyboardInterrupt):
        print()
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        raise SystemExit(f"sonata chat: {exc}") from exc
