"""Metering proxy: every harness reaches the model only through here.

It holds the real OpenRouter key (harnesses get a dummy one), forces the same model,
provider, sampling, output cap and reasoning effort on every request, and logs what was
sent and what came back, so the comparison can be audited afterwards.
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

UPSTREAM = "https://openrouter.ai/api/v1/chat/completions"
FORCED = {
    "model": "thinkingmachines/inkling-2-mini",
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "max_tokens": 8192,
    "reasoning": {"effort": "high"},
    "provider": {"order": ["primeintellect/fp4"], "allow_fallbacks": False, "require_parameters": True},
    "usage": {"include": True},
}
# Settings a harness might send that would make the two runs differ. Removed before forwarding.
DROPPED = (
    "max_completion_tokens", "reasoning_effort", "seed", "frequency_penalty", "presence_penalty",
    "repetition_penalty", "top_a", "logit_bias", "cache_prompt", "extra_body",
    "parallel_tool_calls",  # the pinned provider rejects it under require_parameters
)
CALL_CAP = 80  # backstop above both harnesses' own 60-call limit; retries count too


class Meter:
    def __init__(self, key, log_path, dollar_cap, *, upstream=UPSTREAM, forced=None, call_cap=CALL_CAP, run_id=None):
        self.key, self.cap = key, dollar_cap
        self.upstream = upstream
        self.forced = FORCED if forced is None else forced
        self.call_cap, self.run_id = call_cap, run_id
        self.log = Path(log_path).open("a")
        self.limit_marker = Path(log_path).with_suffix(".call-cap") if run_id else None
        self.reply_marker = Path(log_path).with_suffix(".accepted") if run_id else None
        self.lock = threading.Lock()
        self.calls, self.spent = {}, 0.0

    def admit(self, run):
        with self.lock:
            if self.spent >= self.cap:
                return f"proxy dollar cap ${self.cap:.2f} reached"
            if self.run_id is not None and self.run_id != run:
                return "unknown run"
            if self.calls.get(run, 0) >= self.call_cap:
                if self.limit_marker:
                    self.limit_marker.touch()
                return f"proxy call cap {self.call_cap} reached for this run"
            self.calls[run] = self.calls.get(run, 0) + 1
        return None

    def record(self, row):
        with self.lock:
            self.spent += row.get("usage", {}).get("cost") or 0.0
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()

    def accepted(self):
        # Persist the first model reply before the harness can act on it. A
        # disconnected Colab runtime must not give the same agent another turn.
        with self.lock:
            if self.reply_marker is not None:
                with self.reply_marker.open("w") as f:
                    f.write(str(time.time()))
                    f.flush()
                    os.fsync(f.fileno())
                self.reply_marker = None


def prepare(body, forced=FORCED):
    requested = {k: body.get(k) for k in list(forced) + list(DROPPED) if k in body}
    if forced is not FORCED:
        for k in set(body) - {"messages", "tools", "tool_choice", "stream"}:
            body.pop(k)
    for k in DROPPED:
        body.pop(k, None)
    body.update(json.loads(json.dumps(forced)))
    if body.get("stream"):
        body["stream_options"] = {"include_usage": True}
    return requested


def summarize_usage(usage):
    usage = usage or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost": usage.get("cost"),
    }


def make_handler(meter):
    client = httpx.Client(timeout=httpx.Timeout(960 if meter.run_id else 300, connect=20), trust_env=False)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):
            pass

        def _send_json(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _native(self, method):
            # Local Coder uses llama.cpp's tokenizer and model properties. Only
            # these three read-only helpers are reachable through a run's route.
            prefix = f"/r/{meter.run_id}/"
            endpoint = self.path.removeprefix(prefix)
            allowed = {"GET": {"props"}, "POST": {"apply-template", "tokenize"}}
            if meter.run_id is None or not self.path.startswith(prefix) or endpoint not in allowed[method]:
                return self._send_json(404, {"error": "unknown path"})
            url = meter.upstream.removesuffix("/v1/chat/completions") + "/" + endpoint
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null")
            if endpoint == "apply-template":
                body["reasoning_effort"] = meter.forced["reasoning_effort"]
            headers = {"Authorization": f"Bearer {meter.key}"} if meter.key else {}
            try:
                res = client.request(method, url, json=body, headers=headers)
                self._send_json(res.status_code, res.json())
            except (ValueError, httpx.HTTPError):
                self._send_json(502, {"error": "model metadata unavailable"})

        def do_GET(self):
            self._native("GET")

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            if len(parts) < 3 or parts[0] != "r" or not self.path.endswith("/chat/completions"):
                return self._native("POST")
            run = parts[1]
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            refusal = meter.admit(run)
            if refusal:
                return self._send_json(403, {"error": {"message": refusal}})
            requested = prepare(body, meter.forced)
            row = {
                "run": run,
                "t": time.time(),
                "accepted": False,
                "stream": bool(body.get("stream")),
                "n_messages": len(body.get("messages", [])),
                "prompt_chars": len(json.dumps(body.get("messages", []))),
                "tools": [t.get("function", {}).get("name") for t in body.get("tools", []) or []],
                "tools_chars": len(json.dumps(body.get("tools", []) or [])),
                "requested": requested,
                "sent": {k: body[k] for k in meter.forced},
            }
            headers = {"Content-Type": "application/json"}
            if meter.key:
                headers["Authorization"] = f"Bearer {meter.key}"
            start = time.monotonic()
            self.reply_started = False
            try:
                if body.get("stream"):
                    self._stream(client, body, headers, row)
                else:
                    resp = client.post(meter.upstream, json=body, headers=headers)
                    row["status"] = resp.status_code
                    data = resp.content
                    if resp.is_success:
                        payload = resp.json()
                        meter.accepted()
                        row["accepted"] = True
                        row["provider"] = payload.get("provider")
                        row["usage"] = summarize_usage(payload.get("usage"))
                        choice = (payload.get("choices") or [{}])[0]
                        row["finish_reason"] = choice.get("finish_reason")
                        row["tool_calls"] = len((choice.get("message") or {}).get("tool_calls") or [])
                        row["malformed"] = malformed(choice.get("message", {}).get("tool_calls", []),
                                                     row["finish_reason"])
                    else:
                        row["error"] = resp.text[:300]
                    self.send_response(resp.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.reply_started = True
                    self.wfile.write(data)
            except Exception as exc:  # network trouble upstream: report it to the harness as a 502
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                if not self.reply_started:
                    row["status"] = 502
                    try:
                        self._send_json(502, {"error": {"message": row["error"]}})
                    except OSError:
                        pass
            finally:
                row["ms"] = round((time.monotonic() - start) * 1000)
                meter.record(row)

        def _stream(self, client, body, headers, row):
            with client.stream("POST", meter.upstream, json=body, headers=headers) as resp:
                row["status"] = resp.status_code
                if resp.status_code != 200:
                    data = resp.read()
                    row["error"] = data[:300].decode(errors="replace")
                    self.send_response(resp.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.reply_started = True
                    self.wfile.write(data)
                    return
                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.headers.get("content-type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.reply_started = True
                tool_calls = {}
                for line in resp.iter_lines():
                    if not row["accepted"] and line.startswith("data:") and line.strip() != "data: [DONE]":
                        meter.accepted()
                        row["accepted"] = True
                    self.wfile.write((line + "\n").encode())
                    self.wfile.flush()
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    try:
                        chunk = json.loads(line[5:])
                    except ValueError:
                        continue
                    row["provider"] = chunk.get("provider", row.get("provider"))
                    if chunk.get("usage"):
                        row["usage"] = summarize_usage(chunk["usage"])
                    if chunk.get("error"):
                        row["error"] = json.dumps(chunk["error"])[:300]
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
                        for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                            fn = tool_calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                            for k in fn:
                                fn[k] += (tc.get("function") or {}).get(k) or ""
                row["tool_calls"] = len(tool_calls)
                row["malformed"] = malformed([{"function": f} for f in tool_calls.values()], row.get("finish_reason"))

    return Handler


def malformed(calls, reason):
    if reason == "tool_calls" and not calls:
        return True
    for call in calls or []:
        fn = call.get("function") or {}
        try:
            if not fn.get("name") or not isinstance(json.loads(fn["arguments"]), dict):
                return True
        except (KeyError, TypeError, ValueError):
            return True
    return False


def start(key, log_path, dollar_cap, **options):
    meter = Meter(key, log_path, dollar_cap, **options)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(meter))
    server.daemon_threads = not bool(options.get("run_id"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, meter
