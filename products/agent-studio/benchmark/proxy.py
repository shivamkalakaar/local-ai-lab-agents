"""Metering proxy: both harnesses reach the model only through here.

Each model has a profile: where to send the request (OpenRouter, or our own server on
FarmShare reached through an SSH tunnel), the key if one is needed, and the settings
forced on every request (model, provider, sampling, output cap, reasoning effort). The
harnesses get a dummy key. Every request is logged with what the harness asked for,
what was sent and what came back, so the comparison can be audited afterwards.

URL layout: /m/<model_slug>/r/<run_id>/v1/chat/completions
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import httpx
except ImportError:  # openai 3.x ships the same client as httpx2
    import httpx2 as httpx

# Settings a harness might send that would make the two harnesses' requests differ.
DROPPED = (
    "max_completion_tokens", "reasoning_effort", "seed", "frequency_penalty", "presence_penalty",
    "repetition_penalty", "top_a", "logit_bias", "cache_prompt", "extra_body", "parallel_tool_calls",
    "top_p", "top_k", "min_p", "stop",
)
CALL_CAP = 80  # per run; a backstop above both harnesses' own limits (retries count too)


class Meter:
    def __init__(self, profiles, log_path, dollar_cap):
        self.profiles, self.cap = profiles, dollar_cap
        self.log = Path(log_path).open("a")
        # S8 post-training: with PROXY_LOG_BODIES=1 the exact messages sent and the reply are also written to
        # bodies.jsonl beside the log (training data). Off by default; the audit log above is unchanged.
        self.bodies = Path(log_path).with_name("bodies.jsonl").open("a") if os.environ.get("PROXY_LOG_BODIES") == "1" else None
        self.lock = threading.Lock()
        self.calls, self.spent = {}, 0.0

    def admit(self, run):
        with self.lock:
            if self.spent >= self.cap:
                return f"proxy dollar cap ${self.cap:.2f} reached"
            if self.calls.get(run, 0) >= CALL_CAP:
                return f"proxy call cap {CALL_CAP} reached for this run"
            self.calls[run] = self.calls.get(run, 0) + 1
        return None

    def record(self, row, body=None, reply=None):
        with self.lock:
            self.spent += (row.get("usage") or {}).get("cost") or 0.0
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
            if self.bodies is not None and body is not None:
                self.bodies.write(json.dumps({"run": row["run"], "model_slug": row["model_slug"], "t": row["t"],
                                              "status": row.get("status"), "finish_reason": row.get("finish_reason"),
                                              "messages": body.get("messages", []), "reply": reply}) + "\n")
                self.bodies.flush()


def prepare(body, forced, drop=()):
    requested = {k: body.get(k) for k in list(forced) + list(DROPPED) + list(drop) if k in body}
    for k in (*DROPPED, *drop):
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
    client = httpx.Client(timeout=httpx.Timeout(900, connect=20))  # above both harnesses' 600 s wait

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

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            if len(parts) < 5 or parts[0] != "m" or parts[2] != "r" or not self.path.endswith("/chat/completions"):
                return self._send_json(404, {"error": {"message": "unknown path"}})
            slug, run = parts[1], parts[3]
            profile = meter.profiles.get(slug)
            if profile is None:
                return self._send_json(404, {"error": {"message": f"unknown model {slug}"}})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            refusal = meter.admit(run)
            if refusal:
                return self._send_json(403, {"error": {"message": refusal}})
            requested = prepare(body, profile["forced"], profile.get("drop", ()))
            row = {
                "run": run,
                "model_slug": slug,
                "t": time.time(),
                "stream": bool(body.get("stream")),
                "n_messages": len(body.get("messages", [])),
                "prompt_chars": len(json.dumps(body.get("messages", []))),
                "tools": [t.get("function", {}).get("name") for t in body.get("tools", []) or []],
                "tools_chars": len(json.dumps(body.get("tools", []) or [])),
                "requested": requested,
                "sent": {k: body[k] for k in profile["forced"]},
            }
            reply = {"content": "", "reasoning": "", "tool_calls": []}
            headers = {"Content-Type": "application/json"}
            if profile.get("key"):
                headers["Authorization"] = f"Bearer {profile['key']}"
            start = time.monotonic()
            try:
                if body.get("stream"):
                    self._stream(client, profile["upstream"], body, headers, row, reply)
                else:
                    resp = client.post(profile["upstream"], json=body, headers=headers)
                    row["status"] = resp.status_code
                    data = resp.content
                    if resp.is_success:
                        payload = resp.json()
                        row["provider"] = payload.get("provider") or profile.get("provider_label")
                        row["model_answered"] = payload.get("model")
                        row["usage"] = summarize_usage(payload.get("usage"))
                        choice = (payload.get("choices") or [{}])[0]
                        row["finish_reason"] = choice.get("finish_reason")
                        row["tool_calls"] = len((choice.get("message") or {}).get("tool_calls") or [])
                        msg = choice.get("message") or {}
                        reply.update(content=msg.get("content") or "", reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
                                     tool_calls=msg.get("tool_calls") or [])
                    else:
                        row["error"] = resp.text[:300]
                    self.send_response(resp.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:  # network trouble upstream: report it to the harness as a 502
                row.setdefault("status", 502)
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                try:
                    self._send_json(502, {"error": {"message": row["error"]}})
                except Exception:
                    pass
            finally:
                row["ms"] = round((time.monotonic() - start) * 1000)
                meter.record(row, body, reply)

        def _stream(self, client, url, body, headers, row, reply):
            with client.stream("POST", url, json=body, headers=headers) as resp:
                row["status"] = resp.status_code
                if resp.status_code != 200:
                    data = resp.read()
                    row["error"] = data[:300].decode(errors="replace")
                    self.send_response(resp.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.headers.get("content-type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                tool_calls = set()
                for line in resp.iter_lines():
                    self.wfile.write((line + "\n").encode())
                    self.wfile.flush()
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    try:
                        chunk = json.loads(line[5:])
                    except ValueError:
                        continue
                    row["provider"] = chunk.get("provider", row.get("provider"))
                    row["model_answered"] = chunk.get("model", row.get("model_answered"))
                    if chunk.get("usage"):
                        row["usage"] = summarize_usage(chunk["usage"])
                    if chunk.get("error"):
                        row["error"] = json.dumps(chunk["error"])[:300]
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        reply["content"] += delta.get("content") or ""
                        reply["reasoning"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
                        for tc in delta.get("tool_calls") or []:
                            tool_calls.add(tc.get("index", 0))
                            reply["tool_calls"].append(tc)  # streamed fragments, in order
                row["tool_calls"] = len(tool_calls)

    return Handler


def start(profiles, log_path, dollar_cap):
    meter = Meter(profiles, log_path, dollar_cap)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(meter))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, meter
