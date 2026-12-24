#!/usr/bin/env python3
"""Fake Local Coder backend for UI work. It replays a recorded agent run, so no model or GPU is needed.

    python web/dev/fake_server.py                      # hosted style: broker + workspaces, http://127.0.0.1:8766/
    python web/dev/fake_server.py --local              # local CLI style: one workspace, no broker (prints a sign-in link)
    python web/dev/fake_server.py --static path/to/out --warmup 8 --speed 2

What it serves:
- the static web export (default web/out);
- a broker at /broker/api/{health,start,status,upload,end}, shaped like hosted/modal_app.py: /api/health lists the
  available models, /api/start accepts a model id (others are refused) and the blank source, and /api/status returns
  eta_seconds with the broker's rule (eta_seconds in modal_app.py) over earlier simulated cold starts;
- each hosted session on its own port (its own origin), like one Sandbox per visitor: the same static export plus the
  workspace API at /api/*, shaped like coder/server.py (session, events long-poll, send, stop, steer, approve, answer,
  mode, trust, new, tree, file, diff, accept, reject, restore, checkpoints, stats, download). The start page moves
  to that origin when the session is ready, so no workspace call crosses origins.

On the first request of a session it replays hosted/measure-logs/<challenge>/run-1.jsonl (Inkling 2 Mini on an L4,
measured 2026-12-10) and applies the recorded edits to a temporary copy of that gallery challenge. Gallery sources use
their own challenge; GitHub, zip and the sample project use invoicer. A GitHub source is not cloned (the invoicer copy
is renamed), and a zip upload becomes the workspace, but the replayed edits then apply only where the text matches. A
blank source starts empty and replays a short synthetic run that writes one file. Later requests get a short canned
answer. With --ask-after N (default 4) the replay pauses before the Nth tool call with a synthetic ask_user question,
to exercise the "waiting for your answer" state. Recorded shell commands are not run, so files they changed in the
original run are not changed here.

Invite codes for testing: any non-empty code works; BAD is refused (403); FAIL makes the cold start fail; BUSY returns
503 as when all GPUs are in use. Standard library only; it does not import coder/.
"""
import argparse
import difflib
import hashlib
import io
import json
import mimetypes
import re
import secrets
import shutil
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

WEB = Path(__file__).resolve().parent.parent
PRODUCT = WEB.parent
SKIP = {".git", "__pycache__", ".local-coder", "node_modules", ".pytest_cache", ".venv", "target"}
GITHUB = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}?(\.git)?/?$")
DELAYS = {"tool_call": 0.45, "tool_result": 0.3, "usage": 0.15, "context": 0.05, "diff": 0.25, "nudge": 0.2,
          "compaction": 0.3, "checkpoint": 0.02}
STAGES = [(0.12, "scheduling"), (0.65, "loading"), (0.72, "model-ready"), (0.88, "preparing"), (1.0, "starting-ui")]
MODELS = {"inkling-2-mini": "Inkling 2 Mini"}  # the models the fake broker serves, as MODELS in modal_app.py


def eta_seconds(history, kind, stage, offsets, elapsed):
    """The broker's estimate (hosted/modal_app.py eta_seconds): the median time earlier cold starts still needed after
    reaching this stage, minus the time spent in it. None before any cold start was measured."""
    measured = [h for h in history if "ready" in h]
    same = [h for h in measured if h.get("kind") == kind]
    samples = same if len(same) >= 3 else measured
    start = 0.0 if stage == "scheduling" else offsets.get(stage)
    remaining = [h["ready"] - h.get(stage, 0.0) for h in samples if stage == "scheduling" or stage in h]
    if start is None or not remaining:
        start, remaining = 0.0, [h["ready"] for h in samples]
    if not remaining:
        return None
    remaining.sort()
    middle = len(remaining) // 2
    median = remaining[middle] if len(remaining) % 2 else (remaining[middle - 1] + remaining[middle]) / 2
    return max(0, round(median - (elapsed - start)))


def simulated_offsets(warmup):
    """Seconds from creation to each simulated stage (the fake's $RUN/stages)."""
    offsets, edge = {}, 0.0
    for end, name in STAGES:
        if name != "scheduling":
            offsets[name] = round(edge * warmup, 1)
        edge = end
    offsets["ready"] = round(warmup, 1)
    return offsets


def blank_replay():
    """A short synthetic run for an empty workspace: write one file and finish."""
    content = 'def greet(name):\n    return f"Hello, {name}!"\n\n\nif __name__ == "__main__":\n    print(greet("world"))\n'
    diff = "".join(difflib.unified_diff([], content.splitlines(True), "/dev/null", "b/hello.py"))
    return [
        {"type": "thinking", "text": "The workspace is empty, so I will create a small script."},
        {"type": "tool_call", "name": "write_file", "args": {"path": "hello.py", "content": content}, "id": "blank-1"},
        {"type": "diff", "path": "hello.py", "text": diff},
        {"type": "tool_result", "name": "write_file", "id": "blank-1", "status": "ok", "content": "Wrote hello.py."},
        {"type": "end", "status": "unverified", "text": "I created hello.py with a greet() function. (Synthetic run from "
         "the fake server.)", "calls": 1, "malformed": 0},
    ]


def digest(data):
    return hashlib.sha1(data).hexdigest() if data is not None else None


class Workspace:
    """A temporary folder with a review baseline, per-turn checkpoints and the same change codes as coder/review.py."""

    def __init__(self, root):
        self.root = root
        self.base = self.snapshot()
        self.turns = {}

    def files(self):
        for path in sorted(self.root.rglob("*")):
            rel = path.relative_to(self.root)
            if path.is_file() and not set(rel.parts) & SKIP:
                yield str(rel)

    def snapshot(self):
        return {p: (self.root / p).read_bytes() for p in self.files()}

    def changes(self):
        now = self.snapshot()
        out = {}
        for path in self.base.keys() | now.keys():
            if path not in self.base:
                out[path] = "A"
            elif path not in now:
                out[path] = "D"
            elif self.base[path] != now[path]:
                out[path] = "M"
        return out

    def diff(self, path):
        change = self.changes().get(path)
        if not change:
            raise ValueError("This file has no pending changes.")
        old, new = self.base.get(path), self._read(path)
        return {"path": path, "version": [digest(old), digest(new)], "change": change,
                "original": (old or b"").decode("utf-8", "replace"), "modified": (new or b"").decode("utf-8", "replace")}

    def _read(self, path):
        file = self.root / path
        return file.read_bytes() if file.is_file() else None

    def checked(self, path):
        file = (self.root / path).resolve()
        if not file.is_relative_to(self.root.resolve()):
            raise ValueError("Path outside the workspace.")
        return file

    def resolve(self, path, version, reject):
        current = self.diff(path)
        if version != current["version"]:
            raise RuntimeError("This file changed. Reopen the diff before reviewing it.")
        if reject:
            old = self.base.get(path)
            if old is None:
                self.checked(path).unlink()
            else:
                self.checked(path).parent.mkdir(parents=True, exist_ok=True)
                self.checked(path).write_bytes(old)
        else:
            new = self._read(path)
            if new is None:
                self.base.pop(path, None)
            else:
                self.base[path] = new

    def restore(self, turn):
        if turn not in self.turns:
            raise ValueError("Unknown turn checkpoint.")
        saved = self.turns[turn]
        for path in self.snapshot().keys() - saved.keys():
            self.checked(path).unlink()
        for path, data in saved.items():
            self.checked(path).parent.mkdir(parents=True, exist_ok=True)
            self.checked(path).write_bytes(data)

    def apply(self, name, args):
        """Apply a recorded edit. Returns False when the recorded text is not in this workspace."""
        try:
            file = self.checked(args["path"])
            if name == "write_file":
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(args.get("content", ""))
                return True
            text = file.read_text()
            if args.get("old", "") not in text:
                return False
            file.write_text(text.replace(args["old"], args.get("new", ""), -1 if args.get("replace_all") else 1))
            return True
        except (OSError, KeyError, ValueError):
            return False


class FakeSession:
    """The workspace side of coder/server.py's WebSession, driven by a recorded event stream."""

    def __init__(self, workspace, replay, args, model="thinkingmachines/inkling-2-mini", token=None, hosted=False):
        self.token = token or secrets.token_urlsafe(32)
        self.ws, self.replay, self.args, self.model, self.hosted = workspace, replay, args, model, hosted
        self.cond = threading.Condition()
        self.mode, self.auto, self.trusted, self.transport = "agent", True, False, None
        self.replayed = self.ended = False
        self.reset()

    def reset(self):
        """A new conversation on the same files (POST /api/new), as in coder/server.py."""
        self.id = uuid4().hex
        self.events = []
        self.busy = self.cancelled = False
        self.prompt = self.response = None
        self.notes = []
        self.metrics = {"tokens": 0, "n_ctx": 65536, "tokens_per_second": None}
        self.ws.turns = {}

    def publish(self, kind, **data):
        event = {**data, "type": kind, "seq": len(self.events), "ts": time.time()}
        self.events.append(event)
        self.cond.notify_all()
        return event

    def info(self):
        return {"session_id": self.id, "workspace": self.ws.root.name, "busy": self.busy, "mode": self.mode,
                "auto": self.auto, "trusted": self.trusted, "hosted": self.hosted, "model": self.model, "gpu": "NVIDIA L4 (replay)",
                "quant": "UD-Q4_K_XL", **self.metrics, "transport": self.transport}

    def batch(self, since, timeout, session_id):
        with self.cond:
            if session_id != self.id:
                raise KeyError("Session has changed. Reload the page.")
            if not 0 <= since <= len(self.events):
                raise ValueError("Invalid event cursor.")
            self.cond.wait_for(lambda: since < len(self.events) or session_id != self.id, timeout)
            if session_id != self.id:
                raise KeyError("Session has changed. Reload the page.")
            return self.events[since:since + 512]

    def pause(self, seconds):
        """Sleep, waking early on Stop. Returns False when stopped."""
        with self.cond:
            self.cond.wait_for(lambda: self.cancelled, seconds / self.args.speed)
            return not self.cancelled

    def wait_reply(self):
        with self.cond:
            self.cond.wait_for(lambda: self.response is not None or self.cancelled)
            if self.cancelled:
                raise InterruptedError
            value, self.response = self.response, None
            return value

    def stream_text(self, text):
        for i in range(0, len(text), 28):
            if not self.pause(0.03):
                return False
            with self.cond:
                self.publish("text", text=text[i:i + 28])
        return True

    def run(self, message):
        with self.cond:
            turn = len(self.events)
            self.ws.turns[turn] = self.ws.snapshot()
            self.publish("user", text=message, checkpoint=uuid4().hex, turn=turn)
        result = {"status": "done", "text": "", "calls": 0, "malformed": 0}
        try:
            if self.replayed:
                self.pause(0.6)
                result["text"] = ("This fake server replays one recorded run per session. Start a new chat to see "
                                  "the replay again.")
            else:
                self.replayed = True
                result = self.play()
            if result["status"] == "done" and result.get("text") and not self.stream_text(result["text"]):
                raise InterruptedError
        except InterruptedError:
            result = {"status": "stopped", "text": "Stopped.", "calls": 0, "malformed": 0}
        with self.cond:
            self.busy = False
            self.prompt = self.response = None
            for note in self.notes:
                self.publish("steer_unused", text=note)
            self.notes = []
            self.publish("end", **result)

    def play(self):
        calls, end, touched = 0, None, []
        for event in self.replay:
            kind = event["type"]
            if kind == "end":
                end = event
                break
            if kind == "tool_call":
                calls += 1
                if calls == self.args.ask_after:
                    with self.cond:
                        self.prompt = self.publish("ask_user", question="Should I also add a short note to the README "
                                                                       "about the change? (Synthetic question from the fake server.)")
                    self.wait_reply()
                with self.cond:
                    for note in self.notes:
                        self.publish("steer_applied", text=note)
                    self.notes = []
            if not self.pause(DELAYS.get(kind, 0.1)):
                raise InterruptedError
            data = {k: v for k, v in event.items() if k not in {"type", "seq", "ts"}}
            with self.cond:
                if kind == "tool_call" and data.get("name") in {"edit", "write_file"}:
                    before = self.ws.snapshot()
                    self.ws.apply(data["name"], data.get("args", {}))
                    after = self.ws.snapshot()
                    touched = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
                if kind == "context":
                    self.metrics.update(tokens=data["tokens"], n_ctx=data["n_ctx"])
                if kind == "usage" and data.get("tokens_per_second") is not None:
                    self.metrics["tokens_per_second"] = data["tokens_per_second"]
                if kind == "tool_result" and data.get("name") in {"edit", "write_file", "run", "run_tests"}:
                    # As coder/server.py: the files this call changed, published before its result.
                    paths = touched if data.get("name") in {"edit", "write_file"} else []
                    self.publish("files_changed", call=data.get("id"), paths=paths)
                    touched = []
                self.publish(kind, **data)
        if end is None:
            return {"status": "done", "text": "The recorded run ended without a final message.", "calls": calls, "malformed": 0}
        return {k: v for k, v in end.items() if k not in {"type", "seq", "ts"}}

    def post(self, action, data):
        with self.cond:
            if action == "session":
                return self.info()
            if data.get("session_id") != self.id:
                raise KeyError("Session has changed. Reload the page.")
            if action == "send":
                message = str(data.get("message") or "").strip()
                if not message:
                    raise ValueError("Provide message.")
                if self.busy:
                    raise RuntimeError("A request is running.")
                self.busy, self.cancelled = True, False
                self.publish("preparing")
                threading.Thread(target=self.run, args=(message,), daemon=True).start()
            elif action == "stop":
                if self.busy:
                    self.cancelled = True
                    self.cond.notify_all()
            elif action == "transport":
                if data.get("transport") not in ("sse", "long-poll"):
                    raise ValueError("Unknown event transport.")
                self.transport = data["transport"]
            elif action == "steer":
                if not self.busy or self.cancelled:
                    raise RuntimeError("There is no active request.")
                text = str(data.get("text") or "").strip()
                if not text:
                    raise ValueError("Provide text.")
                self.notes.append(text)
                self.publish("steer_queued", text=text)
            elif action in {"approve", "answer"}:
                kind = "permission" if action == "approve" else "ask_user"
                if not self.prompt or self.cancelled or self.prompt["type"] != kind or self.prompt["seq"] != data.get("request"):
                    raise RuntimeError("This request is no longer waiting for a reply.")
                self.response = data.get("approved") if action == "approve" else str(data.get("text") or "").strip()
                if self.response in (None, ""):
                    raise ValueError("Provide a reply.")
                self.publish("resolved", request=self.prompt["seq"], value=self.response)
                self.prompt = None
            elif action in {"mode", "trust", "reject", "accept", "restore", "new"}:
                if self.busy:
                    raise RuntimeError("Stop the running request first.")
                if action == "new":
                    self.reset()
                    self.cond.notify_all()
                    return {"ok": True, "session_id": self.id}
                if action == "mode":
                    self.mode = data.get("mode", self.mode)
                    self.auto = data.get("auto", self.auto)
                elif action == "trust":
                    self.trusted = bool(data.get("trusted"))
                elif action == "restore":
                    self.ws.restore(data.get("turn"))
                else:
                    self.ws.resolve(str(data.get("path") or ""), data.get("version"), action == "reject")
                self.publish("settings" if action in {"trust", "mode"} else "files_changed", action=action)
            else:
                raise KeyError("Unknown API action.")
            return {"ok": True}

    def get(self, action, query):
        with self.cond:
            if action == "session":
                return self.info()
            if action == "health":
                return {"ok": True, "model": self.model}
            if query.get("session_id") != self.id:
                raise KeyError("Session has changed. Reload the page.")
            if action == "tree":
                changes = self.ws.changes()
                return {"files": sorted(set(self.ws.files()) | changes.keys()), "changes": changes, "truncated": False}
            if action == "diff":
                return self.ws.diff(query.get("path", ""))
            if action == "file":
                return {"path": query.get("path", ""), "text": self.ws.checked(query.get("path", "")).read_text(errors="replace")}
            if action == "checkpoints":
                return {"checkpoints": [{"turn": t, "id": str(t)} for t in self.ws.turns]}
            if action == "stats":
                return {**self.metrics, "transport": self.transport, "busy": self.busy}
            raise KeyError("Unknown API endpoint.")


def load_replay(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def make_workspace(source, zip_bytes, scratch):
    """Copy the workspace for a source and pick its replay. Returns (Workspace, replay events)."""
    if source.get("kind") == "blank":
        root = Path(tempfile.mkdtemp(prefix="lc-fake-", dir=scratch)) / "workspace"
        root.mkdir()
        return Workspace(root), blank_replay()
    slug = source.get("slug") if source.get("kind") == "gallery" else "invoicer"
    gallery = PRODUCT / "gallery" / slug
    if not gallery.is_dir():
        slug, gallery = "invoicer", PRODUCT / "gallery" / "invoicer"
    name = slug
    if source.get("kind") == "github":
        name = re.sub(r"\.git$", "", source["url"].rstrip("/").rsplit("/", 1)[-1])
    root = Path(tempfile.mkdtemp(prefix="lc-fake-", dir=scratch)) / ("project" if zip_bytes else name)
    if zip_bytes:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            archive.extractall(root)
        children = [c for c in root.iterdir() if c.name != "__MACOSX"]
        if len(children) == 1 and children[0].is_dir():
            root = children[0]
    else:
        shutil.copytree(gallery, root, ignore=shutil.ignore_patterns(*SKIP))
    return Workspace(root), load_replay(PRODUCT / "hosted" / "measure-logs" / slug / "run-1.jsonl")


class Broker:
    """The hosted broker's session lifecycle with a simulated cold start."""

    def __init__(self, args, scratch, static):
        self.args, self.scratch, self.static = args, scratch, static
        self.sessions, self.lock = {}, threading.Lock()
        # Earlier measured cold starts behind eta_seconds. --measured N pretends N were measured already.
        self.history = [{"kind": "any", **simulated_offsets(args.warmup)} for _ in range(args.measured)]

    def start(self, body):
        code, source = str(body.get("code", "")).strip(), body.get("source") or {"kind": "starter"}
        kind = source.get("kind", "starter")
        model = str(body.get("model") or "inkling-2-mini")
        if kind not in {"starter", "blank", "gallery", "github", "zip"}:
            raise ValueError("Unknown workspace source.")
        if model not in MODELS:
            raise ValueError("This model is not available.")
        if kind == "github" and not GITHUB.match(str(source.get("url", "")).strip()):
            raise ValueError("Only public https://github.com/<owner>/<repository> addresses are accepted.")
        if not code or code.upper() == "BAD":
            raise PermissionError("The invite code is not valid.")
        if code.upper() == "BUSY":
            raise ConnectionError("All demonstration GPUs are in use. Retry in a few minutes.")
        key = secrets.token_urlsafe(24)
        with self.lock:
            self.sessions[key] = {"created": time.time(), "source": source, "model": model, "code": code,
                                  "zip": None, "session": None, "server": None, "ended": False}
        return {"session": key}

    def status(self, key):
        record = self.sessions.get(key)
        if not record:
            raise KeyError("Unknown session.")
        elapsed = time.time() - record["created"]
        if record["ended"] or elapsed > self.args.session_minutes * 60:
            self.end(key)
            return {"state": "ended"}
        warmup = self.args.warmup
        remaining = max(0, int(self.args.session_minutes * 60 - elapsed))
        if record["code"].upper() == "FAIL" and elapsed > warmup * 0.4:
            return {"state": "failed: model not ready after 5 minutes"}
        kind = record["source"].get("kind", "starter")
        if elapsed < warmup:
            stage = next(name for edge, name in STAGES if elapsed < edge * warmup)
            offsets = {k: v for k, v in simulated_offsets(warmup).items() if v <= elapsed and k != "ready"}
            return {"state": stage, "remaining_seconds": remaining,
                    "eta_seconds": eta_seconds(self.history, kind, stage, offsets, elapsed)}
        with self.lock:
            if record["session"] is None:
                if kind == "zip" and record["zip"] is None:
                    return {"state": "failed: No archive was received."}
                workspace, replay = make_workspace(record["source"], record["zip"], self.scratch)
                record["session"] = FakeSession(workspace, replay, self.args, hosted=True)
                record["server"] = serve(record["session"], self.static, self.args)  # the Sandbox's own origin
                self.history = (self.history + [{"kind": kind, **simulated_offsets(warmup)}])[-20:]
        token, port = record["session"].token, record["server"].server_port
        return {"state": "ready", "remaining_seconds": remaining,
                "url": f"http://127.0.0.1:{port}/?token={token}#access={token}"}

    def upload(self, key, body, content_type):
        record = self.sessions.get(key)
        if not record or record["ended"]:
            raise KeyError("Unknown session.")
        if record["source"].get("kind") != "zip" or record["zip"] is not None:
            raise RuntimeError("This session does not accept an archive.")
        boundary = re.search(r"boundary=([^;]+)", content_type or "")
        if not boundary:
            raise ValueError("Expected a multipart upload.")
        for part in body.split(b"--" + boundary[1].strip('"').encode()):
            head, _, data = part.partition(b"\r\n\r\n")
            if b'name="archive"' in head:
                data = data[:-2] if data.endswith(b"\r\n") else data
                try:
                    zipfile.ZipFile(io.BytesIO(data)).testzip()
                except zipfile.BadZipFile:
                    record["ended"] = True
                    raise ValueError("The upload is not a valid zip archive.")
                record["zip"] = data
                return {"received_bytes": len(data)}
        raise ValueError("No archive in the upload.")

    def end(self, key):
        record = self.sessions.get(key)
        if not record:
            raise KeyError("Unknown session.")
        record["ended"] = True
        if record["session"]:
            record["session"].ended = True  # its port answers 401 from now on, as a terminated Sandbox would not answer
        return {"state": "ended"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_bytes(self, data, content_type, status=200, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for name, value in extra:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def json(self, data, status=200):
        self.send_bytes(json.dumps(data).encode(), "application/json", status)

    def session(self):
        token = self.headers.get("X-Local-Coder-Token", "")
        if not token:
            for pair in (self.headers.get("Cookie") or "").split(";"):
                name, _, value = pair.strip().partition("=")
                if name == f"local_coder_fake_{self.server.server_port}":
                    token = value
        local = self.server.local
        if not local or local.ended:
            return None
        return local if token and secrets.compare_digest(local.token, token) else None

    def body(self):
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def dispatch(self, method):
        try:
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            path = url.path
            if path == "/" and method == "GET" and "token" in query:  # sign-in link, as in coder/server.py
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", f"local_coder_fake_{self.server.server_port}={query['token']}; Path=/api/; HttpOnly; SameSite=Strict")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            if path.startswith("/broker/api/"):
                if self.server.local:
                    raise KeyError("No broker in local mode.")
                return self.broker(method, path[len("/broker/api/"):], query)
            if path.startswith("/api/"):
                if not self.server.local:
                    raise KeyError("The start page has no workspace API; each session has its own origin.")
                return self.workspace(method, path[5:], query)
            if method != "GET":
                raise KeyError("Unknown endpoint.")
            root = self.server.static
            asset = (root / unquote(path).lstrip("/")).resolve()
            if asset.is_dir():
                asset = asset / "index.html"
            if not asset.is_relative_to(root) or not asset.is_file():
                raise KeyError("Asset not found.")
            self.send_bytes(asset.read_bytes(), mimetypes.guess_type(asset)[0] or "application/octet-stream")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except PermissionError as exc:
            self.json({"detail": str(exc), "error": str(exc)}, 403)
        except ConnectionError as exc:
            self.json({"detail": str(exc), "error": str(exc)}, 503)
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            status = 404 if isinstance(exc, (KeyError, FileNotFoundError)) else 409 if isinstance(exc, RuntimeError) else 400
            message = exc.args[0] if exc.args else type(exc).__name__
            self.json({"detail": message, "error": message}, status)

    def broker(self, method, action, query):
        broker = self.server.broker
        if action == "health" and method == "GET":
            return self.json({"paused": False, "session_minutes": self.args.session_minutes,
                              "models": [{"id": key, "name": name} for key, name in MODELS.items()]})
        if action == "status" and method == "GET":
            return self.json(broker.status(query.get("session", "")))
        if method != "POST":
            raise KeyError("Unknown endpoint.")
        if action == "upload":
            return self.json(broker.upload(query.get("session", ""), self.body(), self.headers.get("Content-Type")))
        data = json.loads(self.body() or b"{}")
        if action == "start":
            return self.json(broker.start(data))
        if action == "end":
            return self.json(broker.end(str(data.get("session", ""))))
        raise KeyError("Unknown endpoint.")

    @property
    def args(self):
        return self.server.args

    def workspace(self, method, action, query):
        session = self.session()
        if session is None:
            return self.json({"error": "Open the private link printed by Local Coder."}, 401)
        if method == "GET" and action == "download":
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for rel in session.ws.files():
                    archive.write(session.ws.root / rel, f"{session.ws.root.name}/{rel}")
            name = re.sub(r"[^A-Za-z0-9._-]", "_", session.ws.root.name)
            return self.send_bytes(buffer.getvalue(), "application/zip",
                                   extra=[("Content-Disposition", f'attachment; filename="{name}.zip"')])
        if method == "POST":
            data = json.loads(self.body() or b"{}")
            return self.json(session.post(action, data))
        if action == "events":
            return self.json({"events": session.batch(int(query.get("since", "0")), 15, query.get("session_id"))})
        return self.json(session.get(action, query))

    do_GET = lambda self: self.dispatch("GET")  # noqa: E731
    do_POST = lambda self: self.dispatch("POST")  # noqa: E731


def serve(session, static, args, port=0):
    """One workspace origin: the static export and the workspace API of one session (a Sandbox, or --local)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.static, server.args, server.local, server.broker = static, args, session, None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--static", type=Path, default=WEB / "out", help="web export to serve (default web/out)")
    parser.add_argument("--local", action="store_true", help="one workspace and no broker, like `local-coder serve`")
    parser.add_argument("--warmup", type=float, default=12, help="simulated cold start in seconds")
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier")
    parser.add_argument("--ask-after", type=int, default=4, help="ask a synthetic question before this tool call (0: never)")
    parser.add_argument("--session-minutes", type=int, default=20)
    parser.add_argument("--measured", type=int, default=1,
                        help="earlier cold starts the broker has measured at start (0: the first session has no estimate)")
    args = parser.parse_args()
    static = args.static.resolve()
    if not (static / "index.html").is_file():
        raise SystemExit(f"No index.html in {static}. Build web/ first (npm run build).")
    scratch = Path(tempfile.mkdtemp(prefix="lc-fake-server-"))
    try:
        if args.local:
            workspace, replay = make_workspace({"kind": "starter"}, None, scratch)
            session = FakeSession(workspace, replay, args)
            server = serve(session, static, args, args.port)
            print(f"Fake Local Coder (local mode) at http://127.0.0.1:{server.server_port}/?token={session.token}", flush=True)
        else:
            server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
            server.daemon_threads = True
            server.static, server.args, server.local = static, args, None
            server.broker = Broker(args, scratch, static)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"Fake Local Coder (hosted mode) at http://127.0.0.1:{server.server_port}/", flush=True)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
