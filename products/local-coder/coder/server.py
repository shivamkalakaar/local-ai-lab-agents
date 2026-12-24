"""Loopback web server for one workspace. All browser tabs share the active session."""

import io
import json
import mimetypes
import os
import re
import secrets
import threading
import time
import zipfile
from functools import partialmethod
from itertools import islice
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from .llm import Client
from .loop import Session
from .review import Review
from .tools.files import load_text
from .tools.shell import detect_tests
from .workspace import checked_path, workspace_files


def required_text(data, key):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Provide {key}.")
    return value.strip()


def boolean(data, key):
    value = data.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false.")
    return value


class WebSession:
    def __init__(self, model, workspace, state_dir, *, gpu=None, quant=None, **options):
        self.cond = threading.Condition()
        self.transport = None
        self.hosted = False  # create_server sets it for a hosted demo (a public tunnel host)
        self.hardware = {"model": model.model, "gpu": gpu, "quant": quant}
        self.setup = (model, workspace, state_dir, options)
        self.agent = self.review = None
        self.reset()

    def reset(self):
        """Start a conversation: a fresh agent and event log on the same workspace files. Unreviewed changes stay
        in the review panel. A new session id makes open pages reconnect and show the new conversation."""
        model, workspace, state_dir, options = self.setup
        old_agent, old_review = self.agent, self.review
        if old_agent is not None:
            options = {**options, "mode": old_agent.mode, "auto": old_agent.auto}
        self.id = uuid4().hex
        self.events = []
        self.pieces = []
        self.piece_kind = None
        self.piece_size = 0
        self.flush_at = 0.0
        self.busy = self.cancelled = False
        self.prompt = self.response = None
        self.notes = []
        self.metrics = {"tokens": 0, "n_ctx": model.n_ctx, "tokens_per_second": None}
        self.agent = Session(model, workspace, state_dir, emit=self.on_event, approve=self.wait_reply,
                             ask=self.wait_reply, **options)
        self.review = Review(self.agent.checkpoints)
        if old_review is not None:
            self.review.pending, self.review.current = old_review.pending.copy(), old_review.current

    def _append(self, kind, data):
        event = {**data, "type": kind, "seq": len(self.events), "ts": time.time()}
        self.events.append(event)
        self.cond.notify_all()
        return event

    def _flush(self):
        if self.pieces:
            self._append(self.piece_kind, {"text": "".join(self.pieces)})
            self.pieces.clear()
            self.piece_size = 0

    def publish(self, kind, **data):
        # Only unpublished pieces may change. A cursor always refers to an immutable event.
        with self.cond:
            if kind not in {"text", "thinking"}:
                self._flush()
                return self._append(kind, data)
            now = time.monotonic()
            if kind != self.piece_kind or now >= self.flush_at:
                self._flush()
            if not self.pieces:
                self.piece_kind = kind
                self.flush_at = now + 0.15
                self.cond.notify_all()
            self.pieces.append(data["text"])
            self.piece_size += len(data["text"])
            if self.piece_size >= 2048:
                self._flush()

    def info(self):
        return {"session_id": self.id, "workspace": self.agent.root.name, "busy": self.busy,
                "mode": self.agent.mode, "auto": self.agent.auto, "trusted": self.agent.memory.trusted(self.agent.root),
                "hosted": self.hosted, **self.hardware, **self.metrics, "transport": self.transport}

    def batch(self, since, timeout, session_id=None):
        with self.cond:
            if session_id is not None and session_id != self.id:
                raise KeyError("Session has changed. Reload the page.")
            if not 0 <= since <= len(self.events):
                raise ValueError("Invalid event cursor.")
            deadline = time.monotonic() + timeout
            while since == len(self.events):
                now = time.monotonic()
                if self.pieces and now >= self.flush_at:
                    self._flush()
                    break
                if now >= deadline:
                    break
                wake = min(deadline, self.flush_at) if self.pieces else deadline
                self.cond.wait(wake - now)
                if session_id is not None and session_id != self.id:
                    raise KeyError("Session has changed. Reload the page.")
            return self.events[since:since + 512]

    def on_event(self, event):
        scan = None
        if event["type"] == "tool_result" and event["name"] in {"edit", "write_file", "run", "run_tests"}:
            scan = self.review.scan()
        with self.cond:
            data = dict(event)
            kind = data.pop("type")
            if kind in {"permission", "ask_user"}:
                self.prompt = self.publish(kind, **data)
                return
            if kind == "end":
                # Publish completion after the worker releases the workspace lock.
                return
            if scan is not None:
                # The files this call changed, so the chat can list edits made by shell commands (they have no diff
                # event); the review panel shows their diffs.
                before = self.review.current
                paths = sorted(p for p in before.keys() | scan.keys() if before.get(p) != scan.get(p))
                self.review.refresh(scan)
                self.publish("files_changed", call=data.get("id"), paths=paths)
            if kind == "tool_call" and data["name"] == "run_tests":
                data["command"] = self.agent.shell.test_cmd or detect_tests(self.agent.root)
            if kind == "context":
                self.metrics.update(tokens=data["tokens"], n_ctx=data["n_ctx"])
            if kind == "usage":
                speed = data.get("tokens_per_second")
                if speed is not None:
                    self.metrics["tokens_per_second"] = speed
                if self.agent.model.hosted:
                    self.metrics["cost"] = float(self.agent.model.spent)
            self.publish(kind, **data)

    def wait_reply(self, _):
        with self.cond:
            self.cond.wait_for(lambda: self.response is not None or self.cancelled)
            if self.cancelled:
                raise InterruptedError("Stopped.")
            value, self.response = self.response, None
            return value

    def take_notes(self):
        with self.cond:
            notes, self.notes = self.notes, []
            for note in notes:
                self.publish("steer_applied", text=note)
            return notes

    def run(self, message):
        def started():
            snapshot = self.review.store.snapshot()
            entries = self.review.entries(snapshot)
            with self.cond:
                if self.cancelled:
                    self.agent.stop.set()
                turn = len(self.events)
                checkpoint = self.review.begin(turn, snapshot, entries)
                self.publish("user", text=message, checkpoint=checkpoint, turn=turn)

        try:
            outcome = self.agent.send(message, on_start=started, steering=self.take_notes)
            result = vars(outcome)
        except Exception as exc:
            result = {"status": "error", "text": str(exc) or type(exc).__name__}
        try:
            current = self.review.scan()
            with self.cond:
                self.review.refresh(current)
        except Exception as exc:
            result = {"status": "error", "text": f"Could not refresh the file review: {exc}"}
        with self.cond:
            self.review.start = None
            self.busy = False
            self.prompt = self.response = None
            for note in self.notes:
                self.publish("steer_unused", text=note)
            self.notes = []
            self.publish("end", **result)

    def post(self, action, data):
        with self.cond:
            if action == "session":
                return self.info()
            if data.get("session_id") != self.id:
                raise KeyError("Session has changed. Reload the page.")
            if action == "send":
                message = required_text(data, "message")
                if self.busy:
                    raise RuntimeError("A request is running.")
                self.busy, self.cancelled = True, False
                self.publish("preparing")
                threading.Thread(target=self.run, args=(message,), daemon=True).start()
            elif action == "stop":
                if self.busy:
                    self.cancelled = True
                    self.agent.stop.set()
                    self.cond.notify_all()
            elif action == "transport":
                value = data.get("transport")
                if value not in ("sse", "long-poll"):
                    raise ValueError("Unknown event transport.")
                self.transport = value
            elif action == "steer":
                if not self.busy or self.cancelled:
                    raise RuntimeError("There is no active request.")
                text = required_text(data, "text")
                self.notes.append(text)
                self.publish("steer_queued", text=text)
            elif action in {"approve", "answer"}:
                kind = "permission" if action == "approve" else "ask_user"
                if (not self.prompt or self.cancelled or self.prompt["type"] != kind
                        or self.prompt["seq"] != data.get("request")):
                    raise RuntimeError("This request is no longer waiting for a reply.")
                self.response = boolean(data, "approved") if action == "approve" else required_text(data, "text")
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
                    mode = data.get("mode", self.agent.mode)
                    if mode not in ("agent", "plan"):
                        raise ValueError("Choose agent or plan.")
                    auto = boolean(data, "auto") if "auto" in data else self.agent.auto
                    self.agent.mode, self.agent.auto = mode, auto
                elif action == "trust":
                    self.agent.trust(boolean(data, "trusted"))
                elif action == "restore":
                    self.review.restore(data.get("turn"))
                    self.agent.verified = self.agent.tests_ok = None
                else:
                    version = data.get("version")
                    if not isinstance(version, list) or len(version) != 2:
                        raise ValueError("Open the diff before reviewing it.")
                    self.review.resolve(required_text(data, "path"), version, action == "reject")
                    if action == "reject":
                        self.agent.verified = self.agent.tests_ok = None
                self.publish("settings" if action in {"trust", "mode"} else "files_changed", action=action)
            else:
                raise KeyError("Unknown API action.")
            return {"ok": True}

    def get(self, action, query):
        if action == "tree" and query.get("session_id") == self.id:
            root = self.agent.root
            paths = {str(p.relative_to(root)) for p in islice(workspace_files(root), TREE_LIMIT + 1)}
            with self.cond:
                changes = self.review.changes()
            files = sorted(paths | changes.keys())
            return {"files": files[:TREE_LIMIT], "changes": changes, "truncated": len(paths) > TREE_LIMIT}
        with self.cond:
            if action == "session":
                return self.info()
            if action == "health":
                return {"ok": True, **self.hardware}
            if query.get("session_id") != self.id:
                raise KeyError("Session has changed. Reload the page.")
            if action == "diff":
                return self.review.diff(required_text(query, "path"))
            if action == "file":
                path = required_text(query, "path")
                file = checked_path(self.agent.root, path)
                return {"path": path, "text": load_text(file)[0]}
            if action == "checkpoints":
                return {"checkpoints": [{"turn": t, "id": s[0]} for t, s in self.review.turns.items()]}
            if action == "stats":
                checks = {
                    "edit": any(e["type"] == "diff" for e in self.events),
                    "reject": any(e.get("action") == "reject" for e in self.events),
                    "restore": any(e.get("action") == "restore" for e in self.events),
                    "approve": any(e["type"] == "resolved" and e.get("value") is True for e in self.events),
                    "stop": any(e["type"] == "end" and e["status"] == "stopped" for e in self.events),
                }
                return {**self.metrics, "transport": self.transport, "busy": self.busy, "checks": checks}
            raise KeyError("Unknown API endpoint.")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def host(self):
        values = self.headers.get_all("Host", [])
        if len(values) != 1:
            return None
        match = re.fullmatch(r"([a-zA-Z0-9.-]+)(?::([0-9]{1,5}))?", values[0])
        if not match or (match[2] and not 0 < int(match[2]) <= 65535):
            return None
        return match[1].lower()

    def known_host(self, host):
        """localhost, the Colab proxy host the notebook registered and, once one is registered, the runtime's own
        name. Colab's proxy forwards each request with Host set to the runtime's internal name
        (<runtime>.<zone>.c.<project>.internal:<port>), not the public proxy host. Public DNS never serves the
        reserved .internal names, so a DNS-rebinding page cannot send one."""
        if self.server.public_host is not None:  # hosted demo: only loopback and the one public tunnel host
            return host in {"127.0.0.1", "localhost", self.server.public_host}
        proxy = self.server.proxy_host
        return host in {"127.0.0.1", "localhost"} or (proxy is not None and (host == proxy or host.endswith(".internal")))

    def authorized(self):
        header = self.headers.get("X-Local-Coder-Token", "")
        if self.server.matches(header):
            return True
        # Read only our cookie. Proxy cookies may contain unquoted spaces or JSON.
        for field in reversed(self.headers.get_all("Cookie", [])):
            for pair in reversed(field.split(";")):
                name, _, value = pair.strip().partition("=")
                if name.strip() == self.server.cookie_name:
                    value = value.strip()
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    return self.server.matches(value)
        return False

    def deny(self, status, message):
        self.close_connection = True
        self.send_bytes(json.dumps({"error": message}).encode(), "application/json", status)

    def login(self, token, query):
        if not self.server.matches(token):
            return self.deny(401, "Open the private link printed by Local Coder.")
        self.send_response(303)
        self.send_header("Location", "/?transport=sse" if query.get("transport") == ["sse"] else "/")
        cookie = f"{self.server.cookie_name}={token}; Path=/api/; HttpOnly; SameSite=Strict"
        if self.host() not in {"127.0.0.1", "localhost"}:  # dispatch admitted it, so it came through the HTTPS proxy
            cookie += "; Secure"
        self.send_header("Set-Cookie", cookie)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def download(self):
        """The workspace as a zip: the files the tree shows (no Git data, secrets, environments or build outputs)."""
        root = self.server.session.agent.root
        buffer, total = io.BytesIO(), 0
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in workspace_files(root):
                if path.is_symlink():
                    continue
                total += path.stat().st_size
                if total > DOWNLOAD_LIMIT:
                    raise ValueError("The project is too large to download from the workspace.")
                archive.write(path, f"{root.name}/{path.relative_to(root)}")
        data = buffer.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f'attachment; filename="{re.sub(r"[^A-Za-z0-9._-]", "_", root.name)}.zip"')
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def stream(self, since):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.write(b": connected\n\n")
        self.wfile.flush()
        session = self.server.session
        sid = session.id
        while True:
            try:
                events = session.batch(since, 15, session_id=sid)
            except KeyError:  # a new conversation started; the page reconnects and reads the new session
                self.close_connection = True
                return
            for event in events:
                self.wfile.write(f"id: {event['seq']}\ndata: {json.dumps(event)}\n\n".encode())
            if not events:
                self.wfile.write(b": ping\nevent: heartbeat\ndata: {}\n\n")
            self.wfile.flush()
            since += len(events)

    def dispatch(self, method):
        session = self.server.session
        try:
            host = self.host()
            if not host or not self.known_host(host):
                return self.deny(403, "Unrecognized host.")
            url = urlsplit(self.path)
            if url.path == "/" and method == "GET":
                query = parse_qs(url.query, keep_blank_values=True)
                if "token" in query:
                    return self.login(query["token"][0], query)
            if url.path.startswith("/api/") and not self.authorized():
                return self.deny(401, "Open the private link printed by Local Coder.")
            if not url.path.startswith("/api/"):
                if method != "GET":
                    raise KeyError("Unknown endpoint.")
                root = self.server.static
                asset = (root / unquote(url.path).lstrip("/")).resolve()
                if asset.is_dir():
                    asset = asset / "index.html"
                if not asset.is_relative_to(root) or not asset.is_file():
                    raise KeyError("Asset not found.")
                return self.send_bytes(asset.read_bytes(), mimetypes.guess_type(asset)[0] or "application/octet-stream")
            action = url.path[5:]
            if method == "GET" and action == "download":
                return self.download()
            if method == "POST":
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Use an application/json request.")
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 256 * 1024:
                    self.close_connection = True
                    raise ValueError("Invalid request size.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object.")
                if action == "colab-host":
                    if self.server.public_host is not None:
                        return self.deny(403, "The public host is fixed at startup.")
                    if host not in {"localhost", "127.0.0.1"} or not self.server.matches(self.headers.get("X-Local-Coder-Token", "")):
                        return self.deny(403, "Configure the proxy from the notebook kernel.")
                    proxy = urlsplit(required_text(data, "origin"))
                    if (proxy.scheme != "https" or not re.fullmatch(r"[a-z0-9.-]+", proxy.netloc)
                            or proxy.path not in {"", "/"} or proxy.query or proxy.fragment):
                        raise ValueError("Expected an HTTPS proxy origin.")
                    with session.cond:
                        if self.server.proxy_host not in {None, proxy.hostname}:
                            raise ValueError("The proxy host is already set.")
                        self.server.proxy_host = proxy.hostname
                    result = {"ok": True}
                else:
                    result = session.post(action, data)
            else:
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                if action == "events":
                    if query.get("session_id") != session.id:
                        raise KeyError("Session has changed. Reload the page.")
                    since = int(query.get("since", "0"))
                    if since < 0 or since > len(session.events):
                        raise ValueError("Invalid event cursor.")
                    if query.get("transport") == "sse":
                        return self.stream(since)
                    result = {"events": session.batch(since, 15, session_id=query["session_id"])}
                else:
                    result = session.get(action, query)
            self.send_bytes(json.dumps(result).encode(), "application/json")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            status = 404 if isinstance(exc, (KeyError, FileNotFoundError)) else 409 if isinstance(exc, RuntimeError) else 400
            self.send_bytes(json.dumps({"error": str(exc)}).encode(), "application/json", status)

    do_GET = partialmethod(dispatch, "GET")
    do_POST = partialmethod(dispatch, "POST")


class LocalServer(ThreadingHTTPServer):
    def __init__(self, address, handler, token=None, public_host=None):
        super().__init__(address, handler)
        self.token = token or secrets.token_urlsafe(32)
        self.cookie_name = f"local_coder_{self.server_port}"
        self.proxy_host = None
        self.public_host = public_host

    def matches(self, value):
        return secrets.compare_digest(value.encode(), self.token.encode())


LOOPBACK = {"127.0.0.1", "localhost", "::1"}
TREE_LIMIT = 3000
DOWNLOAD_LIMIT = 100 * 2**20
PUBLIC_HOST = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+")


def create_server(session, port=0, static=None, host="127.0.0.1", public_host=None, token=None):
    """Bind to loopback by default. A hosted demo binds a wider address only together with the one public host
    its HTTPS tunnel uses, and may supply the access token so the launcher that created it knows the link."""
    if public_host is not None:
        public_host = public_host.lower()
        # "localhost": bind wider but accept only loopback Host names, for a browser behind an SSH port forward.
        if public_host != "localhost" and not PUBLIC_HOST.fullmatch(public_host):
            raise ValueError("--public-host must be a DNS name such as abc.example.com, or localhost.")
    if host not in LOOPBACK and public_host is None:
        raise ValueError("Binding beyond loopback requires --public-host.")
    if token is not None and len(token) < 32:
        raise ValueError("LOCAL_CODER_TOKEN must be at least 32 characters.")
    if static is None:
        package = Path(__file__).resolve().parent
        static = package / "static"
        if not static.is_dir():
            static = package.parent / "web/out"
    static = Path(static).resolve()
    if not (static / "index.html").is_file():
        raise ValueError("The web export is missing. Build web/ or install the packaged wheel.")
    server = LocalServer((host, port), Handler, token=token, public_host=public_host)
    server.session, server.static = session, static
    session.hosted = public_host not in (None, "localhost")  # localhost: the user's own SSH port forward
    return server


def serve(args):
    if args.scripted:
        from .web_demo import DemoModel
        model = DemoModel()
    else:
        model = Client(args.base_url, model=args.model, profile=getattr(args, "profile", None),
                       provider=os.getenv("LOCAL_CODER_PROVIDER"), api_key=os.getenv("OPENROUTER_API_KEY"),
                       dollar_cap=args.dollar_cap)
    session = WebSession(model, args.workspace, args.state_dir, gpu=args.gpu, quant=args.quant,
                         auto=args.auto, test_cmd=args.test_command, harness=getattr(args, "harness", None))
    supplied = os.getenv("LOCAL_CODER_TOKEN") or None
    with create_server(session, args.port, host=args.host, public_host=args.public_host, token=supplied) as server:
        if supplied:  # the launcher already holds the link; keep the token out of logs
            print(f"Local Coder ready on port {server.server_port} (token from LOCAL_CODER_TOKEN)", flush=True)
        else:
            print(f"Local Coder ready at http://127.0.0.1:{server.server_port}/?token={server.token}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
