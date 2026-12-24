"""Exercise the same local HTTP API and Session that the exported UI uses."""

from contextlib import contextmanager
import threading
import time

import httpx
import pytest

from coder.server import WebSession, create_server
from conftest import Script, batch, call, final


@pytest.fixture
def browser(tmp_path):
    @contextmanager
    def start(*replies, initial=None, **settings):
        workspace = tmp_path / "project"
        workspace.mkdir()
        for path, content in (initial or {}).items():
            (workspace / path).write_text(content)
        static = tmp_path / "www"
        static.mkdir()
        (static / "index.html").write_text("Local Coder export")
        model = Script(replies)
        model.model = "script"
        session = WebSession(model, workspace, tmp_path / "state", **settings)
        server = create_server(session, 0, static)
        server.poll_interval = 0.05
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False, timeout=8) as client:
                yield Browser(client, server), workspace, model
        finally:
            session.agent.stop.set()
            with session.cond:
                session.cancelled = True
                session.cond.notify_all()
            server.shutdown()
            server.server_close()
            thread.join()
    return start


class Browser:
    def __init__(self, client, server):
        self.client = client
        self.server = server
        login = client.get("/", params={"token": server.token})
        assert login.status_code == 303 and login.headers["Location"] == "/"
        assert "HttpOnly" in login.headers["Set-Cookie"] and "SameSite=Strict" in login.headers["Set-Cookie"]
        self.sid = client.post("/api/session", json={}).raise_for_status().json()["session_id"]
        self.events = []

    def post(self, action, **data):
        return self.client.post("/api/" + action, json={"session_id": self.sid, **data})

    def get(self, action, **data):
        return self.client.get("/api/" + action, params={"session_id": self.sid, **data}).raise_for_status().json()

    def until(self, kind, start=0):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            for event in self.events[start:]:
                if event["type"] == kind:
                    return event
            batch = self.get("events", since=len(self.events))["events"]
            assert [e["seq"] for e in batch] == list(range(len(self.events), len(self.events) + len(batch)))
            self.events.extend(batch)
        pytest.fail(f"Missing {kind}")


def test_poll_resume_gate_steer_and_stop(browser):
    with browser(batch(call("run", {"cmd": "python -V"})), final("Handled the note."),
                 batch(call("ask_user", {"question": "Continue?"}))) as (ui, root, script):
        ui.post("send", message="Check Python").raise_for_status()
        request = ui.until("permission")
        assert ui.post("send", message="second").status_code == 409
        assert ui.post("approve", request=request["seq"] + 1, approved=True).status_code == 409
        ui.post("steer", text="Report only the version.").raise_for_status()
        ui.post("approve", request=request["seq"], approved=True).raise_for_status()
        assert ui.until("end")["status"] == "done"
        assert any(m.get("content") == "Report only the version." for m in script.requests[1][0])
        resume = ui.get("events", since=request["seq"] + 1)["events"]
        assert resume[0]["seq"] == request["seq"] + 1
        assert next(e for e in resume if e["type"] == "tool_result")["status"] == "ok"
        start = len(ui.events)
        ui.post("send", message="Ask me").raise_for_status()
        ui.until("ask_user", start)
        ui.post("stop").raise_for_status()
        assert ui.until("end", start)["status"] == "stopped"
        assert ui.get("session")["busy"] is False


def test_per_file_accept_reject_and_earlier_restore(browser):
    with browser(batch(call("read_file", {"path": "a.py"}), call("edit", {"path": "a.py", "old":"x = 1", "new":"x = 2"}),
                       call("write_file", {"path":"b.py", "content":"y = 1\n"})), final(), final(),
                 batch(call("read_file", {"path":"a.py"}), call("edit", {"path":"a.py","old":"x = 2","new":"x = 3"})),
                 final(), final(), initial={"a.py":"x = 1\n"}) as (ui, root, _):
        ui.post("send", message="Edit two files").raise_for_status()
        turn = ui.until("user")["turn"]
        ui.until("end")
        assert ui.get("tree")["changes"] == {"a.py":"M","b.py":"A"}
        diff = ui.get("diff", path="a.py")
        assert (diff["original"], diff["modified"]) == ("x = 1\n","x = 2\n")
        ui.post("accept", path="a.py", version=diff["version"]).raise_for_status()
        added = ui.get("diff", path="b.py")
        ui.post("reject", path="b.py", version=added["version"]).raise_for_status()
        assert not (root / "b.py").exists()
        assert ui.get("file", path="a.py")["text"] == "x = 2\n"
        start = len(ui.events)
        ui.post("send", message="Edit again").raise_for_status()
        ui.until("end", start)
        next_diff = ui.get("diff", path="a.py")
        assert next_diff["original"] == "x = 2\n"
        (root / "a.py").write_text("x = 4\n")
        assert ui.post("reject", path="a.py", version=next_diff["version"]).status_code == 409
        assert (root / "a.py").read_text() == "x = 4\n"
        ui.post("restore", turn=turn).raise_for_status()
        assert (root / "a.py").read_text() == "x = 1\n"
        assert ui.get("tree")["changes"] == {}
        assert len(ui.get("checkpoints")["checkpoints"]) == 2


def test_static_sse_answer_mode_trust_and_paths(browser):
    with browser(batch(call("ask_user", {"question":"Which file?"})), final("OK")) as (ui, root, model):
        assert ui.client.get("/").text == "Local Coder export"
        assert ui.get("health")["ok"]
        ui.post("mode", mode="plan", auto=True).raise_for_status()
        ui.post("trust", trusted=True).raise_for_status()
        ui.post("send", message="Make a plan").raise_for_status()
        prompt = ui.until("ask_user")
        ui.post("answer", request=prompt["seq"], text="a.py").raise_for_status()
        assert ui.until("end")["status"] == "done"
        assert "edit" not in {t["function"]["name"] for t in model.requests[0][1]}
        assert ui.get("session")["trusted"]
        (root / ".env").write_text("private test fixture")
        assert ".env" not in ui.get("tree")["files"]
        for path in ["../www/index.html",".env"]:
            assert ui.client.get("/api/file", params={"session_id":ui.sid,"path":path}).status_code == 400
        with ui.client.stream("GET", "/api/events", params={"session_id":ui.sid,"since":prompt["seq"],"transport":"sse"}) as sse:
            assert sse.headers["X-Accel-Buffering"] == "no" and "content-encoding" not in sse.headers
            lines = sse.iter_lines()
            assert next(line for line in lines if line.startswith("id:")) == f"id: {prompt['seq']}"
            assert '"type": "ask_user"' in next(lines)
        assert ui.get("stats")["transport"] is None
        ui.post("transport", transport="long-poll").raise_for_status()
        assert ui.get("stats")["transport"] == "long-poll"


def test_access_control_and_colab_session(browser):
    with browser() as (ui, root, _):
        client = ui.client
        client.cookies.clear()
        for action in ("session", "health", "tree", "events", "stats"):
            assert client.get("/api/" + action).status_code == 401
        assert ui.post("mode", auto=True).status_code == 401
        assert client.get("/", params={"token":"incorrect"}).status_code == 401
        key = {"X-Local-Coder-Token": ui.server.token}
        proxy = "example.proxy.invalid"
        # Colab's proxy forwards with the runtime's internal name as Host (seen live on a T4, 2026-12-09).
        internal = "gpu-t4-s-abc123.us-west1-b.c.codatalab-user-runtimes.internal:8007"
        assert client.get("/api/health", headers={**key, "Host":proxy}).status_code == 403
        assert client.get("/api/health", headers={**key, "Host":internal}).status_code == 403
        register = client.post("/api/colab-host", headers=key, json={"origin":"https://" + proxy})
        register.raise_for_status()
        assert client.get("/api/session", headers={**key, "Host":proxy}).status_code == 200
        assert client.get("/api/session", headers={**key, "Host":internal}).status_code == 200
        assert client.get("/api/session", headers={"Host":internal}).status_code == 401
        assert client.get("/api/session", headers={**key, "Host":"internal.example.com"}).status_code == 403
        login = client.get("/", params={"token":ui.server.token}, headers={"Host":internal}, follow_redirects=False)
        assert login.status_code == 303 and "Secure" in login.headers["set-cookie"]
        local = client.get("/", params={"token":ui.server.token}, headers={"Host":"127.0.0.1:3030"}, follow_redirects=False)
        assert local.status_code == 303 and "Secure" not in local.headers["set-cookie"]
        client.cookies.clear()
        assert client.get("/api/session", headers={**key, "Host":"other.proxy.invalid"}).status_code == 403
        assert client.get("/api/session", headers={"Host":proxy}).status_code == 401
        assert client.get("/api/session", headers={**key, "Host":"localhost:3030"}).status_code == 200
        client.headers.update(key)
        for name in (".envrc", ".npmrc", ".netrc", ".NPMRC"):
            (root / name).write_text("fixture")
            assert client.get("/api/file", params={"session_id":ui.sid,"path":name}).status_code == 400
        assert not ui.get("tree")["files"]
        for turn in (True, 0.0, "0", [], {}):
            assert ui.post("restore", turn=turn).status_code == 400


def test_login_cookie_after_unrelated_json_cookie(browser):
    with browser() as (ui, _, _):
        ui.client.cookies.clear()
        name, token = ui.server.cookie_name, ui.server.token
        prefix = 'preferences={"views": ["file tree", "editor"]}; '
        for cookie, status in [(f"{name}={token}", 200), (f'{name}="{token}"', 200),
                               (f"{name}=wrong", 401), (f"other_{name}={token}", 401)]:
            response = ui.client.get("/api/session", headers={"Cookie": prefix + cookie})
            assert response.status_code == status


def test_streamed_chunks_are_immutable_and_resumable(browser):
    with browser() as (ui, _, _):
        session = ui.server.session
        with session.cond:
            for _ in range(1500):
                session.publish("thinking", text="xy")
            session.publish("text", text="first")
            session.publish("usage")
            session.publish("text", text="second")
        first = ui.get("events", since=0)["events"]
        tail = ui.get("events", since=len(first))["events"] if first[-1]["type"] == "usage" else []
        all_events = first + tail
        assert len(all_events) < 20
        assert "".join(e["text"] for e in all_events if e["type"] == "thinking") == "xy" * 1500
        assert [e["text"] for e in all_events if e["type"] == "text"] == ["first", "second"]
        assert ui.get("events", since=0)["events"] == all_events


@pytest.mark.parametrize("operation", ["snapshot", "tree"])
def test_slow_filesystem_leaves_session_responsive(browser, monkeypatch, operation):
    with browser(final()) as (ui, _, _):
        entered, release = threading.Event(), threading.Event()
        def delay(fn):
            def wrapped(*args):
                entered.set()
                assert release.wait(5)
                return fn(*args)
            return wrapped

        if operation == "snapshot":
            store = ui.server.session.review.store
            monkeypatch.setattr(store, "snapshot", delay(store.snapshot))
            ui.post("send", message="Check the project.").raise_for_status()
            reader = None
        else:
            from coder import server
            monkeypatch.setattr(server, "workspace_files", delay(server.workspace_files))
            reader = threading.Thread(target=lambda: ui.get("tree"))
            reader.start()
        try:
            assert entered.wait(2)
            assert ui.client.get("/api/session", timeout=1).status_code == 200
            if operation == "snapshot":
                assert ui.get("events", since=0)["events"][0]["type"] == "preparing"
                ui.client.post("/api/stop", json={"session_id":ui.sid}, timeout=1).raise_for_status()
        finally:
            release.set()
        if reader:
            reader.join()
        else:
            assert ui.until("end")["status"] == "stopped"


def test_hosted_demo_public_host_and_supplied_token(tmp_path):
    """Hosted demo mode: one fixed public host, a token chosen by the launcher, and no Colab registration."""
    static = tmp_path / "www"
    static.mkdir()
    (static / "index.html").write_text("Local Coder export")
    (tmp_path / "project").mkdir()
    model = Script([])
    model.model = "script"
    session = WebSession(model, tmp_path / "project", tmp_path / "state")
    with pytest.raises(ValueError, match="requires --public-host"):
        create_server(session, 0, static, host="0.0.0.0")
    with pytest.raises(ValueError, match="DNS name"):
        create_server(session, 0, static, public_host="bad host")
    with pytest.raises(ValueError, match="at least 32"):
        create_server(session, 0, static, public_host="demo.modal.invalid", token="short")
    forwarded = create_server(session, 0, static, host="127.0.0.1", public_host="localhost")
    assert forwarded.public_host == "localhost"
    forwarded.server_close()
    token = "t" * 43
    server = create_server(session, 0, static, public_host="Demo.Modal.Invalid", token=token)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        assert server.token == token
        key = {"X-Local-Coder-Token": token}
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False, timeout=8) as client:
            hosted = client.get("/api/session", headers={**key, "Host": "demo.modal.invalid"})
            assert hosted.status_code == 200 and hosted.json()["hosted"] is True
            assert client.get("/api/session", headers={**key, "Host": "demo.modal.invalid:443"}).status_code == 200
            assert client.get("/api/session", headers={"Host": "demo.modal.invalid"}).status_code == 401
            for other in ("other.modal.invalid", "gpu-t4.us-west1-b.c.project.internal:8007"):
                assert client.get("/api/session", headers={**key, "Host": other}).status_code == 403
            register = client.post("/api/colab-host", headers=key, json={"origin": "https://other.modal.invalid"})
            assert register.status_code == 403
            login = client.get("/", params={"token": token}, headers={"Host": "demo.modal.invalid"}, follow_redirects=False)
            assert login.status_code == 303 and "Secure" in login.headers["set-cookie"]
            assert client.get("/", params={"token": "x" * 43}, headers={"Host": "demo.modal.invalid"}).status_code == 401
    finally:
        session.agent.stop.set()
        server.shutdown()
        server.server_close()
        thread.join()


def test_download_zip_and_tree_skip_build_outputs(browser):
    import io
    import zipfile
    with browser(initial={"main.py": "print(1)\n", ".env": "SECRET=1\n"}) as (ui, root, _):
        (root / "target" / "debug").mkdir(parents=True)
        (root / "target" / "debug" / "big.bin").write_text("x")
        (root / "node_modules").mkdir()
        (root / "node_modules" / "lib.js").write_text("x")
        (root / "src").mkdir()
        (root / "src" / "util.py").write_text("y = 2\n")
        tree = ui.get("tree")
        assert tree["files"] == ["main.py", "src/util.py"] and tree["truncated"] is False
        response = ui.client.get("/api/download")
        assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
        names = sorted(zipfile.ZipFile(io.BytesIO(response.content)).namelist())
        assert names == [f"{root.name}/main.py", f"{root.name}/src/util.py"]
        ui.client.cookies.clear()
        assert ui.client.get("/api/download").status_code == 401


def test_shell_edits_reach_the_review_with_paths(browser):
    """Files changed by a command have no diff event; files_changed names them and the review shows their diffs."""
    with browser(batch(call("run", {"cmd": "printf 'x = 5\\n' > a.py && printf 'new\\n' > notes.txt"})), final("Changed."),
                 initial={"a.py": "x = 1\n"}, auto=True) as (ui, root, _):
        assert ui.get("session")["hosted"] is False
        ui.post("send", message="Edit with the shell").raise_for_status()
        ui.until("end")
        assert (root / "a.py").read_text() == "x = 5\n"
        call_id = next(e for e in ui.events if e["type"] == "tool_call")["id"]
        changed = next(e for e in ui.events if e["type"] == "files_changed")
        assert changed["call"] == call_id and changed["paths"] == ["a.py", "notes.txt"]
        assert not any(e["type"] == "diff" for e in ui.events)
        assert ui.get("tree")["changes"] == {"a.py": "M", "notes.txt": "A"}
        diff = ui.get("diff", path="a.py")
        assert (diff["original"], diff["modified"]) == ("x = 1\n", "x = 5\n")
        assert ui.get("diff", path="notes.txt")["modified"] == "new\n"


def test_new_conversation_keeps_files_and_pending_changes(browser):
    with browser(batch(call("write_file", {"path": "b.py", "content": "y = 1\n"})), final("Wrote it."), final("Not tested."), final("Fresh."),
                 initial={"a.py": "x = 1\n"}, auto=True) as (ui, root, script):
        old = ui.sid
        ui.post("mode", mode="plan", auto=False).raise_for_status()
        ui.post("mode", mode="agent").raise_for_status()
        ui.post("send", message="Write b.py").raise_for_status()
        ui.until("end")
        reply = ui.post("new").raise_for_status().json()
        assert reply["session_id"] != old
        assert ui.post("send", message="stale page").status_code == 404
        assert ui.client.get("/api/events", params={"session_id": old, "since": 0}).status_code == 404
        info = ui.client.get("/api/session").json()
        assert info["session_id"] == reply["session_id"] and info["auto"] is False and info["mode"] == "agent"
        ui.sid, ui.events = info["session_id"], []
        assert (root / "b.py").read_text() == "y = 1\n"
        assert ui.get("tree")["changes"] == {"b.py": "A"}
        assert ui.get("diff", path="b.py")["modified"] == "y = 1\n"
        ui.post("send", message="Start over").raise_for_status()
        assert ui.until("end")["text"] == "Fresh."
        assert [m["content"] for m in script.requests[-1][0] if m["role"] == "user"] == ["Start over"]
        assert ui.until("user")["turn"] == 1  # the log starts again: "preparing" is event 0


def test_new_conversation_ends_an_open_event_stream(browser):
    with browser() as (ui, _, _):
        params = {"session_id": ui.sid, "since": 0, "transport": "sse"}
        with ui.client.stream("GET", "/api/events", params=params) as sse:
            lines = sse.iter_lines()
            assert next(lines) == ": connected"
            cookies = dict(ui.client.cookies)
            with httpx.Client(base_url=ui.client.base_url, cookies=cookies, trust_env=False, timeout=8) as other:
                other.post("/api/new", json={"session_id": ui.sid}).raise_for_status()
            assert [line for line in lines if line.startswith("id:")] == []  # the stream closes without events
        assert ui.client.get("/api/session").json()["session_id"] != ui.sid
