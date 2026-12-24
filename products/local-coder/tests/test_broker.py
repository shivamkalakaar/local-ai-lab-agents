"""The hosted broker's pure rules (no Modal), and its endpoints when FastAPI is installed (Modal stays stubbed)."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent / "hosted" / "modal_app.py"


class _Stub:
    """Stands in for the modal package at import time: every attribute and call returns the stub, and a decorator
    applied to a function returns the function unchanged."""

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]) and not isinstance(args[0], _Stub):
            return args[0]
        return self


@pytest.fixture
def broker_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", _Stub())
    spec = importlib.util.spec_from_file_location("lc_modal_app_under_test", HERE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_models_and_sources(broker_module):
    m = broker_module
    assert m.model_problem(m.DEFAULT_MODEL) is None
    assert m.model_problem("muse-glimmer-1.5") == "This model is not available."
    assert m.model_problem("") is not None
    assert m.source_problem({"kind": "blank"}, "") is None
    assert m.source_problem({"kind": "empty"}, "") == "Unknown workspace source."


def test_stage_offsets_and_cold_start_estimate(broker_module):
    m = broker_module
    created = 1000.0
    stages = "1003 loading\n1030 model-ready\n1031 preparing\n1033 starting-ui\n1036 ready\nnoise\n1040 loading\n"
    offsets = m.stage_offsets(stages, created)
    assert offsets == {"loading": 3.0, "model-ready": 30.0, "preparing": 31.0, "starting-ui": 33.0, "ready": 36.0}
    assert m.eta_seconds([], "blank", "loading", {"loading": 3.0}, 10) is None  # nothing measured yet
    history = [{"kind": "gallery", **offsets}, {"kind": "gallery", "loading": 5.0, "ready": 46.0},
               {"kind": "github", "loading": 4.0, "ready": 60.0}]
    # Scheduling: the median whole cold start (46 s) minus the time since the session was created.
    assert m.eta_seconds(history, "blank", "scheduling", {}, 6) == 40
    # Loading: the median time still needed after loading began (41 s), minus 7 s spent loading so far.
    assert m.eta_seconds(history, "blank", "loading", {"loading": 3.0}, 10) == 34
    # Three sessions with the same source take over from the rest.
    same = history + [{"kind": "blank", "loading": 2.0, "ready": 20.0}] * 3
    assert m.eta_seconds(same, "blank", "loading", {"loading": 3.0}, 10) == 11
    # A stage the history lacks falls back to the whole cold start; a late session never goes below zero.
    assert m.eta_seconds(history, "blank", "uploading", {}, 10) == 36
    assert m.eta_seconds(history, "blank", "loading", {"loading": 3.0}, 500) == 0


class _Dict(dict):
    put = dict.__setitem__


class _Proc:
    def __init__(self, text):
        self.stdout = types.SimpleNamespace(read=lambda: text)

    def wait(self):
        return 0


class _Sandbox:
    def __init__(self, box):
        self.box = box

    def poll(self):
        return None

    def tunnels(self, timeout=5):
        if not self.box["tunnel"]:
            raise TimeoutError
        return {8000: types.SimpleNamespace(url="https://sb-1.modal.invalid")}

    def exec(self, *args, timeout=20):
        if args[0] == "sh" and "public-host" in args[2]:
            return _Proc("")
        return _Proc(self.box["state"] + "\n\n" + self.box["stages"])

    def terminate(self):
        self.box["terminated"] = True


def test_broker_endpoints(broker_module, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")  # fastapi[standard], as in the broker image
    from fastapi.testclient import TestClient
    m = broker_module
    box = {"tunnel": False, "state": "", "stages": "", "terminated": False}
    sandboxes = types.SimpleNamespace(from_id=lambda _id: _Sandbox(box), list=lambda tags: [])
    monkeypatch.setattr(m, "modal", types.SimpleNamespace(Sandbox=sandboxes))
    monkeypatch.setattr(m, "state", _Dict())
    created = []
    monkeypatch.setattr(m, "create_sandbox", lambda name, token, source, test: created.append(source)
                        or types.SimpleNamespace(object_id="sb-1"))
    m.state.put(f"code:{m.code_hash('ABCD-EFGH-JKLM')}", {"used": 0, "limit": 5})
    client = TestClient(m.broker())

    health = client.get("/api/health").json()
    assert health["models"] == [{"id": "inkling-2-mini", "name": "Inkling 2 Mini"}]
    refused = client.post("/api/start", json={"code": "ABCD-EFGH-JKLM", "model": "muse-glimmer-1.5"})
    assert refused.status_code == 400 and refused.json()["detail"] == "This model is not available."
    assert m.state[f"code:{m.code_hash('ABCD-EFGH-JKLM')}"]["used"] == 0
    start = client.post("/api/start", json={"code": "ABCD-EFGH-JKLM", "source": {"kind": "blank"}})
    session = start.json()["session"]
    record = m.state[f"sess:{session}"]
    record["created"] = float(int(record["created"]))  # whole seconds, like the stage file
    assert created == [{"kind": "blank"}] and record["model"] == "inkling-2-mini" and record["source"] == "blank"

    # No measured cold start yet: the estimate is null, so the page shows the stage and the elapsed time only.
    assert client.get("/api/status", params={"session": session}).json() == {"state": "scheduling", "eta_seconds": None}
    t0 = record["created"]
    box.update(tunnel=True, state="loading", stages=f"{t0 + 2:.0f} loading\n")
    status = client.get("/api/status", params={"session": session}).json()
    assert status["state"] == "loading" and status["eta_seconds"] is None
    box.update(state="ready", stages=box["stages"] + f"{t0 + 30:.0f} model-ready\n{t0 + 35:.0f} ready\n")
    ready = client.get("/api/status", params={"session": session}).json()
    assert ready["state"] == "ready" and ready["url"].startswith("https://sb-1.modal.invalid/?token=")
    assert "eta_seconds" not in ready
    assert m.state["coldstart"] == [{"kind": "blank", "loading": 2.0, "model-ready": 30.0, "ready": 35.0}]
    client.get("/api/status", params={"session": session})
    assert len(m.state["coldstart"]) == 1  # each session is measured once

    # The next session's estimate comes from that measurement.
    m.state.pop(f"live:{m.code_hash('ABCD-EFGH-JKLM')}")
    second = client.post("/api/start", json={"code": "ABCD-EFGH-JKLM", "model": "inkling-2-mini"}).json()["session"]
    box.update(state="loading", stages=f"{m.state[f'sess:{second}']['created']:.0f} loading\n")
    estimate = client.get("/api/status", params={"session": second}).json()["eta_seconds"]
    assert 30 <= estimate <= 33
