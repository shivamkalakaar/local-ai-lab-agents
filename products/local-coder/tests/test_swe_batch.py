import json
import sys
from types import SimpleNamespace

from bench.swe import batch


def args_for(tmp_path, timeout):
    return SimpleNamespace(base_url="http://x/v1", scratch=str(tmp_path), command_timeout=5, profile=None, model=None,
                           harness_config=None, max_calls=None, task_timeout=timeout)


def fake_python(tmp_path, monkeypatch, body):
    script = tmp_path / "fake-python"
    script.write_text("#!/bin/sh\n" + body + "\n")
    script.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(script))


def test_timeout_is_recorded_and_resume_skips(tmp_path, monkeypatch):
    fake_python(tmp_path, monkeypatch, "sleep 30")
    out = tmp_path / "run"
    assert batch.run_one("search", "a__b-1", out, args_for(tmp_path, 1)) == "task_timeout"
    r = json.loads((out / "a__b-1" / "result.json").read_text())
    assert r["status"] == "task_timeout" and r["resolved"] is False
    assert batch.run_one("search", "a__b-1", out, args_for(tmp_path, 1)) == "skipped"


def test_runner_error_and_summary(tmp_path, monkeypatch):
    fake_python(tmp_path, monkeypatch, "exit 3")
    out = tmp_path / "run"
    assert batch.run_one("gate", "c__d-2", out, args_for(tmp_path, 10)) == "runner_error"
    (out / "e__f-3").mkdir()
    (out / "e__f-3" / "result.json").write_text(json.dumps(dict(resolved=True, status="done", language="go")))
    s = batch.summarize(out, [("gate", "c__d-2"), ("gate", "e__f-3"), ("gate", "missing")])
    assert s["expected"] == 3 and s["finished"] == 2
    assert s["counts"]["gate"] == dict(tasks=2, resolved=1) and s["counts"]["gate/go"] == dict(tasks=1, resolved=1)
    assert s["statuses"] == {"runner_error": 1, "done": 1}


def test_split_ids_reads_frozen_lists():
    ids = batch.split_ids(["search", "gate"])
    assert len(ids) == 140 and ids[0][0] == "search" and ids[-1][0] == "gate"
    assert len(batch.split_ids(["test"], limit=3)) == 3
