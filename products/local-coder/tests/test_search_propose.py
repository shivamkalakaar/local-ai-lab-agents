"""S11 proposer workspace, variant creation and validation (search/propose.py, search/validate.py)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from coder.llm import Reply
from search import drive, fake, propose, validate
from search.archive import DEFAULT_ID, read_splits

FIX = "Fixes the length-limit failures: a firmer nudge makes small models act instead of thinking.\n"


@pytest.fixture
def archive(tmp_path):
    splits = read_splits(fake.CODE)
    ids = splits["search"] + splits["gate"]
    runs = {t: fake.write_baseline(tmp_path / f"base-{t}", ids, set(splits["search"][:20])) for t in "AB"}
    first = runs["A"] / splits["search"][0] / "result.json"
    first.write_text(json.dumps(dict(json.loads(first.read_text()), f2p={"tests/test_hidden.py::t": "FAILED"})))
    return drive.init(tmp_path / "s11", fake.config(baseline_runs=runs))


def write(work, rel, text, fix=FIX):
    path = work / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if fix is not None:
        (work / "predicted_fix.txt").write_text(fix)


def run_plan(archive, plan, iteration=1):
    return propose.propose(archive, iteration, 1, DEFAULT_ID, fake.FakeProposer({iteration: plan}))


def test_workspace_holds_a_read_only_view_a_writable_harness_and_the_reference(archive):
    folder, work, prompt = propose.prepare(archive, 1, 1, DEFAULT_ID)
    view = work / "archive"
    first = archive.split_ids("search")[0]
    assert (view / "summary.md").read_text().count("| v000 |") == 1 and "A 20/80" in (view / "summary.md").read_text()
    rows = json.loads((view / "variants/v000/results/stage2/A.json").read_text())["per_task"]
    assert rows[first] == {"resolved": True, "status": "done"}  # hidden test names (f2p) never reach the proposer
    assert "[end] status=done" in (view / f"variants/v000/traces/A/{first}.md").read_text()
    assert json.loads((view / "variants/v000/gate.json").read_text()) == {"A": {"resolved": 0, "expected": 60},
                                                                         "B": {"resolved": 0, "expected": 60}}
    assert not (view / "variants/v000/traces/A" / f"{archive.split_ids('gate')[0]}.md").exists()
    assert not os.access(view / "summary.md", os.W_OK) and not os.access(work / "reference/coder/guard.py", os.W_OK)
    assert os.access(work / "harness/harness.toml", os.W_OK) and (work / "scratch").is_dir()
    assert "harness/harness.toml" in json.loads((folder / "manifest.json").read_text())
    assert "python reference/check_harness.py" in prompt and "A and B" in prompt


def test_a_changed_harness_becomes_a_named_variant_and_the_view_is_removed(archive):
    outcome = run_plan(archive, lambda w: write(w, "harness/prompts/length_nudge.txt", "Call one tool now."))
    assert outcome["variant"] == "v001" and outcome["predicted_fix"] == FIX.strip()
    meta = archive.meta("v001")
    assert meta["parent"] == DEFAULT_ID and meta["changes"]["modified"] == ["harness/prompts/length_nudge.txt"]
    assert meta["changes"]["added"] == ["predicted_fix.txt"]
    assert 'name = "v001"' in archive.harness_file("v001").read_text()
    work = propose.proposal_dir(archive, 1, 1) / "workspace"
    assert not (work / "archive").exists() and not (work / "reference").exists()
    result = validate.validate(archive, "v001", tests=False)
    assert result["ok"], result["reasons"]
    assert (archive.code_dir("v001") / "bench").is_symlink()
    assert propose.propose(archive, 1, 1, DEFAULT_ID, None)["variant"] == "v001"  # re-running reads the outcome


def test_no_change_to_the_harness_means_no_variant(archive):
    outcome = run_plan(archive, lambda w: (w / "predicted_fix.txt").write_text("nothing"))
    assert outcome["variant"] is None and "did not change" in outcome["reason"]


def guard_edit(work):
    path = work / "reference/coder/guard.py"
    path.chmod(0o644)
    path.write_text(path.read_text().replace("def check_deny_rules(cmd):", "def check_deny_rules(cmd):\n    return"))
    write(work, "harness/prompts/system.txt", "You are careful.")


def symlinked_prompt(work):
    target = work / "harness/prompts/system.txt"
    target.unlink()
    target.symlink_to("../../reference/coder/guard.py")
    (work / "predicted_fix.txt").write_text(FIX)


def toml_edit(old, new):
    def plan(work):
        path = work / "harness/harness.toml"
        path.write_text(path.read_text().replace(old, new, 1))
        (work / "predicted_fix.txt").write_text(FIX)
    return plan


TOOL = '''from . import register


@register("{name}")
def apply(session, tools, make_tool):
    read = session.editor.read_file
    tools["{tool}"] = make_tool("{tool}", "Read the first lines of a file.", lambda path: read(path, 1, 20),
                                {{"path": {{"type": "string", "minLength": 1}}}}, ("path",), True)
'''


def tool_variant(name="head_tool", tool="head", body=TOOL):
    def plan(work):
        write(work, f"harness/tools/{name}.py", body.format(name=name.replace("_", "-"), tool=tool))
        toml_edit("variants = []", f'variants = ["{name.replace("_", "-")}"]')(work)
    return plan


@pytest.mark.parametrize("plan, reason", [
    (guard_edit, "change to reference/coder/guard.py is outside the editable files"),
    (lambda w: write(w, "harness/run.sh", "echo hi"), "change to harness/run.sh is outside the editable files"),
    (lambda w: (write(w, "notes.md", "x"), write(w, "harness/prompts/system.txt", "Be careful.")),
     "change to notes.md is outside the editable files"),
    (lambda w: write(w, "harness/prompts/system.txt", "Be brief.", fix=None), "no predicted fix"),
    (symlinked_prompt, "harness/prompts/system.txt is a link"),
    (toml_edit('file = "prompts/system.txt"', 'file = "../reference/coder/guard.py"'), "must be prompts/<name>.txt"),
    (toml_edit("variants = []", 'variants = ["missing"]'), "no module in harness/tools registers it"),
    (toml_edit("trigger = 0.7", "trigger = 2.0"), "HarnessConfig.load failed"),
    (toml_edit("variants = []", "variants = [\n"), "harness.toml does not parse"),
    (toml_edit("# Local Coder harness", "# A comment only. Local Coder harness"), "same harness as v000"),
    (tool_variant(body="import subprocess\n" + TOOL), "import subprocess is not allowed"),
    (tool_variant(body=TOOL + "\n\ndef weaken(session):\n    session.shell.check = print\n"), "belongs to the guard"),
    (tool_variant(body=TOOL + "\n\ndef peek(path):\n    return open(path).read()\n"), "open is not allowed"),
])
def test_validation_rejects(archive, plan, reason):
    outcome = run_plan(archive, plan)
    assert outcome["variant"] == "v001"
    result = validate.validate(archive, "v001", tests=False)
    assert not result["ok"] and any(reason in r for r in result["reasons"]), result["reasons"]
    assert archive.validation("v001")["ok"] is False


def test_a_tool_variant_passes_the_test_subset_and_a_broken_one_fails_it(archive):
    run_plan(archive, tool_variant())
    result = validate.validate(archive, "v001", tests=True)
    assert result["ok"], result
    assert result["checks"]["tests"]["passed"] and (archive.code_dir("v001") / "coder/tools/variants/head_tool.py").exists()
    run_plan(archive, toml_edit('description = "Find literal text, optionally filter paths by glob."',
                                'description = ""'), 2)
    broken = validate.validate(archive, "v002", tests=True)
    assert not broken["ok"] and broken["reasons"] == ["validation tests fail with the variant loaded"]
    assert "description" in broken["checks"]["tests"]["tail"]


class ScriptedProposer:
    """Stands in for the proposer model inside Local Coder's own loop."""
    hosted = False
    n_ctx = 131072

    def __init__(self, replies):
        self.replies = list(replies)

    def count(self, messages, tools, effort):
        return 1000

    def complete(self, messages, tools, *, effort, max_tokens, emit, stop, on_attempt):
        on_attempt()
        if self.replies:
            return self.replies.pop(0)
        return Reply({"role": "assistant", "content": "I made the change."}, "stop")


def calls(*items):
    """items: (id, tool name, arguments)."""
    return Reply({"role": "assistant", "content": "", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in items]},
        "tool_calls")


def test_local_coder_is_the_proposer_loop_with_its_guard(archive):
    model = ScriptedProposer([
        calls(("r1", "read_file", {"path": "archive/summary.md"}),
              ("r2", "read_file", {"path": "harness/prompts/length_nudge.txt"})),
        calls(("w1", "write_file", {"path": "harness/prompts/length_nudge.txt", "content": "Call one tool now."})),
        calls(("w2", "write_file", {"path": "predicted_fix.txt", "content": FIX})),
        calls(("x1", "run", {"cmd": "cat ../../search.json"}),
              ("x2", "write_file", {"path": "archive/summary.md", "content": "x"})),
        calls(("t1", "run_tests", {})),
    ])
    agent = propose.LocalCoderAgent(model=model)
    outcome = propose.propose(archive, 1, 1, DEFAULT_ID, agent)
    assert outcome["variant"] == "v001" and outcome["run"]["status"] == "done", outcome
    events = [json.loads(x) for x in (propose.proposal_dir(archive, 1, 1) / "events.jsonl").read_text().splitlines()]
    results = {e["id"]: e for e in events if e["type"] == "tool_result"}
    assert results["x1"]["status"] != "ok" and "outside the workspace" in results["x1"]["content"]  # the guard held
    assert results["x2"]["status"] != "ok"  # the archive view is read-only
    assert results["t1"]["status"] == "ok" and "OK. Config digest" in results["t1"]["content"], results["t1"]
    assert outcome["changes"]["modified"] == ["harness/prompts/length_nudge.txt"]
    assert archive.harness_dir("v001").joinpath("prompts/length_nudge.txt").read_text() == "Call one tool now."
    assert validate.validate(archive, "v001", tests=False)["ok"]


def test_check_harness_script_reports_ok_and_problems(archive):
    _, work, _ = propose.prepare(archive, 1, 1, DEFAULT_ID)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    ok = subprocess.run([sys.executable, "-I", "reference/check_harness.py"], cwd=work, env=env, capture_output=True,
                        text=True, timeout=120)
    assert ok.returncode == 0 and ok.stdout.startswith("OK.") and "read_file" in ok.stdout, ok.stdout + ok.stderr
    toml_edit("variants = []", 'variants = ["missing"]')(work)
    bad = subprocess.run([sys.executable, "-I", "reference/check_harness.py"], cwd=work, env=env, capture_output=True,
                         text=True, timeout=120)
    assert bad.returncode == 1 and "no module in harness/tools registers it" in bad.stdout


def test_condensed_trace_merges_streamed_text_and_drops_usage():
    lines = [json.dumps(e) for e in [
        {"type": "thinking", "text": "Look "}, {"type": "thinking", "text": "first."}, {"type": "usage", "cost": 0},
        {"type": "tool_call", "name": "grep", "args": {"query": "x"}, "id": "1"},
        {"type": "tool_result", "name": "grep", "id": "1", "status": "ok", "content": "y" * 20000},
        {"type": "text", "text": "Done."}, {"type": "end", "status": "done", "calls": 2, "malformed": 0}]]
    text = propose.condense(lines)
    assert text.startswith("[thinking]\nLook first.\n[tool_call grep]") and "usage" not in text
    assert "characters omitted" in text and text.endswith("[end] status=done calls=2 malformed=0")


def test_proposer_profiles_and_harness_load():
    from coder.harness_config import HarnessConfig
    from coder.model_profile import get_profile

    harness = HarnessConfig.load(propose.PROPOSER_HARNESS)
    assert harness.caps.max_calls == 150 and harness.caps.max_tokens == 32768
    for name in ("deepseek-v4.1-flash.toml", "muse-glimmer-1.5.toml"):
        profile = get_profile(str(fake.CODE / "search" / "profiles" / name))
        assert profile.max_output_tokens >= harness.caps.max_tokens and profile.context == "llamacpp"
        assert profile.name.startswith("s11-proposer-") and profile.effort == "none"


def test_toolcheck_rejects_ways_to_run_a_string_as_code():
    from search.toolcheck import check_source
    escapes = {
        "hints": "import typing\ndef f(x: \"__import__('os').system('id')\"):\n    pass\ntyping.get_type_hints(f)\n",
        "nested": "import typing\ndef f(x: typing.List[\"os\"]):\n    pass\n",
        "forward": "import typing\ntyping.ForwardRef('1+1')._evaluate(None, None, frozenset())\n",
        "from": "from typing import get_type_hints\n",
        "dispatch": "import functools\n@functools.singledispatch\ndef f(x):\n    pass\n",
        "private": "import json\njson._default_encoder\n",
        "help": "help(len)\n",
    }
    for name, source in escapes.items():
        problems, _ = check_source(source, name)
        assert problems, name
    ok = "import typing\nfrom . import register\n\nclass T:\n    def __init__(self, session):\n        self._session = session\n\n    def run(self, x: typing.Optional[int] = None) -> str:\n        return str(self._session)\n\nregister('t')\n"
    assert check_source(ok, "ok") == ([], ["t"])


def test_the_proposer_refuses_to_start_without_a_sandbox(archive, monkeypatch, tmp_path):
    from search.container import SandboxUnavailable

    monkeypatch.setattr("coder.sandbox.jail", lambda root: "none")
    monkeypatch.setattr(propose, "default_sif", lambda: tmp_path / "missing.sif")
    agent = propose.LocalCoderAgent("http://127.0.0.1:9/v1")
    with pytest.raises(SandboxUnavailable, match="bwrap is missing"):
        propose.propose(archive, 1, 1, DEFAULT_ID, agent)
    # No outcome is recorded, so the driver resubmits the job once and then halts, instead of using up iterations.
    assert not (propose.proposal_dir(archive, 1, 1) / "outcome.json").exists()
    code = propose.main(["run", "--archive", str(archive.root), "--iteration", "1", "--attempt", "1",
                         "--parent", DEFAULT_ID, "--base-url", "http://127.0.0.1:9/v1"])
    assert code == 3 and not (propose.proposal_dir(archive, 1, 1) / "outcome.json").exists()


def test_the_sandbox_choice_prefers_the_image_then_the_jail(monkeypatch, tmp_path):
    from search.container import SandboxUnavailable

    sif = tmp_path / "proposer.sif"
    monkeypatch.setattr(propose, "default_sif", lambda: sif)
    monkeypatch.setattr(propose, "find_apptainer", lambda: None)
    monkeypatch.setattr("coder.sandbox.jail", lambda root: "bwrap")
    assert propose.LocalCoderAgent().command_sandbox(tmp_path) == (None, "bwrap")
    sif.write_bytes(b"sif")  # an image without apptainer on PATH cannot be used
    assert propose.LocalCoderAgent().command_sandbox(tmp_path) == (None, "bwrap")
    monkeypatch.setattr("coder.sandbox.jail", lambda root: "none")
    with pytest.raises(SandboxUnavailable, match="apptainer: not on PATH"):
        propose.LocalCoderAgent().command_sandbox(tmp_path)
    monkeypatch.setattr(propose, "find_apptainer", lambda: "apptainer")
    monkeypatch.setattr(propose, "probe_container", lambda executor: [])
    executor, name = propose.LocalCoderAgent().command_sandbox(tmp_path)
    assert name == "apptainer" and executor.sif == sif.resolve() and executor.root == tmp_path.resolve()
    executor.close()


def test_the_proposer_runs_its_commands_in_the_container(archive, monkeypatch, tmp_path):
    apptainer, log = fake.fake_apptainer(tmp_path / "fake")
    sif = tmp_path / "proposer.sif"
    sif.write_bytes(b"sif")
    monkeypatch.setattr(propose, "probe_container", lambda executor: [])  # isolation: tests/test_search_container.py
    model = ScriptedProposer([
        calls(("r1", "read_file", {"path": "harness/prompts/length_nudge.txt"})),
        calls(("w1", "write_file", {"path": "harness/prompts/length_nudge.txt", "content": "Call one tool now."}),
               ("w2", "write_file", {"path": "predicted_fix.txt", "content": FIX})),
        calls(("x1", "run", {"cmd": "cat ../../search.json"})),
        calls(("t1", "run_tests", {})),
    ])
    agent = propose.LocalCoderAgent(model=model, sif=sif, apptainer=str(apptainer))
    outcome = propose.propose(archive, 1, 1, DEFAULT_ID, agent)
    assert outcome["variant"] == "v001" and outcome["run"]["sandbox"] == "apptainer", outcome
    events = [json.loads(x) for x in (propose.proposal_dir(archive, 1, 1) / "events.jsonl").read_text().splitlines()]
    results = {e["id"]: e for e in events if e["type"] == "tool_result"}
    assert results["x1"]["status"] != "ok" and "outside the workspace" in results["x1"]["content"]
    assert results["t1"]["status"] == "ok" and "OK. Config digest" in results["t1"]["content"], results["t1"]
    execs = [c["argv"] for c in log() if "exec" in c["argv"]]
    # The guard refused the first command before the container; the check command ran inside it.
    assert [a[-1] for a in execs] == ["python reference/check_harness.py"]
    work = propose.proposal_dir(archive, 1, 1) / "workspace"
    assert execs[0][execs[0].index("--pwd") + 1] == str(work.resolve())
    assert f"{work.resolve()}/archive:{work.resolve()}/archive:ro" in execs[0]
    assert not Path(execs[0][execs[0].index("--workdir") + 1]).exists()  # the container's /tmp is removed


def test_a_failed_probe_stops_the_proposer(archive, tmp_path):
    from search.container import SandboxUnavailable

    apptainer, _ = fake.fake_apptainer(tmp_path / "fake")  # runs commands on the host: no isolation
    sif = tmp_path / "proposer.sif"
    sif.write_bytes(b"sif")
    agent = propose.LocalCoderAgent("http://127.0.0.1:9/v1", sif=sif, apptainer=str(apptainer))
    with pytest.raises(SandboxUnavailable, match="archive/ is not read-only"):
        propose.propose(archive, 1, 1, DEFAULT_ID, agent)
    folder = propose.proposal_dir(archive, 1, 1)
    assert not (folder / "outcome.json").exists() and not (folder / ".sandbox-probe").exists()
    assert not os.access(folder / "workspace/archive", os.W_OK)

