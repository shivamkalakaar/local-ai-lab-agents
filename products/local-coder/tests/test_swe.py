"""LC3-b: SWE task environment, grading and the run_task wiring, offline (no Apptainer, no model server).

The fixture is a tiny git repository with a bug, a hidden test patch and a gold patch, in the same Harbor layout as
the SWE-rebench V2.1 tasks (test.sh and solve.sh rendered from bench/swe/templates, the dataset's pytest grade.py).
TaskEnv's "local" runtime runs those scripts on the host with container paths rewritten.
"""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from bench.swe import selection
from bench.swe.common import TEMPLATES, pull_ref
from bench.swe.run import ScriptedModel, run_task
from bench.swe.taskenv import TaskEnv, strip_paths

IID = "demo__calc-1"
BUG = "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n"
FIX = BUG.replace("return a - b\n\n\ndef sub", "return a + b\n\n\ndef sub")
TEST = "from calc import add, sub\n\n\ndef test_sub():\n    assert sub(3, 1) == 2\n"
NEW_TEST = TEST + "\n\ndef test_add():\n    assert add(2, 3) == 5\n"
GIT = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@e", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@e")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=GIT).stdout


def diff_of(repo, path, text):
    old = (repo / path).read_text()
    (repo / path).write_text(text)
    patch = git(repo, "diff")
    (repo / path).write_text(old)
    return patch


@pytest.fixture
def swe(tmp_path):
    root, rootfs = tmp_path / "swe", tmp_path / "rootfs"
    repo = rootfs / "demo"
    (repo / "tests").mkdir(parents=True)
    (repo / "calc.py").write_text(BUG)
    (repo / "conftest.py").write_text("")
    (repo / "tests/test_calc.py").write_text(TEST)
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD").strip()
    tdir = root / "tasks" / IID
    (tdir / "tests").mkdir(parents=True)
    (tdir / "solution").mkdir()
    cmd = f"{sys.executable} -m pytest --no-header -rA --tb=line --color=no -p no:cacheprovider tests/test_calc.py"
    (tdir / "tests/test.sh").write_text(selection.render("test.sh.tmpl", WORKDIR="/demo",
                                                         TEST_FILES="tests/test_calc.py", TEST_CMD=cmd))
    (tdir / "solution/solve.sh").write_text(selection.render("solve.sh.tmpl", WORKDIR="/demo"))
    (tdir / "tests/test.patch").write_text(diff_of(repo, "tests/test_calc.py", NEW_TEST))
    (tdir / "solution/gold.patch").write_text(diff_of(repo, "calc.py", FIX))
    (tdir / "tests/grade.py").write_text((TEMPLATES / "grade_pytest.py").read_text())
    (tdir / "tests/config.json").write_text(json.dumps({"FAIL_TO_PASS": ["tests/test_calc.py::test_add"],
                                                        "PASS_TO_PASS": ["tests/test_calc.py::test_sub"]}))
    task = dict(instance_id=IID, source="v2.1", language="python", split="search", rank=0, repo="demo/calc",
                workdir="/demo", base_commit=base, env={}, test_env={}, test_files=["tests/test_calc.py"],
                shell_prelude="", problem_statement="add() subtracts instead of adding.", test_cmd=cmd,
                image="docker.io/x/demo:1-abc@sha256:" + "0" * 64)
    (tdir / "task.json").write_text(json.dumps(task))
    return root, rootfs, task


def env_for(swe, tmp_path):
    root, rootfs, task = swe
    return TaskEnv(IID, root=root, runtime="local", rootfs=rootfs, scratch=tmp_path / "scratch")


def test_grade_empty_fails_gold_passes_twice(swe, tmp_path):
    env = env_for(swe, tmp_path)
    empty = env.grade(None, out=tmp_path / "g-empty")
    assert empty["resolved"] is False and empty["f2p"] == [0, 1] and empty["p2p"] == [1, 1]
    solution = swe[0] / "tasks" / IID / "solution"
    for i in range(2):  # each grade starts from a fresh copy: the first gold run leaves no trace
        gold = env.grade(None, out=tmp_path / f"g-gold{i}", solution=solution)
        assert gold["resolved"] is True and gold["reward_container"] == "1" and gold["f2p"] == [1, 1]
    assert (swe[1] / "demo/calc.py").read_text() == BUG  # the pristine root is never written


def test_agent_workspace_exec_diff_and_grade(swe, tmp_path):
    env = env_for(swe, tmp_path)
    repo = env.prepare()
    code, reason, text = env.exec("pwd && echo $HOME", timeout=30)
    assert code == 0 and reason is None and Path(text.split()[0]).resolve() == repo.resolve()
    (repo / "calc.py").write_text(FIX)
    (repo / "tests/test_calc.py").write_text(TEST + "\n# agent edit, overwritten at grading\n")
    (repo / "notes.txt").write_text("new file\n")
    (repo / ".local-coder/outputs").mkdir(parents=True)
    (repo / ".local-coder/outputs/cmd-1.txt").write_text("log")
    patch = env.diff()
    assert "calc.py" in patch and "notes.txt" in patch and ".local-coder" not in patch
    env.close()
    assert not repo.exists()
    graded = env.grade(patch, out=tmp_path / "g-agent")
    assert graded["resolved"] is True and graded["stripped_paths"] == ["tests/test_calc.py"]


def test_exec_timeout_and_root_check(swe, tmp_path):
    env = env_for(swe, tmp_path)
    repo = env.prepare()
    code, reason, _ = env.exec("sleep 5", timeout=0.5)
    assert reason == "timed out"
    with pytest.raises(ValueError):
        env.execute(tmp_path, "ls", open(os.devnull, "wb"), 5, threading.Event())
    env.close()


def test_strip_paths_and_pull_ref():
    patch = ("diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n"
             "diff --git a/tests/t.py b/tests/t.py\n--- a/tests/t.py\n+++ b/tests/t.py\n@@ -1 +1 @@\n-x\n+y\n")
    kept, dropped = strip_paths(patch, ["tests/t.py"])
    assert "src/a.py" in kept and "tests/t.py" not in kept and dropped == ["tests/t.py"]
    assert pull_ref("docker.io/swerebenchv2/a-b:12-abc@sha256:" + "1" * 64) == "docker.io/swerebenchv2/a-b@sha256:" + "1" * 64
    assert pull_ref("docker.io/ns/name@sha256:" + "2" * 64) == "docker.io/ns/name@sha256:" + "2" * 64
    with pytest.raises(ValueError):
        pull_ref("docker.io/ns/name:latest")
    assert selection.patch_files(patch) == ["src/a.py", "tests/t.py"]


def test_apptainer_command_lines(swe, tmp_path, monkeypatch):
    """The container flags agreed in the design note: no network, fresh writable sandbox for the agent,
    HOME=/root; grading in an overlay with a root-mapped namespace and read-only tests."""
    import bench.swe.taskenv as te
    root, rootfs, task = swe
    sif = tmp_path / "t.sif"
    sif.write_bytes(b"sif")
    calls = []

    def fake_run(argv, output, timeout, stopped=None, env=None, cwd=None):
        calls.append(argv)
        return 0, None

    def fake_unpack(self, dest):
        import shutil
        shutil.copytree(rootfs, dest, symlinks=True)

    monkeypatch.setattr(te, "run_process", fake_run)
    monkeypatch.setattr(te.TaskEnv, "_unpack", fake_unpack)
    env = TaskEnv(IID, sif, tmp_path / "scratch", root=root)
    env.prepare()
    env.exec("go test ./...")
    agent = calls[-1]
    assert agent[:6] == ["apptainer", "--silent", "exec", "--containall", "--cleanenv", "--no-home"]
    assert "--writable" in agent and agent[agent.index("--network") + 1] == "none" and "--fakeroot" not in agent
    assert agent[agent.index("--pwd") + 1] == "/demo" and "HOME=/root" in agent and agent[-2:] == ["-c", "go test ./..."]
    env.close()
    env.grade(None, out=tmp_path / "g", solution=root / "tasks" / IID / "solution")
    solve, test = calls[-2], calls[-1]
    for argv in (solve, test):
        assert "--overlay" in argv and "--fakeroot" in argv and "--ignore-fakeroot-command" in argv
        assert argv[argv.index("--network") + 1] == "none" and str(sif) in argv and "--writable" not in argv
    assert any(a.endswith(":/tests:ro") for a in test) and any(a.endswith(":/logs/verifier:rw") for a in test)
    assert any(a.endswith(":/solution:ro") for a in solve) and test[-2:] == ["bash", "/tests/test.sh"]


def test_run_task_with_a_scripted_model(swe, tmp_path):
    """bench.swe.run wires Local Coder to the task: edits land in the task repo, `run` goes through the task
    executor, no test command is given, and the patch is graded in a fresh container."""
    root, rootfs, task = swe
    fix = {"path": "calc.py", "old": "    return a - b\n\n\ndef sub", "new": "    return a + b\n\n\ndef sub"}
    probe = "python3 -c 'import calc; print(\"sum\", calc.add(2, 3))'"
    replies = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "calc.py"})}}]},
         "finish": "tool_calls"},
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "2", "type": "function", "function": {"name": "edit", "arguments": json.dumps(fix)}}]},
         "finish": "tool_calls"},
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "3", "type": "function", "function": {"name": "run", "arguments": json.dumps({"cmd": probe})}}]},
         "finish": "tool_calls"},
        {"message": {"role": "assistant", "content": "Fixed add()."}, "finish": "stop"},
        {"message": {"role": "assistant", "content": "Fixed add(); tests not run."}, "finish": "stop"},  # after the test nudge
    ]
    model = ScriptedModel(replies)
    out = tmp_path / "run"
    record = run_task(IID, out, root=root, model=model, runtime="local", rootfs=rootfs, scratch=tmp_path / "scratch")
    assert record["resolved"] is True and record["status"] in {"done", "unverified"} and record["test_command_given"] is False
    assert "return a + b" in (out / "patch.diff").read_text()
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    results = [e for e in events if e.get("type") == "tool_result"]
    assert any("sum 5" in json.dumps(e) for e in results)  # the command ran in the task repo through the executor
    assert "add() subtracts" in json.dumps(model.requests[0])
    assert (rootfs / "demo/calc.py").read_text() == BUG and not list((tmp_path / "scratch").glob("lc3swe-*/rootfs"))


def test_prune_removes_future_history(tmp_path):
    from bench.swe.build import hygiene, prune
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "a.txt").write_text("base\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD").strip()
    git(repo, "checkout", "-qb", "fix")
    (repo / "a.txt").write_text("the fix\n")
    git(repo, "commit", "-qam", "future fix")
    future = git(repo, "rev-parse", "HEAD").strip()
    git(repo, "tag", "v2")
    git(repo, "remote", "add", "origin", "https://example.invalid/r.git")
    git(repo, "checkout", "-q", base)
    before = hygiene(repo, base)
    assert before["head_is_base"] and not before["clean"] and before["commits_after_base"] == 1
    prune(repo)
    after = hygiene(repo, base)
    assert after["clean"], after
    assert subprocess.run(["git", "-C", str(repo), "cat-file", "-e", future], capture_output=True).returncode != 0
    assert (repo / "a.txt").read_text() == "base\n"


def test_finalize_quota_refill_and_freeze(tmp_path, monkeypatch):
    from bench.swe import finalize
    root, out = tmp_path / "swe", tmp_path / "splits"
    monkeypatch.setattr(finalize, "QUOTA", {lang: (2, 1, 1) for lang in finalize.LANGS})

    def cand(iid, split, rank, build=None, verdict=None, materialize=True):
        if materialize:
            folder = root / "tasks" / iid
            for f in finalize.TASK_FILES:
                (folder / f).parent.mkdir(parents=True, exist_ok=True)
                (folder / f).write_text(f"{iid} {f}\n")
            (folder / "task.json").write_text(json.dumps(dict(
                instance_id=iid, source="v2.1", repo="o/" + iid, created_at="2025-07-01", license="MIT",
                image="docker.io/x/y@sha256:" + "1" * 64, base_commit="b" * 40)))
        if build is not None:
            rec = dict(instance_id=iid, ok=build == "ok", sif_sha256="f" * 64, sif_bytes=1)
            if build != "ok":
                rec["error"] = build
            (root / "builds").mkdir(parents=True, exist_ok=True)
            (root / "builds" / f"{iid}.json").write_text(json.dumps(rec))
        if verdict is not None:
            (root / "validation").mkdir(parents=True, exist_ok=True)
            (root / "validation" / f"{iid}.json").write_text(json.dumps(dict(instance_id=iid, verdict=verdict)))
        return dict(instance_id=iid, language="python", split=split, rank=rank, wave=1, repo="o/" + iid)

    cands = [cand("s0", "search", 0, "ok", "ok"), cand("s1", "search", 1, "build_failed: 429"),
             cand("s2", "search", 2, "ok", "gold_flaky"), cand("s3", "search", 3, "ok", "ok"),
             cand("s4", "search", 4, "ok", "ok"), cand("g0", "gate", 0, "ok"),
             cand("t0", "test", 0, "ok", "empty_passes"), cand("t1", "test", 1, materialize=False),
             cand("t2", "test", 2, materialize=False), cand("f0", "fresh", 0, "ok", "gold_fails"),
             cand("f1", "fresh", 1, "ok", "ok")]
    root.mkdir(parents=True, exist_ok=True)
    (root / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands))

    report = finalize.main(["--root", str(root), "--out", str(out)])
    assert report["kept"]["search/python"] == 2 and report["pending"] == {"gate/python": 1}
    assert report["short"] == {"test/python": 1} and not out.exists()
    assert (root / "batches/refill-01.txt").read_text().split() == ["t1", "t2"]

    cand("g0", "gate", 0, "ok", "ok")
    cand("t1", "test", 1, "ok", "ok")
    report = finalize.main(["--root", str(root), "--out", str(out)])
    assert not report["short"] and not report["pending"]
    assert (out / "search.txt").read_text().split() == ["s0", "s3"]
    assert (out / "test.txt").read_text().split() == ["t1"] and (out / "fresh.txt").read_text().split() == ["f1"]
    dropped = (out / "dropped.tsv").read_text()
    assert "s1\tsearch\tpython\t1\tbuild: build_failed" in dropped and "validation: gold_flaky" in dropped
    assert "s4" not in dropped and "validation: empty_passes" in dropped and "validation: gold_fails" in dropped
    check = subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"] if sys.platform == "darwin"
                           else ["sha256sum", "-c", "SHA256SUMS"], cwd=out, capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr
    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert [r["instance_id"] for r in rows] == ["s0", "s3", "g0", "t1", "f1"]


def test_leaderboard_prelude_is_a_no_op_without_conda():
    r = subprocess.run(["bash", "-c", f"{selection.PRELUDE} && echo ran"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ran", r.stderr
