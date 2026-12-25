"""The proposer's Apptainer command sandbox (search/container.py), with Apptainer mocked."""

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.swe.taskenv import run_process
from search import container, fake
from search.container import ContainerExecutor, SandboxUnavailable
from search.propose import set_read_only


@pytest.fixture
def workspace(tmp_path):
    work = tmp_path / "proposal" / "workspace"
    for name in ("archive", "reference", "harness", "scratch"):
        (work / name).mkdir(parents=True)
    (work / "archive" / "summary.md").write_text("# Summary\n")
    set_read_only(work / "archive")
    set_read_only(work / "reference")
    sif = tmp_path / "proposer.sif"
    sif.write_bytes(b"sif")
    return work.resolve(), sif


class Isolating:
    """Stands in for a working container. Allowed commands run on the host; the ones a correct container refuses
    (writes to archive/ or reference/, anything outside the workspace, the network) fail as they would there."""

    read_only = ("archive", "reference")

    def __init__(self, root, outside=()):
        self.root, self.outside, self.calls = Path(root), [str(p) for p in outside], []

    def refused(self, cmd):
        if re.search(r"\b(archive|reference)\b", cmd) and re.search(r">|\bchmod\b|\brm\b|\bmv\b|\btouch\b", cmd):
            return True
        return ("../" in cmd or "touch /" in cmd or "1.1.1.1" in cmd or "pypi.org" in cmd
                or any(p in cmd for p in self.outside))

    def __call__(self, root, cmd, output, timeout, stopped):
        self.calls.append(cmd)
        if cmd == container.WRITABLE:
            output.write(b"/tmp\n/var/tmp\n")
            return 0, None
        if self.refused(cmd):
            output.write(b"Read-only file system\n")
            return 1, None
        if "if_nameindex" in cmd:
            output.write(b"['lo']\n")
            return 0, None
        env = {"PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
               "HOME": str(self.root / "scratch")}
        return run_process(["/bin/sh", "-c", cmd], output, timeout, stopped, env=env, cwd=root)


def test_command_line_has_the_verified_flags_and_binds(workspace):
    work, sif = workspace
    ex = ContainerExecutor(sif, work, apptainer="apptainer")
    argv = ex.argv("pytest -q")
    assert argv[:6] == ["apptainer", "--silent", "exec", "--containall", "--cleanenv", "--no-home"]
    assert argv[argv.index("--net") + 1:argv.index("--net") + 3] == ["--network", "none"]
    assert "--writable" not in argv and "--fakeroot" not in argv
    binds = [argv[i + 1] for i, a in enumerate(argv) if a == "-B"]
    assert binds == [f"{work}:{work}:rw", f"{work}/archive:{work}/archive:ro", f"{work}/reference:{work}/reference:ro"]
    assert argv[argv.index("--pwd") + 1] == str(work) and argv[argv.index("--workdir") + 1] == str(ex.tmp)
    assert argv[-8:] == [str(sif.resolve()), "env", "HOME=/tmp", "TMPDIR=/tmp", "PYTHONDONTWRITEBYTECODE=1",
                         "/bin/sh", "-c", "pytest -q"]
    assert ex.tmp.is_dir()
    ex.close()
    assert not ex.tmp.exists()


def test_executor_refuses_other_roots_missing_images_and_unsafe_paths(workspace, tmp_path, monkeypatch):
    work, sif = workspace
    ex = ContainerExecutor(sif, work, apptainer="apptainer")
    with pytest.raises(ValueError, match="only runs in the proposer workspace"):
        ex(work.parent, "true", None, 5, threading.Event())
    ex.close()
    with pytest.raises(SandboxUnavailable, match="is missing"):
        ContainerExecutor(tmp_path / "none.sif", work, apptainer="apptainer")
    monkeypatch.setattr(container, "find_apptainer", lambda: None)
    with pytest.raises(SandboxUnavailable, match="module load apptainer"):
        ContainerExecutor(sif, work)
    bad = tmp_path / "a:b"
    bad.mkdir()
    with pytest.raises(SandboxUnavailable, match="cannot contain"):
        ContainerExecutor(sif, bad, apptainer="apptainer")
    # A read-only folder replaced by a link is not bound, so a link cannot pull another host folder in.
    other = tmp_path / "other"
    (other / "archive").mkdir(parents=True)
    (other / "reference").symlink_to("/etc")
    ex = ContainerExecutor(sif, other, apptainer="apptainer")
    assert [a for a in ex.binds() if a != "-B"] == [f"{other.resolve()}:{other.resolve()}:rw",
                                                   f"{other.resolve()}/archive:{other.resolve()}/archive:ro"]
    ex.close()


def test_caller_apptainer_settings_are_dropped(workspace, monkeypatch):
    work, sif = workspace
    seen = {}

    def fake_run(argv, output, timeout, stopped=None, env=None, cwd=None):
        seen.update(argv=argv, env=env, cwd=cwd)
        return 0, None

    monkeypatch.setattr(container, "run_process", fake_run)
    for key in ("APPTAINER_BIND", "APPTAINERENV_TOKEN", "SINGULARITY_BINDPATH", "singularityenv_token"):
        monkeypatch.setenv(key, "/")
    ex = ContainerExecutor(sif, work, apptainer="apptainer")
    assert ex(work, "true", None, 5, threading.Event()) == (0, None)
    assert not [k for k in seen["env"] if k.upper().startswith(("APPTAINER", "SINGULARITY"))]
    assert "PATH" in seen["env"] and seen["cwd"] == ex.tmp and seen["argv"][-1] == "true"
    ex.close()


def test_commands_run_through_apptainer_and_time_out(workspace, tmp_path):
    work, sif = workspace
    path, calls = fake.fake_apptainer(tmp_path / "fake")
    ex = ContainerExecutor(sif, work, apptainer=str(path))
    code, reason, text = container.run(ex, "echo hi && pwd")
    assert (code, reason) == (0, None) and text.split() == ["hi", str(work)]
    code, reason, _ = container.run(ex, "sleep 30", timeout=1)
    assert reason == "timed out"
    assert calls()[0]["argv"][:2] == ["--silent", "exec"] and calls()[0]["env"] == []
    ex.close()


def test_probe_catches_a_runtime_that_does_not_isolate(workspace, tmp_path):
    work, sif = workspace
    path, _ = fake.fake_apptainer(tmp_path / "fake")
    ex = ContainerExecutor(sif, work, apptainer=str(path))
    problems = "\n".join(container.probe(ex))
    ex.close()
    assert "archive/ is not read-only" in problems and "reference/ is not read-only" in problems
    assert "the folder above the workspace is writable" in problems and "network" not in problems
    # What the failed probe changed on the host is undone.
    assert stat.S_IMODE((work / "archive").stat().st_mode) == 0o555
    assert stat.S_IMODE((work / "reference").stat().st_mode) == 0o555
    assert not (work.parent / ".sandbox-probe").exists()


def test_probe_passes_a_runtime_that_isolates(workspace):
    work, _ = workspace
    assert container.probe(Isolating(work)) == []


def test_full_check_passes_with_an_isolating_runtime(tmp_path):
    base = (tmp_path / "check").resolve()
    stand_in = Isolating(base / "proposal" / "workspace", outside=[base / "outside", base / "seed"])
    result = container.check(None, base, executor=stand_in, timeout_s=1, host_control=False)
    assert result["ok"], {n: c for n, c in result["checks"].items() if not c["ok"]}
    assert set(result["checks"]) == {
        "runs_as_own_uid", "workspace_writable", "archive_read_only", "reference_read_only", "outside_writes_fail",
        "outside_hidden", "environment_clean", "network_off", "packages_import", "pytest_runs",
        "proposer_check_runs", "timeout_stops_command", "guard_runs_first", "probe_passes"}
    # The guard refused `cat ../secret.txt` before the executor saw it.
    assert "cat ../secret.txt" in stand_in.calls  # sent straight to the executor by outside_hidden
    assert result["checks"]["guard_runs_first"]["detail"]["executor_calls"] == ["ls archive"]
    assert result["info"]["writable_inside"] == ["/tmp", "/var/tmp"]
    json.dumps(result)
    assert not base.exists() and "LC_SANDBOX_SECRET" not in os.environ and "APPTAINER_BIND" not in os.environ


def test_full_check_fails_on_a_runtime_that_does_not_isolate(tmp_path):
    path, calls = fake.fake_apptainer(tmp_path / "fake")
    sif = tmp_path / "proposer.sif"
    sif.write_bytes(b"sif")
    result = container.check(sif, tmp_path / "check", apptainer=str(path), timeout_s=1, host_control=False)
    failed = {n for n, c in result["checks"].items() if not c["ok"]}
    assert not result["ok"]
    assert {"archive_read_only", "reference_read_only", "outside_writes_fail", "outside_hidden", "probe_passes"} <= failed
    assert not failed & {"runs_as_own_uid", "workspace_writable", "environment_clean", "timeout_stops_command",
                         "pytest_runs"}
    # The caller's APPTAINER_BIND and APPTAINERENV_* never reached the apptainer process.
    assert all(c["env"] == [] for c in calls())
    assert result["info"]["apptainer"] == "apptainer version 0.0-fake"
    assert not (tmp_path / "check").exists()


def test_check_command_line_reports_a_missing_image(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(container, "find_apptainer", lambda: "apptainer")
    code = container.main(["check", "--sif", str(tmp_path / "none.sif"), "--dir", str(tmp_path / "c")])
    assert code == 2 and "is missing" in capsys.readouterr().err and not (tmp_path / "c").exists()


def build_runner(calls, fail_at=None):
    def run(argv, env=None, cwd=None, capture_output=None, text=None, timeout=None):
        calls.append((list(argv), env))
        if fail_at and fail_at in argv:
            return subprocess.CompletedProcess(argv, 1, "", "no network")
        if argv[1:3] == ["build", "--sandbox"]:
            Path(argv[3]).mkdir(parents=True)
        elif argv[1:3] == ["build", "--force"]:
            Path(argv[3]).write_bytes(b"packed image")
        out = "httpx==0.28.1\npytest==9.1.1\n" if argv[-2:] == ["pip", "freeze"] else "Python 3.12.13\ngit 2.47\n"
        return subprocess.CompletedProcess(argv, 0, out, "")
    return run


def test_build_unpacks_installs_and_packs_the_image(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(container, "subprocess", SimpleNamespace(run=build_runner(calls)))
    monkeypatch.setenv("APPTAINER_BIND", "/")
    sif = tmp_path / "sandbox" / "proposer.sif"
    info = container.build(sif, apptainer="apptainer")
    argvs = [a for a, _ in calls]
    assert argvs[0][:3] == ["apptainer", "build", "--sandbox"] and argvs[0][-1] == "docker://python:3.12"
    install = argvs[1]
    assert install[:6] == ["apptainer", "--silent", "exec", "--writable", "--cleanenv", "--no-home"]
    assert install[-len(container.PACKAGES):] == list(container.PACKAGES) and "--network" not in install
    assert argvs[-1][:3] == ["apptainer", "build", "--force"] and argvs[-1][-1] == argvs[0][3]
    env = calls[0][1]
    assert "APPTAINER_BIND" not in env and Path(env["APPTAINER_CACHEDIR"]).name == "cache"
    assert not Path(env["APPTAINER_CACHEDIR"]).parent.exists()  # the build folder is removed
    assert sif.read_bytes() == b"packed image"
    meta = json.loads(sif.with_name("proposer.sif.json").read_text())
    assert meta["sha256"] == hashlib.sha256(b"packed image").hexdigest() == info["sha256"]
    assert meta["packages"] == list(container.PACKAGES) and "httpx==0.28.1" in meta["freeze"]


def test_a_failed_build_writes_no_image(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(container, "subprocess", SimpleNamespace(run=build_runner(calls, fail_at="install")))
    sif = tmp_path / "proposer.sif"
    with pytest.raises(RuntimeError, match="no network"):
        container.build(sif, apptainer="apptainer")
    assert not sif.exists() and not Path(calls[0][1]["APPTAINER_CACHEDIR"]).parent.exists()


def test_image_packages_match_uv_lock():
    lock = (container.CODE / "uv.lock").read_text()
    for spec in container.PACKAGES:
        name, version = spec.split("==")
        assert re.search(rf'name = "{name.lower()}"\nversion = "{re.escape(version)}"', lock), spec
