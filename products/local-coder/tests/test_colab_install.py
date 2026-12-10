"""Colab launcher regressions that do not require a runtime or downloads."""
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

from bench import colab_install
from bench.protocol import ROOT


def test_diagnose_notebook_finishes_with_unreachable_service(tmp_path, monkeypatch, capsys):
    def unexpected_mount(*args):
        pytest.fail("Diagnostics tried to mount Drive")
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=unexpected_mount)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(colab_install.platform, "freedesktop_os_release", lambda: {"VERSION_CODENAME": "jammy"})

    def curl(args, **kwargs):
        assert args[0] == "curl", "Diagnostics tried to start a full installation"
        bad = "raw.githubusercontent.com" in args[-1]
        return subprocess.CompletedProcess(args, 6 if bad else 0, "000" if bad else "200", "DNS failure" if bad else "")
    monkeypatch.setattr(subprocess, "run", curl)
    notebook = json.loads((ROOT/"notebooks/polyglot.ipynb").read_text())
    ns = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"]).replace("/content/", str(tmp_path)+"/")
            exec(compile(source, "<notebook>", "exec"), ns)
    assert ns["summary"]["mode"] == "diagnose"
    assert ns["summary"]["setup_checks"]["GitHub dataset"] == "DNS failure"
    assert "Skipped" in ns["summary"]["setup_checks"]["Python exercise"]
    assert "LOCAL_CODER_POLYGLOT" in capsys.readouterr().out


def test_setup_reuses_only_completed_matching_runtime(tmp_path, monkeypatch):
    src, cache, vendor, out = [tmp_path/name for name in ("src", "cache", "vendor", "drive")]
    venv = tmp_path/"venv"
    (venv/"bin").mkdir(parents=True)
    (venv/"bin/python").symlink_to(sys.executable)
    (vendor/".git").mkdir(parents=True)
    monkeypatch.setattr(colab_install.metadata, "version", lambda _: "0.13.0")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "")
    cfg = {"python_version": colab_install.platform.python_version()}
    installs = []

    def step(label, args, log, seconds):
        if "bench.setup" in args:
            installs.append(args)
            if len(installs) == 1:
                raise RuntimeError("temporary installation failure")
            (cache/"offline").touch()
            (cache/"toolchains.json").write_text("{}")

    monkeypatch.setattr(colab_install, "setup_step", step)
    def install(fingerprint):
        colab_install.install_toolchains(cfg, src, vendor, cache, venv, out, fingerprint)
    with pytest.raises(RuntimeError, match="temporary"):
        install("freeze-a")
    assert not (cache/"colab-setup-ready.json").exists()
    install("freeze-a")
    install("freeze-a")
    assert len(installs) == 2
    install("freeze-b")
    assert len(installs) == 3


def test_setup_step_shows_failures_and_bounds_quiet_commands(tmp_path, capsys):
    log = tmp_path/"step.log"
    with pytest.raises(RuntimeError, match="example failed"):
        colab_install.setup_step("example", [sys.executable, "-c", "print('fixture output'); exit(3)"], log, 5)
    assert "fixture output" in log.read_text() and "fixture output" in capsys.readouterr().out
    with pytest.raises(TimeoutError, match="example exceeded"):
        colab_install.setup_step("example", [sys.executable, "-c", "import time; time.sleep(10)"], log, .1)
