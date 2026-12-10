"""C0 fixes: the jail finds the venv's Python through uv's symlinked folder, and --auto."""

import json
import os
import sys
import threading
from pathlib import Path

import pytest

from conftest import Script, batch, call, final
from coder import cli, sandbox
from coder.guard import clean_env

ENV_KEYS = {"PATH", "HOME", "LANG", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT",
            "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"}


def uv_venv(tmp_path, monkeypatch, base_through_link=True):
    """A venv whose base install is reached the way uv does it: cpython-3.12-<platform> is a link
    to cpython-3.12.8-<platform>, and pyvenv.cfg's home line goes through the link."""
    top = tmp_path.resolve()
    real = top / "uv" / "python" / "cpython-3.12.8-linux-x86_64-gnu"
    (real / "bin").mkdir(parents=True)
    link = real.with_name("cpython-3.12-linux-x86_64-gnu")
    link.symlink_to(real, target_is_directory=True)
    venv = top / "project" / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {link / 'bin'}\ninclude-system-site-packages = false\n")
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", str(link if base_through_link else real))
    return venv, link, real


@pytest.mark.parametrize("base_through_link", [True, False])
def test_python_dirs_has_symlinked_and_real_install(tmp_path, monkeypatch, base_through_link):
    venv, link, real = uv_venv(tmp_path, monkeypatch, base_through_link)
    assert sandbox.python_dirs() == {venv, link, real}


def test_bwrap_binds_symlinked_and_real_install(tmp_path, monkeypatch):
    venv, link, real = uv_venv(tmp_path, monkeypatch)
    root = tmp_path.resolve() / "workspace"
    root.mkdir()
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    argv = sandbox._jail_argv(root)
    binds = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--ro-bind"]
    assert {str(venv), str(link), str(real)} <= set(binds)
    assert "/" not in binds


def test_bwrap_skips_folder_whose_parent_is_bound(tmp_path, monkeypatch):
    top = tmp_path.resolve()
    (top / "py" / "bin").mkdir(parents=True)
    (top / "py" / "venv").mkdir()
    monkeypatch.setattr(sys, "prefix", str(top / "py" / "venv"))
    monkeypatch.setattr(sys, "base_prefix", str(top / "py"))
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else None)
    root = top / "workspace"
    root.mkdir()
    argv = sandbox._jail_argv(root)
    binds = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--ro-bind"]
    assert str(top / "py") in binds and str(top / "py" / "venv") not in binds


def test_clean_env_puts_venv_bin_first(tmp_path, monkeypatch):
    venv, _, _ = uv_venv(tmp_path, monkeypatch)
    root = tmp_path.resolve() / "workspace"
    root.mkdir()
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin", str(venv / "bin")]))
    monkeypatch.setenv("SYNTHETIC_TOKEN", "dummy")
    env = clean_env(root)
    assert set(env) == ENV_KEYS
    assert env["PATH"].split(os.pathsep) == [str(venv / "bin"), "/usr/bin", "/bin"]
    # A venv inside the workspace never goes on PATH.
    monkeypatch.setattr(sys, "prefix", str(root / ".venv"))
    assert env_path(root) == ["/usr/bin", "/bin", str(venv / "bin")]
    # Outside a venv, PATH is left as it was.
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    assert env_path(root) == ["/usr/bin", "/bin", str(venv / "bin")]


def env_path(root):
    return clean_env(root)["PATH"].split(os.pathsep)


def test_python_and_python3_find_the_venv_in_the_jail(tmp_path):
    """Runs a real command through this host's jail (sandbox-exec, bwrap, or none)."""
    root = tmp_path.resolve()
    with open(tmp_path / "out.txt", "wb") as out:
        code, reason = sandbox.execute(
            root,
            'python -c "import sys; print(sys.prefix)" && python3 -c "import sys; print(sys.prefix)"',
            out,
            60,
            threading.Event(),
        )
    text = (tmp_path / "out.txt").read_text()
    assert (code, reason) == (0, None), text
    assert [Path(line).resolve() for line in text.split()] == [Path(sys.prefix).resolve()] * 2


def fake_input(answers, asked):
    replies = iter(answers)

    def ask(prompt=""):
        asked.append(prompt)
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    return ask


@pytest.mark.parametrize("auto", [True, False])
def test_auto_skips_the_approval_prompt(tmp_path, monkeypatch, capsys, auto):
    root = tmp_path / "repo"
    root.mkdir()
    model = Script([batch(call("run", {"cmd": "echo auto-ok"})), final("Ran it.")])
    monkeypatch.setattr(cli, "Client", lambda url: model)
    asked = []
    answers = ["Say hi with echo."] if auto else ["Say hi with echo.", "n"]  # without --auto, the user says no
    monkeypatch.setattr("builtins.input", fake_input(answers, asked))
    flags = ["--auto"] if auto else []
    code = cli.main(["chat", *flags, "--workspace", str(root), "--state-dir", str(tmp_path / "state")])
    err = capsys.readouterr().err
    tool_output = [m["content"] for m in model.requests[-1][0] if m["role"] == "tool"]
    assert code == 0
    if auto:
        assert cli.AUTO_NOTICE in err
        assert not any(p.startswith("Run ") for p in asked)
        assert "Exit code 0" in tool_output[0] and "auto-ok" in tool_output[0]
    else:
        assert cli.AUTO_NOTICE not in err
        assert "Run 'echo auto-ok'? [y/N] " in asked
        assert "declined" in tool_output[0]


@pytest.mark.parametrize(
    "cmd, reason",
    [("rm -rf /", "deny rule"), ("cat .env", "protected path"), ("cat ../secret.txt", "outside the workspace")],
)
def test_auto_still_refuses_blocked_commands(tmp_path, monkeypatch, capsys, cmd, reason):
    root = tmp_path / "repo"
    root.mkdir()
    ran = []
    monkeypatch.setattr(sandbox, "execute", lambda *args: ran.append(args) or (0, None))
    model = Script([batch(call("run", {"cmd": cmd})), final("Stopped.")])
    monkeypatch.setattr(cli, "Client", lambda url: model)
    cli.main(["run-task", "--auto", "--json", "--workspace", str(root), "--state-dir", str(tmp_path / "state"),
              "Clean up."])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result = next(e for e in events if e["type"] == "tool_result" and e["name"] == "run")
    assert result["status"] != "ok" and reason in result["content"]
    assert not ran


def test_which_is_preapproved_so_the_agent_can_find_its_python():
    from coder.guard import preapproved
    assert preapproved("which python") and preapproved("which python3 pytest")
    assert not preapproved("which python; rm -rf x") and not preapproved("which $(echo python)")
