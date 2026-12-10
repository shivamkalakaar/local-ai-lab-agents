"""Run commands in a probed platform jail, or with cwd and static policy."""

import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .guard import clean_env


def python_dirs():
    """Folders the running Python needs: the venv, its base install, and the install named by the
    `home` line of pyvenv.cfg. Each is given as named and as resolved, because uv links
    cpython-3.12-<platform> -> cpython-3.12.x-<platform> and the venv's python goes through the link."""
    named = {Path(sys.prefix), Path(sys.base_prefix)}
    try:
        for line in (Path(sys.prefix) / "pyvenv.cfg").read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "home" and value.strip():
                named.add(Path(value.strip()).parent)
    except OSError:
        pass
    return {p for path in named for p in (path, path.resolve())}


def _jail_argv(root):
    # Include interpreter installations (symlinked and real) as well as the virtual environment.
    runtime = python_dirs()
    node = shutil.which("node")
    if node:
        runtime.add(Path(node).resolve().parent.parent)
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        q = lambda path: json.dumps(str(path))
        reads = " ".join(f"(subpath {q(p)})" for p in runtime | {root})
        profile = (
            "(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(deny file-read* (subpath {q(Path.home())}) (subpath "/content"))'
            f"(allow file-read* {reads})(allow file-write* (subpath {q(root)})"
            ' (literal "/dev/null") (subpath "/dev/fd"))'
            '(deny file-read* file-write* (subpath "/content/drive")'
            ' (regex #"/\\.env(\\.[^/]*)?$"))'
            '(deny file-write* (regex #"/\\.git(/|$)"))'
        )
        return ["/usr/bin/sandbox-exec", "-p", profile]
    if sys.platform == "linux" and shutil.which("bwrap"):
        argv = [shutil.which("bwrap"), "--unshare-all", "--die-with-parent", "--new-session"]
        for p in sorted(
            {Path("/usr"), Path("/bin"), Path("/sbin"), Path("/lib"), Path("/lib64"), Path("/etc"), *runtime}
        ):
            if p.is_dir() and p != Path("/") and not any(parent in runtime for parent in p.parents):
                argv.extend(["--ro-bind", str(p), str(p)])
        argv += [
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(root),
            str(root),
            "--chdir",
            str(root),
        ]
        # Hide workspace secrets and keep Git metadata read-only in the child.
        for directory, dirs, files in os.walk(root):
            for name in files:
                if name == ".env" or name.startswith(".env."):
                    argv += ["--ro-bind", "/dev/null", str(Path(directory) / name)]
            for d in [d for d in dirs if d in {".git", ".venv", "node_modules"}]:
                path = str(Path(directory) / d)
                argv += ["--ro-bind", path, path]
                dirs.remove(d)
        return argv
    return []


@functools.lru_cache(maxsize=32)
def jail(root):
    argv = _jail_argv(root)
    if argv:
        try:
            probe = subprocess.run(
                [*argv, "/bin/sh", "-c", "true"],
                cwd=root,
                env=clean_env(root),
                capture_output=True,
                timeout=5,
            )
            if probe.returncode == 0:
                return Path(argv[0]).name
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "none"


def execute(root, cmd, output, timeout, stopped):
    argv = _jail_argv(root) if jail(root) != "none" else []
    proc = subprocess.Popen(
        [*argv, "/bin/sh", "-c", cmd],
        cwd=root,
        env=clean_env(root),
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    end = time.monotonic() + timeout
    reason = None
    try:
        while proc.poll() is None:
            if stopped.is_set():
                reason = "stopped"
                break
            if time.monotonic() >= end:
                reason = "timed out"
                break
            stopped.wait(0.05)
    finally:
        # Also reap descendants left running after their original shell exited.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    return proc.returncode, reason
