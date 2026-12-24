"""One SWE task in an Apptainer image: an agent workspace, command execution, the diff, and grading.

Runtimes (checked on FarmShare CPU nodes, LC3-b design note sections 3-4):
- Agent: the task SIF unpacked to a fresh sandbox on node-local disk. File tools act directly on the host folder
  <rootfs><workdir>. Commands run as our own uid with HOME=/root (the images keep toolchain caches under /root),
  `--containall --cleanenv --no-home --writable --net --network none`.
- Grade: never the agent's container. A fresh container from the same SIF with an empty `--overlay` directory and a
  root-mapped user namespace (`--fakeroot --ignore-fakeroot-command`: uid 0 as in Docker; plain --fakeroot preloads
  the host's libfakeroot, which fails on images with glibc < 2.38). The task's own Harbor scripts run unchanged:
  solution/solve.sh applies the candidate patch (bound as /solution/gold.patch), tests/test.sh restores the test
  files, applies the hidden test patch, runs the test command and parses the log; grade.py is run again on the host.
  Tests and patches are bind-mounted read-only only for grading, and the network is off.
- "local": no container and no isolation, for offline tests only. Container paths in the Harbor scripts are
  rewritten to host folders.
"""
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from .common import load_task, task_dir

ROOT_MAPPED = ("--fakeroot", "--ignore-fakeroot-command")
BASE = ("exec", "--containall", "--cleanenv", "--no-home")
NO_NET = ("--net", "--network", "none")


def _git(repo, *args, check=True, text=True, **kw):
    return subprocess.run(["git", "-c", "safe.directory=*", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args],
                          capture_output=True, text=text, check=check, **kw)


def _rmtree(path):
    path = Path(path)
    if path.exists():
        subprocess.run(["chmod", "-R", "u+w", str(path)], capture_output=True)
        shutil.rmtree(path, ignore_errors=True)


def run_process(argv, output, timeout, stopped=None, env=None, cwd=None):
    """Run argv with merged output into a binary file object; kill the whole process group on timeout or stop.
    Returns (exit code, reason or None)."""
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                            start_new_session=True, env=env, cwd=cwd)
    end, reason = time.monotonic() + timeout, None
    stopped = stopped or threading.Event()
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
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    return proc.returncode, reason


def strip_paths(patch, paths):
    """Drop the file sections of a git patch that touch any of `paths` (test files are restored at grading anyway).
    Returns (patch, dropped paths)."""
    paths, kept, dropped, section = set(paths), [], [], []

    def flush():
        if section:
            m = re.match(r"diff --git a/(.+?) b/(.+)$", section[0])
            touched = set(m.groups()) if m else set()
            if touched & paths or any(p.startswith(".local-coder/") for p in touched):
                dropped.extend(sorted(touched))
            else:
                kept.extend(section)

    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            flush()
            section = [line]
        elif section:
            section.append(line)
        else:
            kept.append(line)
    flush()
    return "".join(kept), sorted(set(dropped))


class TaskEnv:
    def __init__(self, task, sif=None, scratch=None, *, runtime="apptainer", rootfs=None, root=None,
                 apptainer="apptainer", root_mapped_agent=False):
        """task: an instance id or a task record (task.json). sif: the task image (apptainer runtime).
        scratch: node-local folder for sandboxes and overlays. rootfs: a pristine root folder (local runtime)."""
        self.task = load_task(task, root) if isinstance(task, str) else dict(task)
        self.dir = Path(self.task["dir"]) if "dir" in self.task else task_dir(self.task["instance_id"], root)
        self.runtime, self.apptainer = runtime, apptainer
        self.sif = Path(sif) if sif else None
        self.pristine = Path(rootfs) if rootfs else None
        self.scratch = Path(scratch or tempfile.gettempdir()) / f"lc3swe-{self.task['instance_id']}-{uuid.uuid4().hex[:8]}"
        self.root_mapped_agent = root_mapped_agent
        self.rootfs = self.repo = None
        if runtime not in ("apptainer", "local"):
            raise ValueError(f"Unknown runtime {runtime!r}.")
        if runtime == "apptainer" and not (self.sif and self.sif.is_file()):
            raise FileNotFoundError(f"Missing SIF for {self.task['instance_id']}: {self.sif}")
        if runtime == "local" and not (self.pristine and self.pristine.is_dir()):
            raise FileNotFoundError("The local runtime needs a pristine rootfs folder.")

    # ---- agent workspace ------------------------------------------------------------------------------------
    def _unpack(self, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.runtime == "local":
            shutil.copytree(self.pristine, dest, symlinks=True)
        else:
            subprocess.run([self.apptainer, "build", "--sandbox", str(dest), str(self.sif)], check=True,
                           capture_output=True)

    def prepare(self):
        """A fresh agent workspace. Returns the host path of the repository (file tools act here)."""
        self.close()
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.rootfs = self.scratch / "rootfs"
        self._unpack(self.rootfs)
        self.repo = self.rootfs / self.task["workdir"].lstrip("/")
        head = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        if head != self.task["base_commit"]:
            raise RuntimeError(f"HEAD {head} is not base_commit {self.task['base_commit']}.")
        exclude = self.repo / ".git/info/exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open("a") as fh:
            fh.write("\n/.local-coder/\n")
        self.baseline_dirty = _git(self.repo, "status", "--porcelain").stdout.splitlines()
        (self.scratch / "work").mkdir(exist_ok=True)
        return self.repo

    def _wrap(self, cmd):
        env = {"HOME": "/root", **self.task.get("env", {})}
        prelude = self.task.get("shell_prelude") or ""
        script = f"{prelude} && {cmd}" if prelude else cmd
        return ["env", *(f"{k}={v}" for k, v in env.items()), "bash", "-c", script]

    def execute(self, root, cmd, output, timeout, stopped):
        """Local Coder's command-executor signature: (root, cmd, output, timeout, stopped) -> (code, reason)."""
        if self.repo is None:
            raise RuntimeError("Call prepare() first.")
        if Path(root).resolve() != self.repo.resolve():
            raise ValueError("The executor only runs in this task's repository.")
        if self.runtime == "local":
            env = dict(os.environ, HOME=str(self.scratch / "home"), **self.task.get("env", {}))
            Path(env["HOME"]).mkdir(exist_ok=True)
            prelude = self.task.get("shell_prelude") or ""
            return run_process(["bash", "-c", f"{prelude} && {cmd}" if prelude else cmd], output, timeout, stopped,
                               env=env, cwd=self.repo)
        # --silent: Apptainer warnings (e.g. "Skipping mount /etc/localtime") would otherwise land in the agent's output.
        argv = [self.apptainer, "--silent", *BASE, "--writable", *(ROOT_MAPPED if self.root_mapped_agent else ()), *NO_NET,
                "--workdir", str(self.scratch / "work"), "--pwd", self.task["workdir"], str(self.rootfs),
                *self._wrap(cmd)]
        return run_process(argv, output, timeout, stopped)

    def exec(self, cmd, timeout=120):
        """Run one shell command in the agent container. Returns (exit code, reason, output text)."""
        with tempfile.TemporaryFile() as log:
            code, reason = self.execute(self.repo, cmd, log, timeout, None)
            log.seek(0)
            return code, reason, log.read().decode(errors="replace")

    def diff(self):
        """The agent's change against base_commit, new files included (Local Coder's outputs folder excluded)."""
        _git(self.repo, "add", "-A", "-N", ".")
        return _git(self.repo, "diff", "--binary", "--no-color", "--no-ext-diff", self.task["base_commit"]).stdout

    def close(self):
        _rmtree(self.scratch)
        self.rootfs = self.repo = None

    # ---- grading ---------------------------------------------------------------------------------------------
    def grade(self, patch, *, out=None, timeout=2700, solution=None):
        """Grade a patch in a fresh container (never the agent's). patch=None or "" grades the unchanged repo.
        solution: a folder holding solve.sh and gold.patch (validation passes the task's own solution/).
        Returns a dict with resolved (host grade.py), the container's reward, test counts and timings."""
        out = Path(out or (self.scratch.parent / f"{self.scratch.name}-grade-{uuid.uuid4().hex[:6]}"))
        out.mkdir(parents=True, exist_ok=True)
        g = Path(tempfile.mkdtemp(prefix="g-", dir=self.scratch.parent if self.scratch.parent.exists() else None))
        result = {"instance_id": self.task["instance_id"]}
        try:
            verifier, work = g / "verifier", g / "work"
            verifier.mkdir()
            work.mkdir()
            dropped = []
            if solution is None and patch:
                patch, dropped = strip_paths(patch, self.task.get("test_files", []))
                solution = g / "solution"
                solution.mkdir()
                shutil.copy(self.dir / "solution/solve.sh", solution / "solve.sh")
                (solution / "gold.patch").write_text(patch)
            result["stripped_paths"] = dropped
            t0 = time.monotonic()
            fresh = self._fresh(g)
            result["prepare_s"] = round(time.monotonic() - t0, 1)
            if solution is not None:
                with (out / "solve.log").open("wb") as log:
                    code, reason = self._grade_run(fresh, g, "/solution/solve.sh", {Path(solution): "/solution"},
                                                   log, 600)
                result.update(apply_rc=code, apply_reason=reason)
                if code != 0:
                    result.update(resolved=False, status="patch_apply_failed")
                    return result
            t0 = time.monotonic()
            with (out / "test.out").open("wb") as log:
                code, reason = self._grade_run(fresh, g, "/tests/test.sh",
                                               {self.dir / "tests": "/tests", verifier: "/logs/verifier"}, log, timeout)
            result.update(test_rc=code, test_reason=reason, test_s=round(time.monotonic() - t0, 1))
            for f in verifier.iterdir():
                shutil.copy(f, out / f.name)
            reward = (verifier / "reward.txt").read_text().strip() if (verifier / "reward.txt").exists() else None
            result["reward_container"] = reward
            text = (out / "test.out").read_text(errors="replace")
            result["test_patch_failed"] = "TEST_PATCH_APPLY_FAILED" in text
            log = verifier / "test_output.log"
            if log.is_file() and log.stat().st_size:
                host = subprocess.run([sys.executable, "-I", "-S", str(self.dir / "tests/grade.py"),
                                       str(self.dir / "tests/config.json"), str(log), str(out / "host-report.json")],
                                      capture_output=True, text=True)
                (out / "host-grade.out").write_text(host.stdout + host.stderr)
                result["resolved"] = host.returncode == 0
                try:
                    report = json.loads((out / "host-report.json").read_text())
                    result["f2p"] = [sum(report["fail_to_pass"].values()), len(report["fail_to_pass"])]
                    result["p2p"] = [sum(report["pass_to_pass"].values()), len(report["pass_to_pass"])]
                except (OSError, ValueError, KeyError):
                    pass
                result["status"] = "resolved" if result["resolved"] else "unresolved"
            else:
                result.update(resolved=False, status="no_test_log")
            if reward is not None and result.get("resolved") is not None and (reward == "1") != result["resolved"]:
                result["grader_disagreement"] = True
            return result
        finally:
            _rmtree(g)
            (out / "grade.json").write_text(json.dumps(result, indent=1) + "\n")

    def _fresh(self, g):
        if self.runtime == "local":
            rootfs = g / "rootfs"
            shutil.copytree(self.pristine, rootfs, symlinks=True)
            return rootfs
        overlay = g / "overlay"
        overlay.mkdir()
        return overlay

    def _grade_run(self, fresh, g, script, binds, log, timeout):
        env_words = [f"{k}={v}" for k, v in {"HOME": "/root", **self.task.get("env", {})}.items()]
        if self.runtime == "local":
            return self._local_script(fresh, g, script, binds, log, timeout)
        argv = [self.apptainer, *BASE, *ROOT_MAPPED, *NO_NET, "--overlay", str(fresh), "--workdir", str(g / "work"),
                "--pwd", self.task["workdir"]]
        for host, dest in binds.items():
            argv += ["-B", f"{host}:{dest}:{'rw' if dest == '/logs/verifier' else 'ro'}"]
        argv += [str(self.sif), "env", *env_words, "bash", script]
        return run_process(argv, log, timeout)

    def _local_script(self, rootfs, g, script, binds, log, timeout):
        """Offline tests only: run a Harbor script on the host with its container paths rewritten."""
        tmp = g / "work" / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        wd = self.task["workdir"]
        mapping = {dest: str(host) for host, dest in binds.items()}
        mapping["/tmp/"] = str(tmp) + "/"
        mapping[f"WORKDIR={wd}"] = f"WORKDIR={shlex.quote(str(rootfs / wd.lstrip('/')))}"
        text = Path(next(h for h, d in binds.items() if script.startswith(d + "/"))).joinpath(
            script.split("/", 2)[2]).read_text()
        pattern = "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
        text = re.sub(pattern, lambda m: mapping[m.group(0)], text)  # one pass: inserted paths are not rewritten
        local = g / "work" / Path(script).name
        local.write_text(text)
        shim = g / "work" / "bin"
        shim.mkdir(exist_ok=True)
        if not shutil.which("timeout"):  # macOS has no timeout(1); the limit is enforced by run_process instead
            (shim / "timeout").write_text('#!/bin/bash\nwhile [[ "$1" == -* ]]; do shift; [[ "$1" =~ ^[0-9]+$ ]] && shift; done\n'
                                          'shift\nexec "$@"\n')
            (shim / "timeout").chmod(0o755)
        env = dict(os.environ, PATH=f"{shim}:{os.environ.get('PATH', '')}", HOME=str(g / "work"),
                   **self.task.get("env", {}))
        return run_process(["bash", str(local)], log, timeout, env=env)
