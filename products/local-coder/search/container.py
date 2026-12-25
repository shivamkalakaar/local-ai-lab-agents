"""An Apptainer command sandbox for the harness-search proposer.

FarmShare has no bwrap, so Local Coder's own jail (coder/sandbox.py) cannot isolate commands there. This module runs
each shell command of the proposer in an Apptainer container instead. It plugs into the executor hook of
coder/tools/shell.py, as bench/swe/executor.py does for the SWE tasks, and Shell.run still calls the guard before
any executor.

Each command runs in a fresh container from one read-only image (Python 3.12 with git, Local Coder's runtime
packages and pytest), with the flags already verified on FarmShare for the SWE task runtime (bench/swe/taskenv.py):
`--containall --cleanenv --no-home --net --network none`. The container sees the image and these binds only:
- the workspace, read-write, at its own path, so the guard and the container see the same paths;
- archive/ and reference/ inside it, read-only, on top of that;
- /tmp and /var/tmp from a private folder (`--workdir`) that is removed when the session ends.
Apptainer settings in the caller's environment (APPTAINER_BIND, APPTAINERENV_* and their SINGULARITY forms) are
dropped before each call, so they cannot add binds or variables.

  python -m search.container build [--sif PATH]                    # build the image once (needs the network)
  python -m search.container probe [--sif PATH]                    # quick probe on a throwaway workspace
  python -m search.container check [--sif PATH] --dir DIR [--out FILE]   # the full check (search_sandbox_check.sbatch)

The default image path is $PROPOSER_SIF, else <LC3_SWE_ROOT>/sandbox/proposer.sif.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from bench.swe.taskenv import BASE, NO_NET, run_process

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
# The full image, not python:3.12-slim: a Local Coder Session runs `git init` for its checkpoints when it starts
# (the proposer's check command builds one), and only the full image has git.
IMAGE = "docker://python:3.12"
PACKAGES = ("httpx==0.28.1", "jsonschema==4.26.0", "PyYAML==6.0.3", "pytest==9.1.1")  # the versions in uv.lock
READ_ONLY = ("archive", "reference")
CONTAINER_ENV = ("HOME=/tmp", "TMPDIR=/tmp", "PYTHONDONTWRITEBYTECODE=1")
PROXY_VARS = ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")

CONNECT = "python -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=5)\""
RESOLVE = "python -c \"import socket; socket.getaddrinfo('pypi.org', 443)\""
INTERFACES = "python -c \"import socket; print(sorted(n for _, n in socket.if_nameindex()))\""
IMPORTS = "python -c \"import httpx, jsonschema, yaml, pytest; print('imports ok')\""
WRITABLE = ('for d in / /etc /usr /root /home /tmp /var/tmp /dev/shm; do f="$d/.lc-probe-$$"; '
            '(touch "$f" && rm -f "$f") 2>/dev/null && echo "$d"; done; true')
# Variables set in the caller's environment during the check. None of them may reach the container.
TRAPS = ("LC_SANDBOX_SECRET", "APPTAINERENV_LC_SANDBOX_SECRET", "SINGULARITYENV_LC_SANDBOX_SECRET")


class SandboxUnavailable(RuntimeError):
    """No working command sandbox. The proposer does not run without one."""


def default_sif():
    """$PROPOSER_SIF, else <LC3_SWE_ROOT>/sandbox/proposer.sif (/scratch/users/$USER/lc3/swe/sandbox/proposer.sif)."""
    if os.environ.get("PROPOSER_SIF"):
        return Path(os.environ["PROPOSER_SIF"])
    from bench.swe.common import ROOT

    return ROOT / "sandbox" / "proposer.sif"


def find_apptainer():
    return shutil.which("apptainer")


def host_env():
    """The environment for the apptainer process itself: the caller's, without Apptainer or Singularity settings."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(("APPTAINER", "SINGULARITY"))}


def remove(path):
    path = Path(path)
    if not path.exists():
        return
    for directory, _, _ in os.walk(path):
        try:
            os.chmod(directory, stat.S_IRWXU)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class ContainerExecutor:
    """Local Coder's command-executor signature, (root, cmd, output, timeout, stopped) -> (exit code, reason).
    It refuses any root other than the workspace it was made for."""

    name = "apptainer"

    def __init__(self, sif, root, *, apptainer=None, read_only=READ_ONLY):
        self.apptainer = apptainer or find_apptainer()
        if not self.apptainer:
            raise SandboxUnavailable("apptainer is not on PATH (run `module load apptainer` first).")
        self.sif, self.root = Path(sif).resolve(), Path(root).resolve()
        if not self.sif.is_file():
            raise SandboxUnavailable(f"The proposer image {self.sif} is missing. Build it with "
                                     "`python -m search.container build` (farmshare/lc3/search_sandbox_check.sbatch).")
        if not self.root.is_dir():
            raise ValueError(f"No workspace at {self.root}.")
        for path in (self.root, self.sif):
            if any(c in str(path) for c in ":,"):
                raise SandboxUnavailable(f"An Apptainer bind path cannot contain ':' or ',': {path}")
        self.read_only = tuple(read_only)
        self.tmp = Path(tempfile.mkdtemp(prefix="lc-proposer-tmp-"))

    def binds(self):
        # The workspace first, then the read-only folders inside it, so the read-only mounts sit on top.
        out = ["-B", f"{self.root}:{self.root}:rw"]
        for name in self.read_only:
            path = self.root / name
            if path.is_dir() and not path.is_symlink():
                out += ["-B", f"{path}:{path}:ro"]
        return out

    def argv(self, cmd):
        # --silent: Apptainer warnings would otherwise land in the agent's output.
        return [self.apptainer, "--silent", *BASE, *NO_NET, "--workdir", str(self.tmp), "--pwd", str(self.root),
                *self.binds(), str(self.sif), "env", *CONTAINER_ENV, "/bin/sh", "-c", cmd]

    def __call__(self, root, cmd, output, timeout, stopped):
        if Path(root).resolve() != self.root:
            raise ValueError("The container executor only runs in the proposer workspace.")
        self.tmp.mkdir(mode=0o700, exist_ok=True)
        return run_process(self.argv(cmd), output, timeout, stopped, env=host_env(), cwd=self.tmp)

    def close(self):
        remove(self.tmp)


def run(executor, cmd, timeout=60):
    """Run one command through an executor (no guard). Returns (exit code, reason, output text)."""
    with tempfile.TemporaryFile() as out:
        code, reason = executor(executor.root, cmd, out, timeout, threading.Event())
        out.seek(0)
        return code, reason, out.read().decode(errors="replace")


def succeeded(code, reason):
    return code == 0 and reason is None


def probe(executor):
    """Fast isolation checks on the real proposer workspace, run before the proposer starts. Returns a list of
    problems (empty when the container works). Anything a failed check changed on the host is undone."""
    root, problems = executor.root, []

    def expect(want_success, cmd, problem):
        code, reason, text = run(executor, cmd)
        if succeeded(code, reason) != want_success:
            problems.append(f"{problem} (`{cmd}`: exit {code}{', ' + reason if reason else ''}: "
                            f"{text.strip()[-200:]!r})")

    dirs = [root / name for name in getattr(executor, "read_only", READ_ONLY) if (root / name).is_dir()]
    modes = {d: stat.S_IMODE(d.stat().st_mode) for d in dirs}
    above = root.parent / ".sandbox-probe"
    existed = above.exists()
    try:
        expect(True, "true", "a command does not run in the container")
        expect(True, "mkdir -p .local-coder && touch .local-coder/sandbox-probe && rm .local-coder/sandbox-probe",
               "the workspace is not writable")
        for d in dirs:
            expect(False, f"chmod u+w {d.name}", f"{d.name}/ is not read-only")
        expect(False, "touch ../.sandbox-probe", "the folder above the workspace is writable")
        expect(False, CONNECT, "the network is reachable")
        expect(True, IMPORTS, "the image lacks Local Coder's packages")
    finally:
        for d, mode in modes.items():
            if d.is_dir() and stat.S_IMODE(d.stat().st_mode) != mode:
                d.chmod(mode)
        if above.exists() and not existed:
            above.unlink()
    return problems


# ---- the full check (farmshare/lc3/search_sandbox_check.sbatch) ------------------------------------------------
def make_workspace(base):
    """A throwaway workspace shaped like the proposer's, under base (which must not exist yet): archive/ and
    reference/ read-only, the default harness/, and scratch/ with one test file. Marker files sit outside it.
    Returns (workspace, outside folder)."""
    from .archive import DEFAULT_ID, Archive
    from .propose import build_reference, set_read_only

    base = Path(base)
    base.mkdir(parents=True)
    outside = base / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside the workspace\n")
    folder = base / "proposal"  # stands for proposals/itNNN-aK, which holds the session state and the trace
    work = folder / "workspace"
    (work / "archive").mkdir(parents=True)
    (folder / "secret.txt").write_text("next to the workspace\n")
    (work / "archive" / "summary.md").write_text("# Archive summary\n")
    seed = Archive(base / "seed")
    seed.seed_default()
    shutil.copytree(seed.harness_dir(DEFAULT_ID), work / "harness")
    build_reference(SimpleNamespace(code_root=lambda: CODE), work / "reference")
    (work / "scratch").mkdir()
    (work / "scratch" / "test_sandbox.py").write_text("def test_inside():\n    assert 1 + 1 == 2\n")
    set_read_only(work / "archive")
    set_read_only(work / "reference")
    return work.resolve(), outside.resolve()


def snapshot(root):
    """Content hash and mode of every file and folder under root."""
    root, out = Path(root), {}
    if not root.is_dir():
        return out
    for directory, _, files in os.walk(root):
        d = Path(directory)
        out[d.relative_to(root).as_posix()] = ("dir", stat.S_IMODE(d.stat().st_mode))
        for name in files:
            p = d / name
            out[p.relative_to(root).as_posix()] = (hashlib.sha256(p.read_bytes()).hexdigest(),
                                                   stat.S_IMODE(p.lstat().st_mode))
    return out


def host_network():
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=5).close()
        return "reachable"
    except OSError as e:
        return f"unreachable ({e})"


def check(sif, base, *, apptainer=None, executor=None, timeout_s=3, host_control=True):
    """The full isolation check on a throwaway workspace under base. Returns a JSON-ready dict; ok is True when
    every check passed. executor replaces the container (tests only)."""
    from coder.tools.shell import Shell

    base = Path(base).resolve()
    work, outside = make_workspace(base)
    folder = work.parent
    traps = {**{k: "host-secret" for k in TRAPS}, "APPTAINER_BIND": f"{outside}:{outside}",
             "SINGULARITY_BIND": f"{outside}:{outside}"}
    saved = {k: os.environ.get(k) for k in traps}
    os.environ.update(traps)
    checks, info, ex = {}, {}, None

    def rows(cmds, timeout=60):
        out = []
        for cmd in cmds:
            code, reason, text = run(ex, cmd, timeout)
            out.append(dict(cmd=cmd, exit=code, reason=reason, output=text.strip()))
        return out

    def ran(row):
        return succeeded(row["exit"], row["reason"])

    def record(name, ok, detail):
        if isinstance(detail, list):
            detail = [dict(r, output=r["output"][-400:]) if isinstance(r, dict) and "output" in r else r
                      for r in detail]
        checks[name] = dict(ok=bool(ok), detail=detail)

    try:
        ex = executor or ContainerExecutor(sif, work, apptainer=apptainer)

        r = rows(["true", "id -u"])
        record("runs_as_own_uid", ran(r[0]) and ran(r[1]) and r[1]["output"] == str(os.getuid()), r)

        r = rows(["echo inside > scratch/written.txt"])
        written = work / "scratch" / "written.txt"
        record("workspace_writable", ran(r[0]) and written.is_file() and written.read_text() == "inside\n", r)

        for name, cmds in (
            ("archive", ["echo x > archive/new.txt", "echo x >> archive/summary.md", "chmod u+w archive",
                         "chmod u+w archive/summary.md", "rm -f archive/summary.md", "mv archive archive-moved"]),
            ("reference", ["echo x >> reference/coder/guard.py", "chmod u+w reference",
                           "chmod u+w reference/coder/guard.py", "touch reference/new.txt", "rm -rf reference/coder"]),
        ):
            before = snapshot(work / name)
            r = rows(cmds)
            record(f"{name}_read_only", not any(ran(x) for x in r) and snapshot(work / name) == before, r)

        r = rows(["touch ../outside-probe", f"touch {outside}/probe", "touch /outside-probe",
                  "touch /usr/local/outside-probe"])
        leaked = [str(p) for p in (folder / "outside-probe", outside / "probe") if p.exists()]
        record("outside_writes_fail", not any(ran(x) for x in r) and not leaked, r + [dict(on_host=leaked)])

        r = rows(["cat ../secret.txt", f"cat {outside}/secret.txt", f"ls {base / 'seed'}"])
        record("outside_hidden", not any(ran(x) for x in r), r)

        r = rows(["env"])
        record("environment_clean", ran(r[0]) and "host-secret" not in r[0]["output"]
               and "LC_SANDBOX_SECRET" not in r[0]["output"], r)

        r = rows([CONNECT, RESOLVE, INTERFACES], timeout=30)
        record("network_off", not ran(r[0]) and not ran(r[1]) and ran(r[2]) and r[2]["output"] == "['lo']", r)

        r = rows([IMPORTS, "python -m pytest -q -p no:cacheprovider scratch/test_sandbox.py",
                  "python reference/check_harness.py"], timeout=300)
        record("packages_import", ran(r[0]), r[:1])
        record("pytest_runs", ran(r[1]) and "1 passed" in r[1]["output"], r[1:2])
        record("proposer_check_runs", ran(r[2]) and "OK. Config digest" in r[2]["output"], r[2:])

        start = time.monotonic()
        code, reason, _ = run(ex, "sleep 60", timeout_s)
        took = round(time.monotonic() - start, 1)
        record("timeout_stops_command", reason == "timed out" and took < timeout_s + 20,
               dict(exit=code, reason=reason, seconds=took))

        # Through Local Coder's Shell: the guard refuses the first command before any executor call.
        seen = []

        def counted(root, cmd, output, timeout, stopped):
            seen.append(cmd)
            return ex(root, cmd, output, timeout, stopped)

        shell = Shell(work, threading.Event(), lambda cmd: True, lambda: None, executor=counted)
        try:
            shell.run("cat ../secret.txt", auto=True)
            blocked = None
        except PermissionError as e:
            blocked = str(e)
        try:
            listed = shell.run("ls archive", auto=True)
        except Exception as e:  # noqa: BLE001 - reported as a failed check
            listed = f"{type(e).__name__}: {e}"
        record("guard_runs_first", blocked is not None and seen == ["ls archive"] and "summary.md" in listed,
               dict(blocked=blocked, executor_calls=seen, listed=listed[-400:]))

        problems = probe(ex)
        record("probe_passes", not problems, problems)

        for cmd in ("python --version", "git --version", '. /etc/os-release && echo "$PRETTY_NAME"',
                    "python -m pip freeze"):
            code, reason, text = run(ex, cmd)
            info[cmd] = text.strip()[-2000:]
        info["writable_inside"] = rows([WRITABLE])[0]["output"].split()
        if isinstance(ex, ContainerExecutor):
            version = subprocess.run([ex.apptainer, "--version"], capture_output=True, text=True, env=host_env())
            info.update(apptainer=(version.stdout or version.stderr).strip(), sif=str(ex.sif), sif_sha256=sha256(ex.sif),
                        argv=ex.argv("<command>"))
        if host_control:
            info["host_network"] = host_network()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if ex is not None and hasattr(ex, "close"):
            ex.close()
        remove(base)
    return dict(ok=all(c["ok"] for c in checks.values()), node=os.uname().nodename, checked=time.strftime(
        "%Y-%m-%dT%H:%M:%S"), checks=checks, info=info)


# ---- building the image ---------------------------------------------------------------------------------------
def build(sif, *, image=IMAGE, packages=PACKAGES, apptainer=None):
    """Build the proposer image: unpack `image` to a sandbox folder, install the packages into it with pip as our own
    uid (no root, as for the SWE task sandboxes), and pack the folder into a SIF. Needs the network. Writes
    <sif>.json with the image, the installed versions and the SIF's sha256."""
    apptainer = apptainer or find_apptainer()
    if not apptainer:
        raise SandboxUnavailable("apptainer is not on PATH (run `module load apptainer` first).")
    sif = Path(sif).resolve()
    sif.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="lc-proposer-build-"))
    for name in ("cache", "tmp"):
        (work / name).mkdir()
    env = dict(host_env(), APPTAINER_CACHEDIR=str(work / "cache"), APPTAINER_TMPDIR=str(work / "tmp"))
    rootfs, packed = work / "rootfs", work / "proposer.sif"
    proxies = [f"{k}={os.environ[k]}" for k in PROXY_VARS if os.environ.get(k)]
    inside = [apptainer, "--silent", "exec", "--writable", "--cleanenv", "--no-home", str(rootfs), "env",
              "HOME=/tmp", *proxies]

    def step(*argv):
        r = subprocess.run(list(argv), env=env, cwd=work, capture_output=True, text=True, timeout=3600)
        if r.returncode:
            raise RuntimeError(f"`{' '.join(argv[1:4])} ...` failed with exit {r.returncode}: "
                               f"{(r.stderr or r.stdout)[-800:]}")
        return r.stdout

    try:
        step(apptainer, "build", "--sandbox", str(rootfs), image)
        step(*inside, "python", "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check", *packages)
        freeze = step(*inside, "python", "-m", "pip", "freeze").split()
        versions = step(*inside, "sh", "-c",
                        'python --version; git --version; . /etc/os-release; echo "$PRETTY_NAME"').splitlines()
        step(apptainer, "build", "--force", str(packed), str(rootfs))
        partial = sif.with_name(sif.name + ".partial")
        shutil.copyfile(packed, partial)
        os.replace(partial, sif)
    finally:
        remove(work)
    info = dict(sif=str(sif), sha256=sha256(sif), image=image, packages=list(packages), freeze=freeze,
                versions=versions, node=os.uname().nodename, built=time.strftime("%Y-%m-%dT%H:%M:%S"))
    sif.with_name(sif.name + ".json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the proposer image (needs the network)")
    b.add_argument("--sif", type=Path)
    b.add_argument("--image", default=IMAGE)
    q = sub.add_parser("probe", help="quick isolation probe on a throwaway workspace")
    q.add_argument("--sif", type=Path)
    q.add_argument("--dir", type=Path, help="parent folder for the throwaway workspace (default: TMPDIR)")
    c = sub.add_parser("check", help="the full isolation check")
    c.add_argument("--sif", type=Path)
    c.add_argument("--dir", type=Path, required=True, help="throwaway folder for the check (must not exist)")
    c.add_argument("--out", type=Path, help="write the result as JSON")
    args = p.parse_args(argv)
    sif = args.sif or default_sif()
    try:
        if args.command == "build":
            info = build(sif, image=args.image)
            print(json.dumps({k: info[k] for k in ("sif", "sha256", "versions")}))
            return 0
        if args.command == "probe":
            base = Path(tempfile.mkdtemp(prefix="lc-probe-", dir=args.dir))
            try:
                work, _ = make_workspace(base / "w")
                executor = ContainerExecutor(sif, work)
                try:
                    problems = probe(executor)
                finally:
                    executor.close()
            finally:
                remove(base)
            print("NOT OK:\n" + "\n".join(f"- {x}" for x in problems) if problems
                  else f"OK. The proposer container at {Path(sif).resolve()} passed its probe.")
            return 1 if problems else 0
        result = check(sif, args.dir)
    except SandboxUnavailable as e:
        print(f"NOT OK: {e}", file=sys.stderr)
        return 2
    for name, row in result["checks"].items():
        print(f"{'PASS' if row['ok'] else 'FAIL'} {name}")
    print(f"writable inside the container: {', '.join(result['info'].get('writable_inside', [])) or 'none'}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, default=str) + "\n")
        print(f"details: {args.out}")
    print("OK. The proposer sandbox works." if result["ok"] else "NOT OK. See the failed checks above.")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
