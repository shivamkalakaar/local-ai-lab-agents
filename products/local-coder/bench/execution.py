"""One command path for all harnesses, self-checks and scoring."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from coder import sandbox
from coder.guard import check_deny_rules, clean_env
from .protocol import CONFIG, digest


def isolation(cache):
    if sys.platform == "darwin":
        return "sandbox-exec"
    if shutil.which("bwrap"):
        probe = subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr",
                                "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
                                "/usr/bin/true"], capture_output=True)
        if probe.returncode == 0:
            return "bwrap"
    return subprocess.check_output([cache / "offline", "--probe"], text=True).strip()


def seed(work, cache, scratch):
    scratch.mkdir()
    if (work / "package.json").is_file() and (cache / "js/node_modules").is_dir():
        (work / "node_modules").symlink_to(cache / "js/node_modules", target_is_directory=True)
    if (work / "Cargo.toml").is_file():
        lock = cache / "locks" / digest(work / "Cargo.toml")
        if lock.is_file():
            shutil.copyfile(lock, work / "Cargo.lock")
    for name, marker in (("cargo", "Cargo.toml"), ("gradle", "gradlew"), ("gocache", "go.mod")):
        if (work / marker).exists() and (cache / name).is_dir():
            # Gradle and cargo take locks. Give each task a private copy of the warmed files.
            target = scratch / name
            if sys.platform == "linux":
                subprocess.run(["cp", "-a", "--reflink=auto", cache / name, target], check=True)
            else:
                shutil.copytree(cache / name, target)
    (scratch / "tmp").mkdir()
    (scratch / "sockets").mkdir()


def command(work, cache, scratch, mode, cmd, output, timeout, stopped=None):
    check_deny_rules(cmd)
    env = clean_env(work)
    node_modules = cache / "js/node_modules"
    env.update(PATH=os.pathsep.join([str(cache / "bin"), str(node_modules / ".bin"), env["PATH"]]),
               NODE_PATH=str(node_modules), TMPDIR=str(scratch / "tmp"), HOME=str(scratch),
               GOCACHE=str(scratch / "gocache"), GOMODCACHE=str(cache / "gomod"), GOPROXY="off",
               GOTOOLCHAIN="local", CARGO_HOME=str(scratch / "cargo"), CARGO_NET_OFFLINE="true",
               CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS="fallback", CARGO_TARGET_DIR=str(scratch / "target"),
               GRADLE_USER_HOME=str(scratch / "gradle"), npm_config_offline="true",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", CI="true")
    if (work / "gradlew").exists():
        env["JAVA_TOOL_OPTIONS"] = f"-Djava.net.preferIPv4Stack=true -Djava.io.tmpdir={scratch / 'tmp'} -Duser.home={scratch}"
    read = sorted(p for p in {Path("/usr"), Path("/bin"), Path("/sbin"), Path("/lib"), Path("/lib64"),
                              Path("/etc"), *sandbox.python_dirs(), cache} if p.is_dir())
    if mode == "bwrap":
        argv = ["bwrap", "--unshare-all", "--die-with-parent", "--dev", "/dev", "--proc", "/proc",
                "--tmpfs", "/tmp"]
        for p in read:
            argv += ["--ro-bind", str(p), str(p)]
        for p in (work, scratch):
            argv += ["--bind", str(p), str(p)]
        argv += ["--chdir", str(work)]
    elif mode == "sandbox-exec":
        q = lambda p: json.dumps(str(p))
        import pwd
        home = pwd.getpwuid(os.getuid()).pw_dir
        reads = " ".join(f"(subpath {q(p)})" for p in [*read, work, scratch])
        profile = ("(version 1)(allow default)(deny network*)(deny file-write*)"
                   f"(deny file-read* (subpath {q(home)}) (subpath \"/private/tmp\") (subpath \"/private/var/folders\"))"
                   f"(allow file-read-metadata)(allow file-read* {reads})(allow file-write* (subpath {q(work)})"
                   f" (subpath {q(scratch)}) (literal \"/dev/null\") (subpath \"/dev/fd\"))")
        argv = ["/usr/bin/sandbox-exec", "-p", profile]
    else:
        argv = [str(cache / "offline"), str(os.getpid())]
        for p in [*read, Path("/proc"), Path("/sys")]:
            if p.is_dir():
                argv += ["--ro", str(p)]
        for p in (work, scratch, Path("/dev")):
            argv += ["--rw", str(p)]
        argv.append("--")
        if (cache / "libsocket_wrapper.so").exists():
            env.update(LD_PRELOAD=str(cache / "libsocket_wrapper.so"),
                       SOCKET_WRAPPER_DIR=str(scratch / "sockets"), SOCKET_WRAPPER_DEFAULT_IFACE="1")
        # Separate simultaneous workspaces even on kernels without Landlock.
        if os.geteuid() == 0:
            uid = 20000 + int(hashlib.sha256(os.fsencode(work)).hexdigest()[:7], 16) % 35000
            for parent in (work, scratch):
                parent.chmod(0o700)
                for path in [parent, *parent.rglob("*")]:
                    if path.lstat().st_uid != uid:
                        os.chown(path, uid, uid, follow_symlinks=False)
            argv = ["setpriv", f"--reuid={uid}", f"--regid={uid}",
                    "--clear-groups", "--no-new-privs", *argv]
    # A macOS profile checks writes to inherited descriptors too. Spool inside
    # the task before copying to the coordinator's protected log.
    spool = tempfile.TemporaryFile(dir=scratch)
    proc = subprocess.Popen([*argv, "/bin/bash", "-c", cmd], cwd=work, env=env, stdout=spool,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    reason = None
    end = time.monotonic() + timeout
    try:
        while proc.poll() is None:
            if time.monotonic() >= end or (stopped and stopped.is_set()):
                reason = "timeout" if time.monotonic() >= end else "stopped"
                break
            time.sleep(0.05)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        spool.seek(0)
        shutil.copyfileobj(spool, output)
        spool.close()
    if reason == "timeout":
        output.write(b"\nCommand timed out.\n")
        return 124, reason
    return proc.returncode, reason


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("shell_command")
    args = p.parse_args()
    spec = json.loads(args.spec.read_text())
    code, reason = command(*(Path(spec[k]) for k in ("work", "cache", "scratch")), spec["isolation"],
                           args.shell_command, sys.stdout.buffer, CONFIG["command_seconds"])
    return 124 if reason else code


if __name__ == "__main__":
    sys.exit(main())
