"""Store the full merged command output and return a tail-heavy excerpt."""

import os
import shlex
import tempfile
from pathlib import Path

from .. import sandbox
from ..guard import check_command, preapproved
from ..workspace import checked_path
from .files import is_prose, load_text


class CommandFailed(ValueError):
    pass


def detect_tests(root):
    if (root / "Cargo.toml").is_file():
        return "cargo test --offline"
    if (root / "go.mod").is_file():
        return "go test ./..."
    if (root / "gradlew").is_file():
        return "./gradlew test --offline --no-daemon"
    if (root / "CMakeLists.txt").is_file():
        target = shlex.quote(root.name)
        return f"cmake -S . -B build -DEXERCISM_RUN_ALL_TESTS=ON && cmake --build build -j2 && ./build/{target}"
    if (root / "package.json").is_file():
        import json

        package = json.loads(checked_path(root, "package.json").read_text())
        if "test" in package.get("scripts", {}):
            return "npm test"
    return "pytest -q"


# Named command executors: (root, cmd, output, timeout, stopped) -> (exit code, reason or None).
# "local" is the platform jail in sandbox.py. A runner can register another one, such as a container exec,
# with register_executor. Every executor runs only after the guard check in Shell.run.
EXECUTORS = {"local": lambda *args: sandbox.execute(*args)}


def register_executor(name, fn):
    EXECUTORS[name] = fn
    return fn


def resolve_executor(executor):
    if executor is None:
        return sandbox.execute
    if callable(executor):
        return executor
    if executor not in EXECUTORS:
        raise ValueError(f"Unknown command executor {executor!r}. Registered: {', '.join(sorted(EXECUTORS))}.")
    return EXECUTORS[executor]


class Shell:
    def __init__(
        self,
        root,
        stopped,
        approve,
        before_run,
        *,
        timeout=120,
        test_cmd=None,
        executor=None,
        inline_bytes=12000,
        head_bytes=3600,
        tail_bytes=8400,
    ):
        self.root, self.stopped = root, stopped
        self.approve, self.before_run = approve, before_run
        self.timeout, self.test_cmd = timeout, test_cmd
        self.execute = resolve_executor(executor)
        self.check = check_command
        self.prose, self.user_text = [], []
        self.inline_bytes, self.head_bytes, self.tail_bytes = inline_bytes, head_bytes, tail_bytes

    def run(self, cmd, auto=False):
        # The guard runs first, for every executor. No harness config reaches this check.
        operands = self.check(cmd, self.root, self.prose, self.user_text) or []
        if not (auto or preapproved(cmd) or self.approve(cmd)):
            raise PermissionError("Command approval declined.")
        if self.stopped.is_set():
            raise InterruptedError("Stopped.")
        # Only text from document operands is eligible for copied-command checks.
        # A terminal listing or a source file can legitimately mention a script name.
        if operands and operands[0] in {"cat", "head", "tail", "grep", "rg", "sed"}:
            for word in operands[1:]:
                if is_prose(Path(word)):
                    try:
                        text, _ = load_text(checked_path(self.root, word))
                    except (ValueError, OSError):
                        continue
                    self.prose.append(text)
        if not operands or operands[0] not in {"ls", "cat", "pwd", "wc", "head", "tail", "grep"} or not preapproved(cmd):
            self.before_run()
        directory = checked_path(self.root, ".local-coder/outputs", output_ok=True)
        directory.mkdir(mode=0o700, exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix="cmd-", suffix=".txt", delete=False) as log:
            code, reason = self.execute(self.root, cmd, log, self.timeout, self.stopped)
        path = Path(log.name)
        size = path.stat().st_size
        with path.open("rb") as stream:
            lines = 0
            last = b""
            while block := stream.read(65536):
                lines += block.count(b"\n")
                last = block[-1:]
            lines += bool(last and last != b"\n")
            stream.seek(0)
            if size <= self.inline_bytes:
                shown = stream.read()
            else:
                head = stream.read(self.head_bytes)
                stream.seek(-min(self.tail_bytes, size), os.SEEK_END)
                shown = head + b"\n[... output cut ...]\n" + stream.read()
        text = (
            f"Exit code {code}, {lines} lines"
            + (f" ({reason})" if reason else "")
            + f"\nFull output: {path.relative_to(self.root)}\n"
            + shown.decode(errors="replace")
        )
        if code or reason:
            if any(
                s in text.lower()
                for s in ("operation not permitted", "read-only file system", "permission denied")
            ):
                text += "\nBlocked by sandbox; don't retry."
            raise CommandFailed(text)
        return text
