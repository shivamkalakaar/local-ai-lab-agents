"""Read-before-edit, fuzzy matching and checked atomic writes."""

import difflib
import json
import os
import py_compile
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import yaml

from ..fuzzy_match import boundary_note, format_no_match_hint, fuzzy_find_and_replace, is_already_applied
from ..workspace import checked_path
from .files import Files, MAX_BYTES, load_text


def _syntax(source, dest, scratch):
    ext = dest.suffix.lower()
    if ext == ".py":
        py_compile.compile(str(source), cfile=str(scratch / "check.pyc"), dfile=str(dest.name), doraise=True)
    elif ext == ".json":
        json.loads(source.read_bytes())
    elif ext in (".yaml", ".yml"):
        list(yaml.safe_load_all(source.read_bytes()))
    elif ext in (".js", ".mjs", ".cjs"):
        node = shutil.which("node")
        if not node:
            raise ValueError("Node is required to check JavaScript syntax.")
        result = subprocess.run(
            [node, "--check", str(source)],
            capture_output=True,
            text=True,
            env={"PATH": os.defpath},
            timeout=15,
        )
        if result.returncode:
            raise ValueError(result.stderr[:2000])


class Editor(Files):
    def __init__(
        self,
        workspace,
        before_edit=lambda: None,
        on_prose=lambda text: None,
        trusted=lambda: False,
        *,
        diff_chars=3500,
        failure_hint_after=3,
        strategies=None,
        **limits,
    ):
        super().__init__(workspace, on_prose, trusted, **limits)
        self.before_edit = before_edit
        self.failures = {}
        self.diff_chars, self.failure_hint_after = diff_chars, failure_hint_after
        self.strategies = strategies  # None: the full fuzzy-match chain

    def _baseline(self, file):
        if file.is_file() and file.stat().st_size > MAX_BYTES:
            raise ValueError("File exceeds the 2 MiB edit limit.")
        if file not in self.reads:
            if file.exists():
                raise ValueError("Read the existing file with read_file before editing.")
            return None
        if file.exists():
            text, stamp = load_text(file)
            if stamp == self.reads[file]:
                return text
        raise ValueError("The file changed since your last read. Re-read before editing.")

    def _write(self, file, old, new):
        if len(new.encode()) > MAX_BYTES:
            raise ValueError("Replacement exceeds the 2 MiB file limit.")
        if new == old:
            return "Already applied. No changes."
        # Stage on the same filesystem and inside the JS package scope.
        parent = next(p for p in file.parents if p.exists())
        with tempfile.TemporaryDirectory(dir=parent, prefix=".local-coder-stage-") as tmp:
            scratch = Path(tmp)
            stage = scratch / file.name
            stage.write_bytes(new.encode())
            try:
                _syntax(stage, file, scratch)
            except (ValueError, py_compile.PyCompileError, yaml.YAMLError) as exc:
                raise ValueError(f"Syntax check failed. File was left intact. {exc}") from exc
            self._baseline(file)
            # Keep staged bytes out of snapshots, including nested writes.
            self.before_edit()
            if file.exists():
                stage.chmod(stat.S_IMODE(file.stat().st_mode) & 0o777)
            file.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage, file)
        _, self.reads[file] = load_text(file)
        self.failures.pop(file, None)
        name = str(file.relative_to(self.root))
        diff = difflib.unified_diff(
            (old or "").splitlines(),
            new.splitlines(),
            fromfile=name if old is not None else "/dev/null",
            tofile=name,
            lineterm="",
        )
        return "\n".join(diff)[: self.diff_chars] or f"Updated {name}."

    def edit(self, path, old, new, replace_all=False):
        file = checked_path(self.root, path)
        try:
            original = self._baseline(file)
            if original is None:
                raise ValueError("File does not exist. Use write_file to create it.")
            notes = []
            crlf = "\r\n" in original and "\n" not in original.replace("\r\n", "")
            content = original
            if crlf:
                content, old, new = (s.replace("\r\n", "\n") for s in (original, old, new))
            updated, n, strategy, error = fuzzy_find_and_replace(
                content, old, new, replace_all, correction_notes=notes, strategies=self.strategies
            )
            if error:
                if (
                    old.strip()
                    and old != new
                    and error.startswith("Could not find")
                    and is_already_applied(content, old, new)
                ):
                    return "Already applied. No changes."
                raise ValueError(error + format_no_match_hint(error, n, old, original))
            if crlf:
                updated = updated.replace("\n", "\r\n")
            note = boundary_note([strategy])
            return "\n".join(
                [
                    f"Replaced {n} using {strategy}.",
                    *notes,
                    *([note] if note else []),
                    self._write(file, original, updated),
                ]
            )
        except ValueError as exc:
            self.failures[file] = self.failures.get(file, 0) + 1
            if self.failures[file] >= self.failure_hint_after:
                raise ValueError(f"{exc}\nRe-read, or use write_file.") from exc
            raise

    def write_file(self, path, content):
        file = checked_path(self.root, path)
        return self._write(file, self._baseline(file), content)
