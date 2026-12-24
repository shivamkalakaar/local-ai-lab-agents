"""Windowed reads and searches within the workspace."""

import fnmatch
import hashlib
from itertools import islice
from pathlib import Path

from ..workspace import checked_path, hidden, root_path, workspace_files

MAX_BYTES = 2 * 1024 * 1024


def load_text(path):
    if not path.is_file():
        raise ValueError("Choose a regular file.")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or b"\0" in data:
        raise ValueError("File is binary or exceeds the 2 MiB text limit.")
    return data.decode("utf-8"), hashlib.sha256(data).digest()


class Files:
    def __init__(
        self,
        workspace,
        on_prose=lambda text: None,
        trusted=lambda: False,
        *,
        read_lines=120,
        line_chars=4000,
        list_entries=300,
        glob_matches=300,
        grep_matches=100,
        grep_chars=500,
    ):
        self.root = root_path(workspace)
        self.trusted = trusted
        self.reads = {}
        self.on_prose = on_prose
        self.read_lines, self.line_chars = read_lines, line_chars
        self.list_entries, self.glob_matches = list_entries, glob_matches
        self.grep_matches, self.grep_chars = grep_matches, grep_chars

    def _trust_required(self, file):
        return file.name.upper() in {"AGENTS.MD", "LOCALCODER.MD"} and not self.trusted()

    def read_file(self, path, start=1, limit=None):
        limit = self.read_lines if limit is None else limit
        chars = self.line_chars
        file = checked_path(self.root, path, output_ok=True)
        if self._trust_required(file):
            raise PermissionError("The user has not trusted this repository's instructions.")
        if not file.is_file():
            raise ValueError("Choose a regular file.")
        if file.is_relative_to(self.root / ".local-coder/outputs") or file.stat().st_size > MAX_BYTES:
            with file.open(encoding="utf-8", errors="replace") as stream:
                lines = list(islice(stream, start - 1, start + limit))
            shown = lines[:limit]
            if any("\x00" in line for line in shown):
                raise ValueError("Choose a text file.")
            if is_prose(file):
                self.on_prose("".join(line[:chars] for line in shown))
            result = [f"{i}|{s.rstrip()[:chars]}" for i, s in enumerate(shown, start)]
            if len(lines) > limit:
                result.append(f"Continue at start={start + limit}.")
            return "\n".join(result)
        text, digest = load_text(file)
        self.reads[file] = digest
        lines = text.splitlines()
        shown = lines[start - 1 : start - 1 + limit]
        if is_prose(file):
            self.on_prose("\n".join(shown))
        numbered = [f"{n}|{line[:chars]}" for n, line in enumerate(shown, start)]
        end = min(len(lines), start + limit - 1)
        footer = f"{len(lines)} lines total."
        if end < len(lines):
            footer += f" Continue at start={end + 1}."
        return "\n".join([*numbered, footer])

    def list_dir(self, path="."):
        directory = checked_path(self.root, path)
        names = sorted(
            p.name + ("/" if not p.is_symlink() and p.is_dir() else "")
            for p in directory.iterdir()
            if not hidden((p.name,))
        )
        n = self.list_entries
        return "\n".join(names[:n]) + ("\n[More entries omitted]" if len(names) > n else "")

    def glob(self, pattern):
        matches = (
            p.relative_to(self.root).as_posix()
            for p in workspace_files(self.root)
            if p.relative_to(self.root).match(pattern)
            or (pattern.startswith("**/") and p.relative_to(self.root).match(pattern[3:]))
        )
        return "\n".join(islice(matches, self.glob_matches)) or "No matches."

    def grep(self, query, pattern="*"):
        found = []
        for p in workspace_files(self.root):
            rel = p.relative_to(self.root).as_posix()
            if p.is_symlink() or self._trust_required(p) or not fnmatch.fnmatch(rel, pattern):
                continue
            try:
                text, _ = load_text(p)
            except (ValueError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if query in line:
                    snippet = line[: self.grep_chars]
                    found.append(f"{rel}:{n}: {snippet}")
                    if is_prose(p):
                        self.on_prose(snippet)
                    if len(found) >= self.grep_matches:
                        return "\n".join(found + [f"[First {self.grep_matches} matches]"])
        return "\n".join(found) or "No matches."


def is_prose(file: Path):
    return file.suffix.lower() in {".md", ".rst", ".txt"} or file.name.lower().startswith("readme")
