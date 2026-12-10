"""Track each file's first unreviewed edit across turns in a single browser session."""

from functools import lru_cache
import os

from .tools.files import MAX_BYTES


class Review:
    def __init__(self, checkpoints):
        self.store = checkpoints
        self.root = checkpoints.root
        self.entries = lru_cache(maxsize=32)(checkpoints._entries)
        self.pending = {}
        self.turns = {}
        self.start = None
        self.current = {}

    def begin(self, turn, snapshot, entries):
        self.start = snapshot
        self.current = entries
        self.turns[turn] = (self.start, self.pending.copy())
        return self.start

    def scan(self):
        return self.entries(self.store.current_tree())

    def refresh(self, current=None):
        if current is None:
            current = self.scan()
        if self.start:
            before = self.entries(self.start)
            for name in before.keys() | current.keys():
                if before.get(name) != current.get(name):
                    self.pending.setdefault(name, self.start)
        self.current = current
        self.pending = {p: base for p, base in self.pending.items()
                        if self.entries(base).get(p) != current.get(p)}

    def changes(self):
        result = {}
        for path, base in self.pending.items():
            old = self.entries(base).get(path)
            new = self.current.get(path)
            result[path] = "A" if old is None else "D" if new is None else "M"
        return result

    def _text(self, entry):
        if entry is None:
            return ""
        mode, oid = entry
        if int(self.store.git("cat-file", "-s", oid)) > MAX_BYTES:
            raise ValueError("This file exceeds the 2 MiB viewer limit.")
        data = self.store.git("cat-file", "blob", oid)
        if b"\x00" in data:
            raise ValueError("Binary file. A text preview is unavailable.")
        if mode == "120000":
            return "Symbolic link → " + os.fsdecode(data)
        return data.decode("utf-8")

    def diff(self, path):
        if path not in self.pending:
            raise ValueError("This file has no pending changes.")
        base = self.pending[path]
        old, new = self.entries(base).get(path), self.current.get(path)
        result = {"path": path, "version": [base, new], "change": self.changes()[path]}
        try:
            result.update(original=self._text(old), modified=self._text(new))
        except (ValueError, UnicodeError) as exc:
            result["notice"] = str(exc)
        return result

    def resolve(self, path, version, reject):
        self.refresh()
        diff = self.diff(path)
        expected = [diff["version"][0], list(diff["version"][1]) if diff["version"][1] else None]
        if version != expected:
            raise RuntimeError("This file changed. Reopen the diff before reviewing it.")
        if reject:
            # A file/directory replacement can span several review rows.
            paths = self.current.keys() | self.entries(self.pending[path]).keys()
            if any(p.startswith(path + "/") or path.startswith(p + "/") for p in paths if p != path):
                raise ValueError("This change replaces a directory. Use Restore on its request.")
            self.store.restore(self.pending[path], path)
        del self.pending[path]
        self.refresh()

    def restore(self, turn):
        if type(turn) is not int or turn not in self.turns:
            raise ValueError("Unknown turn checkpoint.")
        snapshot, pending = self.turns[turn]
        self.store.restore(snapshot)
        self.pending = pending.copy()
        self.refresh()
