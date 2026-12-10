"""HW1 user preference records with workspace trust stored separately."""

import fcntl
import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from .workspace import checked_path

_STOP = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "my",
    "i",
    "me",
    "user",
    "s",
}


def _terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _STOP


class Memory:
    def __init__(self, state):
        self.directory = Path(state)
        self.directory.mkdir(mode=0o700, exist_ok=True, parents=True)

    def _read(self, name):
        try:
            return json.loads((self.directory / name).read_text(encoding="utf8"))
        except FileNotFoundError:
            return []

    @contextmanager
    def _update(self, name):
        # Separate sessions can share the user's store. Load under the lock and
        # replace atomically so concurrent writers preserve each other's facts.
        path = self.directory / name
        with path.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._read(name)
            yield data
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.directory, encoding="utf8", delete=False
            ) as tmp:
                try:
                    json.dump(data, tmp, ensure_ascii=False, indent=2)
                    tmp.flush()
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)

    def set_trust(self, root, trusted):
        with self._update("trusted.json") as roots:
            if trusted and str(root) not in roots:
                roots.append(str(root))
            if not trusted and str(root) in roots:
                roots.remove(str(root))

    def trusted(self, root):
        return str(root) in self._read("trusted.json")

    def repo_notes(self, root):
        if not self.trusted(root):
            return ""
        notes = []
        for name in ("AGENTS.md", "LOCALCODER.md"):
            path = checked_path(root, name)
            if path.is_file():
                with path.open(encoding="utf8") as f:
                    notes.append(f"{name}\n{f.read(2000)}")
        return "\n".join(notes)

    def remember(self, fact, user_text):
        if not fact.strip() or not any(fact in said for said in user_text):
            raise ValueError("Quote a preference the user actually stated.")
        fact = " ".join(fact.split())
        with self._update("memory.json") as facts:
            for saved in facts:
                if saved["fact"].lower() == fact.lower():
                    return f"Already saved as [{saved['id']}]."
            next_id = 1 + max((int(f["id"][1:]) for f in facts), default=0)
            entry = {"id": f"m{next_id}", "fact": fact, "saved_at": date.today().isoformat()}
            facts.append(entry)
        return f"Saved as [{entry['id']}]."

    def recall(self, query):
        # HW1 ranks keyword overlap first and uses recency to break ties.
        terms = _terms(query)
        facts = reversed(self._read("memory.json"))
        ranked = sorted(facts, key=lambda f: len(terms & _terms(f["fact"])), reverse=True)
        return "\n".join(f"[{f['id']}] {f['fact']}" for f in ranked[:5]) or "No saved preferences."

    def preferences(self):
        return "\n".join(f["fact"] for f in reversed(self._read("memory.json")))[:2000]
