"""Snapshot files in a separate Git database. Never use the workspace index or hooks."""

import fcntl
import hashlib
import os
import re
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .workspace import checked_path, hidden, root_path, workspace_files


class Checkpoints:
    def __init__(self, workspace, state_dir):
        self.root = root_path(workspace)
        identity = hashlib.sha256(os.fsencode(self.root)).hexdigest()
        self.repo = Path(state_dir).resolve() / identity
        if self.repo.is_relative_to(self.root):
            raise ValueError("Keep checkpoint storage outside the workspace.")
        self.blobs = {}
        self.repo.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._lock():
            if not (self.repo / "HEAD").exists():
                self.git("init", "--bare", "--template=", str(self.repo))

    @contextmanager
    def _lock(self):
        with (self.repo / "workspace.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def git(self, *args, data=None, source=None):
        env = dict(
            PATH=os.defpath,
            HOME=str(self.repo),
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_ATTR_NOSYSTEM="1",
            LC_ALL="C",
        )
        result = subprocess.run(
            ["git", "--git-dir", str(self.repo), *args],
            cwd=self.repo,
            env=env,
            input=data,
            stdin=source,
            capture_output=True,
            check=True,
        )
        return result.stdout

    def _tree(self):
        # Feed bytes straight to Git plumbing. Workspace filters and ignore rules cannot
        # hide a source file or run a clean/smudge command during a checkpoint.
        self.git("read-tree", "--empty")
        records = bytearray()
        blobs = {}
        for file in workspace_files(self.root):
            info = file.lstat()
            mode = info.st_mode
            stamp = (file, info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns, mode)
            oid = self.blobs.get(stamp)
            if stat.S_ISLNK(mode):
                if oid is None:
                    oid = self.git("hash-object", "-w", "--stdin", data=os.fsencode(os.readlink(file)))
                git_mode = "120000"
            else:
                if oid is None:
                    with file.open("rb") as stream:
                        oid = self.git("hash-object", "-w", "--stdin", source=stream)
                git_mode = "100755" if mode & stat.S_IXUSR else "100644"
            blobs[stamp] = oid
            records.extend(
                git_mode.encode()
                + b" "
                + oid.strip()
                + b"\t"
                + os.fsencode(file.relative_to(self.root))
                + b"\0"
            )
        self.blobs = blobs
        self.git("update-index", "-z", "--index-info", data=bytes(records))
        return self.git("write-tree").decode().strip()

    def snapshot(self):
        with self._lock():
            tree = self._tree()
            self.git("update-ref", "refs/checkpoints/" + tree, tree)
            return tree

    def _validate(self, snapshot):
        if not re.fullmatch(r"[a-f0-9]{40,64}", snapshot):
            raise ValueError("Invalid checkpoint ID.")
        try:
            self.git("show-ref", "--verify", "--quiet", "refs/checkpoints/" + snapshot)
        except subprocess.CalledProcessError:
            raise ValueError("Unknown checkpoint.") from None

    def diff(self, snapshot, path=None):
        with self._lock():
            self._validate(snapshot)
            paths = []
            if path is not None:
                checked_path(self.root, path)
                paths = [path]
            return self.git(
                "--literal-pathspecs",
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                snapshot,
                self._tree(),
                "--",
                *paths,
            ).decode(errors="replace")

    def _entries(self, tree):
        entries = {}
        for record in self.git("ls-tree", "-rz", tree).split(b"\0"):
            if record:
                meta, name = record.split(b"\t", 1)
                mode, _, oid = meta.decode().split()
                entries[os.fsdecode(name)] = (mode, oid)
        return entries

    def restore(self, snapshot, path=None):
        with self.turn(), self._lock():
            self._validate(snapshot)
            if path is not None:
                # Validate the parent only. The named entry itself can be a symlink.
                if hidden(Path(path).parts) or Path(path).name in ("", ".", ".."):
                    raise ValueError("Invalid restore path.")
                checked_path(self.root, str(Path(path).parent))
                path = str(Path(path))
            wanted = self._entries(snapshot)
            current = self._entries(self._tree())
            names = set(current) | set(wanted)
            if path is not None:
                names = {n for n in names if n == path or n.startswith(path + "/")}
            changed = [n for n in names if current.get(n) != wanted.get(n)]
            for name in changed:
                dest = self.root / name
                if (
                    name in wanted
                    and dest.parent.resolve().is_relative_to(self.root)
                    and dest.is_dir()
                    and not dest.is_symlink()
                ):
                    for entry in dest.rglob("*"):
                        if hidden(entry.relative_to(self.root).parts):
                            raise ValueError(f"Restore would displace a protected entry in {name}.")
            for name in sorted(changed, key=lambda n: -len(Path(n).parts)):
                if name in current and name not in wanted:
                    (self.root / name).unlink()
                    parent = (self.root / name).parent
                    while parent != self.root:
                        try:
                            parent.rmdir()
                        except OSError:
                            break
                        parent = parent.parent
            for name in sorted(changed):
                if name not in wanted:
                    continue
                dest = self.root / name
                checked_path(self.root, str(dest.parent.relative_to(self.root)))
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_dir() and not dest.is_symlink():
                    dest.rmdir()  # preserves untracked protected files in that directory
                mode, oid = wanted[name]
                blob = self.git("cat-file", "blob", oid)
                with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                    staged = Path(tmp) / "entry"
                    if mode == "120000":
                        staged.symlink_to(os.fsdecode(blob))
                    else:
                        staged.write_bytes(blob)
                        staged.chmod(0o755 if mode == "100755" else 0o644)
                    staged.replace(dest)
            return changed

    def current_tree(self):
        with self._lock():
            return self._tree()

    @contextmanager
    def turn(self):
        with (self.repo / "turn.lock").open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("A turn is already running in this workspace.") from None
            yield
