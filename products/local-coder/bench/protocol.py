"""Prepare clean workspaces and rebuild the scoring tree from upstream inputs."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

from coder.tools.shell import detect_tests

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "bench/config.json").read_text())
VENDOR = ROOT / "pilot/vendor/polyglot-benchmark"
COUNTS = dict(cpp=26, go=39, java=47, javascript=49, python=34, rust=30)
HARNESSES = CONFIG["harnesses"]

# Jest also supports chained registrations such as test.skip.each(...).
_JS_NAME = r"(?:test|it|describe)"
_JS_SKIP = re.compile(rf"\b(?:x(?P<x>{_JS_NAME})|(?P<skip>{_JS_NAME})\s*\.\s*skip)\b(?=\s*[.(\x60])")
_JS_INACTIVE = re.compile(
    rf"\b(?:x{_JS_NAME}|fit|fdescribe|{_JS_NAME}\s*(?:\.\s*(?:skip|only|todo)|"
    r"""\[\s*['"](?:skip|only|todo)['"]\s*\]))(?=\s*[.(\x60])"""
)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class Exercise:
    lang: str
    source: Path

    @property
    def slug(self):
        return self.source.name

    @property
    def key(self):
        return f"{self.lang}/{self.slug}"

    @property
    def files(self):
        return json.loads((self.source / ".meta/config.json").read_text())["files"]

    def tests(self):
        extra = {"go": "*_test.go", "cpp": "test/**/*", "rust": "tests/**/*",
                 "java": "src/test/**/*", "javascript": "**/*.spec.js"}
        paths = set(self.files["test"])
        if self.lang in extra:
            paths.update(str(p.relative_to(self.source)) for p in self.source.glob(extra[self.lang]) if p.is_file())
        return sorted(paths)

    def prompt(self, work):
        docs = self.source / ".docs"
        parts = [p.read_text().strip() for name in ("instructions.md", "instructions.append.md")
                 if (p := docs / name).is_file()]
        return (f"Solve this {self.lang} exercise in the current directory.\n\n" + "\n\n".join(parts)
                + "\n\nSolution files: " + ", ".join(self.files["solution"])
                + ".\nTest files: " + ", ".join(self.tests())
                + f".\nRun the tests with: {detect_tests(work)}\nDo not change the test files.")

    def prepare(self, work, *, reference=False):
        # Hidden folders can contain solutions, alternative approaches and generator templates.
        shutil.copytree(self.source, work, ignore=lambda parent, names: [
            n for n in names if n.startswith(".") and (Path(parent) / n).is_dir()])
        for name in self.tests():
            p = work / name
            if self.lang == "javascript" and p.suffix == ".js":
                enabled = _JS_SKIP.sub(lambda m: m["x"] or m["skip"], p.read_text())
                if marker := _JS_INACTIVE.search(enabled):
                    raise ValueError(f"{self.key}/{name}: inactive Jest registration {marker[0]!r}")
                p.write_text(enabled)
            elif self.lang == "rust" and p.suffix == ".rs":
                p.write_text(re.sub(r"(?m)^[ \t]*#\[ignore(?:\s*=\s*\"[^\"]*\")?\][ \t]*\n", "", p.read_text()))
            elif self.lang == "java" and p.suffix == ".java":
                p.write_text(re.sub(r'(?m)^[ \t]*@Disabled(?:\("[^\n]*"\))?[ \t]*\n', "", p.read_text()))
        if (work / "gradlew").is_file():
            (work / "gradlew").chmod(0o755)
        if reference:
            for name in self.files["example"]:
                src = self.source / name
                if self.lang == "java":
                    dest = Path("src/main/java") / src.name
                elif self.lang == "cpp":
                    dest = next(Path(p) for p in self.files["solution"] if Path(p).suffix == src.suffix)
                else:
                    dest = Path(self.files["solution"][0])
                shutil.copyfile(src, work / dest)
            manifest = self.source / ".meta/Cargo-example.toml"
            if manifest.exists():
                shutil.copyfile(manifest, work / "Cargo.toml")

    def scoring_tree(self, work, clean):
        """Restore every test and build file; carry solution edits into a fresh tree."""
        self.prepare(clean)
        tests = self.tests()
        def regular(name):
            p = work / name
            return p.resolve().is_relative_to(work) and not p.is_symlink() and p.is_file()
        edited = [n for n in tests if not regular(n) or digest(work / n) != digest(clean / n)]
        # Allow helper source files, including Java reference exercises with extra classes.
        patterns = {"java": "src/main/java/**/*.java", "rust": "src/**/*.rs", "go": "*.go",
                    "cpp": "*", "javascript": "*.js", "python": "*.py"}
        names = set(self.files["solution"])
        for tree in (work, clean):
            names.update(str(p.relative_to(tree)) for p in tree.glob(patterns[self.lang])
                         if p.suffix in {".rs", ".java", ".go", ".h", ".hpp", ".cpp", ".js", ".py"}
                         and p.name not in {"conftest.py", "sitecustomize.py", "usercustomize.py", "babel.config.js", "jest.config.js"}
                         and not p.name.endswith(("_test.go", ".spec.js", "_test.py")))
        for n in sorted(names.difference(tests)):
            dest = clean / n
            if regular(n):
                dest.parent.mkdir(parents=True, exist_ok=True)
                if n == "Cargo.toml" and digest(work / n) != digest(dest):
                    # Solutions can use available crates. Keep upstream test discovery,
                    # target paths and the package identity under the scorer's control.
                    try:
                        candidate = tomllib.loads((work / n).read_text())
                    except (ValueError, UnicodeError):
                        shutil.copyfile(work / n, dest)
                        continue
                    import tomli_w
                    pristine = tomllib.loads(dest.read_text())
                    pristine["dependencies"] = candidate.get("dependencies", {})
                    dest.write_text(tomli_w.dumps(pristine))
                    continue
                shutil.copyfile(work / n, dest)
            elif dest.is_file():
                dest.unlink()
        return edited


def catalog(vendor=VENDOR):
    exercises = []
    for lang, expected in COUNTS.items():
        entries = sorted((vendor / lang / "exercises/practice").glob("*/.meta/config.json"))
        if len(entries) != expected:
            raise ValueError(f"{lang}: expected {expected} exercises, found {len(entries)}")
        exercises.extend(Exercise(lang, p.parents[1]) for p in entries)
    return exercises


def parse_exercises(value):
    """Exercise keys (lang/slug) from a file (one per line, # comments) or a comma-separated list."""
    if value is None:
        return None
    path = Path(value)
    lines = path.read_text().splitlines() if path.is_file() else str(value).split(",")
    keys = [item.split("#", 1)[0].strip() for item in lines]
    keys = [k for k in keys if k]
    if not keys:
        raise ValueError("--exercises names no exercises.")
    return keys


def select(exercises, mode, shard, exceptions=(), only=None):
    """Exercises for a mode and shard. `only` (exercise keys) first narrows the catalog."""
    i, n = map(int, shard.split("/"))
    if not 1 <= i <= n:
        raise ValueError("Use a one-based shard I/N with 1 <= I <= N.")
    if only is not None:
        wanted = set(only)
        unknown = wanted - {e.key for e in exercises}
        if unknown:
            raise ValueError(f"Unknown exercises: {', '.join(sorted(unknown))}")
        exercises = [e for e in exercises if e.key in wanted]
    if mode == "smoke":
        # Keep six languages in the smoke when a first-choice exercise is excluded.
        sample = []
        for lang in COUNTS:
            candidates = [e for e in exercises if e.lang == lang]
            if not candidates and only is not None:
                continue  # the filter left no exercise in this language
            sample.append(next((e for e in candidates if e.key not in exceptions), candidates[0]))
        exercises = sample
    return exercises[i-1::n]
