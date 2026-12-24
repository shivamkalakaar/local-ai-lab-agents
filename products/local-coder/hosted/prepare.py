"""Prepare one visitor's workspace inside the Sandbox, while the model loads (called by entrypoint.sh).

Reads LC_SOURCE (JSON: {"kind": "starter" | "blank" | "gallery" | "github" | "zip", ...}) and LC_TEST_COMMAND from the
environment. Writes the workspace path to $RUN/workspace and the test command (possibly empty) to $RUN/test-command.
On failure it writes a short reason to $RUN/prepare-error, which the visitor sees, and exits 1.
"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from importlib.metadata import distribution
from pathlib import Path, PurePosixPath

RUN = Path(os.environ.get("RUN", "/tmp/lc"))
WORK = Path("/work")
GITHUB = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}?(\.git)?/?$")
ZIP_BYTES, UNPACKED_BYTES, ZIP_FILES = 10 * 2**20, 50 * 2**20, 5000
CLONE_BYTES, CLONE_FILES = 200 * 2**20, 20000


class Refused(Exception):
    """A reason the visitor can act on."""


def package_dir(name: str) -> Path:
    return Path(str(distribution("local-coder").locate_file(f"coder/{name}")))


def check_zip(path: Path) -> list[zipfile.ZipInfo]:
    """The same limits as the broker: size, file count, unpacked size, and no absolute, parent or linked paths."""
    if path.stat().st_size > ZIP_BYTES:
        raise Refused("The archive exceeds 10 MB.")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise Refused("The upload is not a valid zip archive.")
    entries = archive.infolist()
    if len(entries) > ZIP_FILES:
        raise Refused("The archive contains more than 5,000 entries.")
    if sum(e.file_size for e in entries) > UNPACKED_BYTES:
        raise Refused("The archive exceeds 50 MB when unpacked.")
    for e in entries:
        name = PurePosixPath(e.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts or re.match(r"^[A-Za-z]:", e.filename):
            raise Refused("The archive contains an absolute or parent-relative path.")
        if stat.S_ISLNK(e.external_attr >> 16):
            raise Refused("The archive contains a symbolic link.")
    return entries


def unpack(path: Path, target: Path) -> Path:
    entries = check_zip(path)
    with zipfile.ZipFile(path) as archive:
        archive.extractall(target, members=entries)
    # Archives made from a folder (and GitHub's "Download ZIP") wrap everything in one top-level directory.
    children = [c for c in target.iterdir() if c.name != "__MACOSX"]
    shutil.rmtree(target / "__MACOSX", ignore_errors=True)
    return children[0] if len(children) == 1 and children[0].is_dir() else target


def clone(url: str, target: Path) -> Path:
    if not GITHUB.match(url):
        raise Refused("Only public https://github.com/<owner>/<repository> addresses are accepted.")
    env = {"PATH": os.environ["PATH"], "HOME": "/tmp", "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1"}
    try:
        subprocess.run(["git", "clone", "--depth", "1", "--single-branch", "--no-tags", "--", url, str(target)],
                       env=env, check=True, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        raise Refused("The repository could not be cloned within 90 seconds.")
    except subprocess.CalledProcessError:
        raise Refused("The repository could not be cloned. Confirm that it exists and is public.")
    files = [p for p in target.rglob("*") if p.is_file() and ".git" not in p.relative_to(target).parts]
    if len(files) > CLONE_FILES or sum(p.stat().st_size for p in files) > CLONE_BYTES:
        shutil.rmtree(target, ignore_errors=True)
        raise Refused("The repository exceeds the limits of 20,000 files or 200 MB.")
    return target


def has_tests(root: Path, patterns) -> bool:
    for pattern in patterns:
        for path in root.rglob(pattern):
            if not any(p in {"node_modules", ".venv", "target", "build", "dist", ".git"} for p in path.parts):
                return True
    return False


def detect_test_command(root: Path) -> str:
    """A conventional test command for the project's build system, or "" when none is apparent."""
    if (root / "package.json").exists():
        try:
            scripts = json.loads((root / "package.json").read_text()).get("scripts") or {}
        except (OSError, ValueError):
            scripts = {}
        if "test" in scripts and "no test specified" not in str(scripts["test"]):
            return "npm install --no-audit --no-fund --loglevel=error && npm test"
    if (root / "go.mod").exists():
        return "go test ./..."
    if (root / "Cargo.toml").exists():
        return "cargo test"
    if (root / "pom.xml").exists():
        return "mvn -q -B test"
    if (root / "gradlew").exists():
        return "sh ./gradlew test --no-daemon -q"
    python = has_tests(root, ["test_*.py", "*_test.py"])
    if python:
        install = ""
        if (root / "requirements.txt").exists():
            install = "pip install -q -r requirements.txt && "
        elif (root / "pyproject.toml").exists() or (root / "setup.py").exists():
            install = "pip install -q -e . && "
        return install + "python -m pytest -q"
    if (root / "CMakeLists.txt").exists():
        return "cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug && cmake --build build -j2 && ctest --test-dir build --output-on-failure"
    makefile = next((root / n for n in ("Makefile", "makefile", "GNUmakefile") if (root / n).exists()), None)
    if makefile and re.search(r"^test\s*:", makefile.read_text(errors="replace"), re.M):
        return "make test"
    return ""


def run_setup(root: Path, command: str) -> None:
    """Install a gallery challenge's dependencies with the same environment the agent's commands receive."""
    from coder.guard import clean_env
    result = subprocess.run(["/bin/sh", "-c", command], cwd=root, env=clean_env(root),
                            capture_output=True, text=True, timeout=240)
    (RUN / "setup.log").write_text(result.stdout[-20000:] + result.stderr[-20000:])
    if result.returncode:
        raise Refused("The challenge's dependencies could not be installed.")


def main() -> None:
    source = json.loads(os.environ.get("LC_SOURCE") or '{"kind": "starter"}')
    kind, test = source.get("kind"), (os.environ.get("LC_TEST_COMMAND") or "").strip()
    WORK.mkdir(parents=True, exist_ok=True)
    if kind == "gallery":
        manifest = json.loads((package_dir("gallery") / "manifest.json").read_text())
        entry = next((c for c in manifest if c["slug"] == source.get("slug")), None)
        if not entry:
            raise Refused("The requested challenge does not exist.")
        root = WORK / entry["slug"]
        shutil.copytree(package_dir("gallery") / entry["slug"], root)
        if entry.get("setup_command"):
            run_setup(root, entry["setup_command"])
        test = test or entry["test_command"]
    elif kind == "github":
        url = str(source.get("url", "")).strip()
        root = clone(url, WORK / re.sub(r"\.git$", "", url.rstrip("/").rsplit("/", 1)[-1]))
    elif kind == "zip":
        upload = RUN / "upload.zip"
        for _ in range(240):  # the page uploads right after the session starts
            if (RUN / "upload.done").exists():
                break
            time.sleep(0.5)
        else:
            raise Refused("No archive was received.")
        root = unpack(upload, WORK / "project")
        upload.unlink(missing_ok=True)
    elif kind == "blank":  # a typed task with no repository: an empty folder
        root = WORK / "workspace"
        root.mkdir()
    else:
        root = WORK / "pacekit-starter"
        shutil.copytree(package_dir("starter"), root)
        test = test or "python -m unittest discover -s tests"
    test = test or detect_test_command(root)
    (RUN / "test-command").write_text(test)
    (RUN / "workspace").write_text(str(root))


if __name__ == "__main__":
    try:
        main()
    except Refused as reason:
        (RUN / "prepare-error").write_text(str(reason))
        sys.exit(1)
    except Exception as error:  # an unexpected failure; the visitor sees a generic message, the log keeps the detail
        print("prepare failed:", repr(error), file=sys.stderr)
        (RUN / "prepare-error").write_text("The workspace could not be prepared.")
        sys.exit(1)
