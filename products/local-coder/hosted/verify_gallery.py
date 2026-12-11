#!/usr/bin/env python3
"""Check that every challenge in the demo gallery is broken, and that its reference patch fixes it.

For each entry in gallery/manifest.json, in a clean temporary copy of gallery/<slug>/, this script

  1. runs setup_command (when there is one),
  2. runs test_command and requires it to FAIL,
  3. applies hosted/challenge-solutions/<slug>.patch,
  4. runs test_command again and requires it to PASS,

then prints a table. It also checks that the patch leaves test files alone and that the manifest's
file, line and failing-test counts match what it observes.

A challenge runs locally when this machine has its toolchain (Python 3.12, Node 22+, Go 1.22+ or
Rust). Otherwise it runs in one Modal CPU Sandbox (app "local-coder-gallery-verify", no GPU) whose
image has all four toolchains.

    python3 hosted/verify_gallery.py                        # local where possible
    uv run --no-project --with modal==1.7.0 python hosted/verify_gallery.py
    uv run --no-project --with modal==1.7.0 python hosted/verify_gallery.py --backend modal
    python3 hosted/verify_gallery.py invoicer -v            # one challenge, with test output
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_GALLERY = ROOT / "gallery"
DEFAULT_SOLUTIONS = HERE / "challenge-solutions"

MODAL_APP = "local-coder-gallery-verify"
GO_VERSION = "1.23.4"
NODE_VERSION = "22.12.0"

SKIP_DIRS = {"target", "node_modules", "__pycache__", ".pytest_cache", ".venv", ".git"}
CODE_SUFFIXES = {".py", ".go", ".js", ".mjs", ".cjs", ".rs"}
SETUP_TIMEOUT = 900
TEST_TIMEOUT = 600


# ---------------------------------------------------------------- toolchains


def _version(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _find_python() -> dict | None:
    candidates = [shutil.which("python3.12")]
    if shutil.which("uv"):
        candidates.append(_version(["uv", "python", "find", "3.12"]) or None)
    if sys.version_info[:2] == (3, 12):
        candidates.append(sys.executable)
    for exe in filter(None, candidates):
        if _version([exe, "-c", "import sys; print(sys.version_info[:2] == (3, 12))"]) == "True":
            return {"python": exe, "path": []}
    return None


def _find_node() -> dict | None:
    nvm = sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/v*/bin/node")), reverse=True)
    for exe in filter(None, [shutil.which("node"), *nvm, "/opt/homebrew/bin/node", "/usr/local/bin/node"]):
        m = re.match(r"v(\d+)\.", _version([exe, "--version"]))
        if m and int(m.group(1)) >= 22:
            return {"path": [str(Path(exe).parent)]}
    return None


def _find_go() -> dict | None:
    for exe in filter(None, [shutil.which("go"), "/usr/local/go/bin/go", "/opt/homebrew/bin/go"]):
        m = re.search(r"go1\.(\d+)", _version([exe, "version"]))
        if m and int(m.group(1)) >= 22:
            return {"path": [str(Path(exe).parent)]}
    return None


def _find_cargo() -> dict | None:
    for exe in filter(None, [shutil.which("cargo"), os.path.expanduser("~/.cargo/bin/cargo")]):
        if _version([exe, "--version"]).startswith("cargo "):
            return {"path": [str(Path(exe).parent)]}
    return None


FINDERS = {"python": _find_python, "javascript": _find_node, "go": _find_go, "rust": _find_cargo}
_found: dict[str, dict | None] = {}


def toolchain(language: str) -> dict | None:
    if language not in _found:
        _found[language] = FINDERS[language]()
    return _found[language]


# ---------------------------------------------------------------- counting


def count_code(project: Path) -> tuple[int, int]:
    files = lines = 0
    for dirpath, dirnames, filenames in os.walk(project):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in filenames:
            if Path(name).suffix in CODE_SUFFIXES:
                files += 1
                with open(Path(dirpath) / name, encoding="utf-8", errors="replace") as fh:
                    lines += sum(1 for _ in fh)
    return files, lines


def count_failures(language: str, output: str) -> int | None:
    if language == "python":
        found = re.findall(r"(\d+) failed", output)
        return int(found[-1]) if found else (0 if re.search(r"\d+ passed", output) else None)
    if language == "go":
        return len(re.findall(r"^--- FAIL: ", output, re.M))
    if language == "javascript":
        found = re.findall(r"^(?:# |ℹ )fail (\d+)", output, re.M)
        return int(found[-1]) if found else None
    if language == "rust":
        found = re.findall(r"test result: \w+\. \d+ passed; (\d+) failed", output)
        return sum(map(int, found)) if found else None
    return None


TEST_PATH = re.compile(r"(^|/)(tests?|__tests__)/|_test\.go$|\.test\.[cm]?js$|(^|/)test_[^/]*\.py$|_test\.py$")


def patched_files(patch: Path) -> list[str]:
    names = re.findall(r"^\+\+\+ b/(\S+)", patch.read_text(), re.M)
    return sorted(set(names))


# ---------------------------------------------------------------- local run


def _run(cmd: str, cwd: Path, env: dict, timeout: int) -> tuple[int, str, float]:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, shell=True, cwd=cwd, env=env, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        return proc.returncode, proc.stdout, time.monotonic() - start
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        return 124, out + f"\n[timed out after {timeout}s]", time.monotonic() - start


def _apply_patch(patch: Path, cwd: Path, env: dict) -> tuple[bool, str]:
    attempts = []
    if shutil.which("patch", path=env["PATH"]):
        attempts.append(f"patch -p1 --forward --batch -i {sh_quote(patch)}")
    if shutil.which("git", path=env["PATH"]):
        attempts.append(f"git apply --whitespace=nowarn {sh_quote(patch)}")
    log = ""
    for cmd in attempts:
        code, out, _ = _run(cmd, cwd, env, 60)
        log += f"$ {cmd}\n{out}"
        if code == 0:
            return True, log
    return False, log or "neither patch nor git is installed"


def sh_quote(p: Path | str) -> str:
    return "'" + str(p).replace("'", "'\\''") + "'"


def _base_env(extra_path: list[str]) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in {"VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "NODE_OPTIONS", "CONDA_PREFIX"}}
    env["PATH"] = os.pathsep.join([*extra_path, env.get("PATH", "/usr/bin:/bin")])
    env.update(PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1", GOTOOLCHAIN="local",
               CARGO_TERM_COLOR="never", NO_COLOR="1", FORCE_COLOR="0")
    return env


def check_local(entry: dict, gallery: Path, solutions: Path, verbose: bool) -> dict:
    slug, language = entry["slug"], entry["language"]
    result = {"slug": slug, "language": language, "kind": entry["kind"], "backend": "local",
              "expected_failing": entry.get("failing_tests"), "notes": []}
    tools = toolchain(language)
    if tools is None:
        result.update(verdict="NO TOOLCHAIN")
        return result
    patch = solutions / f"{slug}.patch"
    if not patch.is_file():
        result.update(verdict="NO PATCH")
        return result
    touched = patched_files(patch)
    if any(TEST_PATH.search(name) for name in touched):
        result["notes"].append("patch edits test files: " + ", ".join(n for n in touched if TEST_PATH.search(n)))

    with tempfile.TemporaryDirectory(prefix=f"gallery-{slug}-") as tmp:
        work = Path(tmp) / slug
        shutil.copytree(gallery / slug, work, ignore=shutil.ignore_patterns(*SKIP_DIRS))
        result["files"], result["lines"] = count_code(work)
        for key in ("files", "lines"):
            if entry.get(key) != result[key]:
                result["notes"].append(f"manifest {key}={entry.get(key)} but counted {result[key]}")

        extra = list(tools["path"])
        if language == "python":
            venv = Path(tmp) / "venv"
            subprocess.run([tools["python"], "-m", "venv", str(venv)], check=True, capture_output=True)
            extra.insert(0, str(venv / "bin"))
        env = _base_env(extra)
        if language == "python":
            env["VIRTUAL_ENV"] = str(Path(tmp) / "venv")

        def show(title: str, text: str) -> None:
            if verbose:
                print(f"\n----- {slug}: {title} -----\n{text.rstrip()}\n", flush=True)

        if entry.get("setup_command"):
            code, out, secs = _run(entry["setup_command"], work, env, SETUP_TIMEOUT)
            show("setup", out)
            result["setup_seconds"] = round(secs, 1)
            if code != 0:
                result.update(verdict="SETUP FAILED", log=out[-3000:])
                return result

        code, out, secs = _run(entry["test_command"], work, env, TEST_TIMEOUT)
        show("tests on the broken version", out)
        result.update(broken_exit=code, broken_failing=count_failures(language, out),
                      broken_seconds=round(secs, 1))
        if code == 0:
            result.update(verdict="BROKEN VERSION PASSES", log=out[-3000:])
            return result
        if result["broken_failing"] != entry.get("failing_tests"):
            result["notes"].append(
                f"manifest failing_tests={entry.get('failing_tests')} but observed {result['broken_failing']}")

        ok, log = _apply_patch(patch, work, env)
        if not ok:
            result.update(verdict="PATCH DOES NOT APPLY", log=log[-3000:])
            return result

        code, out, secs = _run(entry["test_command"], work, env, TEST_TIMEOUT)
        show("tests after the reference patch", out)
        result.update(patched_exit=code, patched_seconds=round(secs, 1))
        if code != 0:
            result.update(verdict="PATCHED VERSION FAILS", log=out[-3000:])
            return result
    result["verdict"] = "OK"
    return result


# ---------------------------------------------------------------- Modal run


def check_in_modal(slugs: list[str], gallery: Path, solutions: Path, verbose: bool) -> list[dict]:
    import modal  # only needed for this path

    ignore = ["**/target", "**/node_modules", "**/__pycache__", "**/.pytest_cache", "**/.venv"]
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ca-certificates", "curl", "gcc", "libc6-dev", "git", "patch", "xz-utils")
        .run_commands(
            f"curl -fsSL https://go.dev/dl/go{GO_VERSION}.linux-amd64.tar.gz | tar -C /usr/local -xz",
            f"curl -fsSL https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-linux-x64.tar.xz"
            " | tar -C /usr/local --strip-components=1 -xJ",
            "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable"
            " --no-modify-path",
        )
        .env({
            "PATH": "/root/.cargo/bin:/usr/local/go/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "GOTOOLCHAIN": "local",
        })
        .add_local_dir(gallery, "/verify/gallery", ignore=ignore)
        .add_local_dir(solutions, "/verify/solutions")
        .add_local_file(Path(__file__).resolve(), "/verify/verify_gallery.py")
    )
    app = modal.App.lookup(MODAL_APP, create_if_missing=True)
    print(f"Starting a Modal CPU Sandbox for: {', '.join(slugs)}", flush=True)
    sb = modal.Sandbox.create(app=app, image=image, cpu=2.0, memory=4096, timeout=1800,
                              tags={"purpose": "gallery-verify"})
    try:
        cmd = ["python", "/verify/verify_gallery.py", "--backend", "local", "--no-table",
               "--gallery", "/verify/gallery", "--solutions", "/verify/solutions",
               "--json-out", "/tmp/results.json", *(["-v"] if verbose else []), *slugs]
        proc = sb.exec(*cmd, timeout=1700)
        for line in proc.stdout:
            print(f"  [modal] {line}", end="", flush=True)
        proc.wait()
        err = proc.stderr.read()
        if proc.returncode not in (0, 1):
            print(err, file=sys.stderr)
        reader = sb.exec("cat", "/tmp/results.json")
        reader.wait()
        results = json.loads(reader.stdout.read())
        versions = sb.exec("bash", "-c", "python --version; node --version; go version; cargo --version")
        versions.wait()
        toolchains = " | ".join(versions.stdout.read().split("\n")).strip(" |")
    finally:
        sb.terminate()
    for r in results:
        r["backend"] = "modal"
        r.setdefault("notes", []).append(f"toolchains: {toolchains}")
    return results


# ---------------------------------------------------------------- report


def print_table(results: list[dict]) -> None:
    header = ["slug", "language", "kind", "backend", "files", "lines", "failing (manifest/seen)",
              "broken", "patched", "verified"]
    rows = []
    for r in results:
        seen = r.get("broken_failing")
        rows.append([
            r["slug"], r["language"], r["kind"], r["backend"],
            str(r.get("files", "-")), str(r.get("lines", "-")),
            f"{r.get('expected_failing')}/{'-' if seen is None else seen}",
            "fails" if r.get("broken_exit") not in (None, 0) else ("passes" if r.get("broken_exit") == 0 else "-"),
            "passes" if r.get("patched_exit") == 0 else ("fails" if r.get("patched_exit") is not None else "-"),
            "yes" if r["verdict"] == "OK" else f"NO: {r['verdict']}",
        ])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(header)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
    print()
    print(line(header))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for row in rows:
        print(line(row))
    for r in results:
        for note in r.get("notes", []):
            print(f"note [{r['slug']}]: {note}")
        if r["verdict"] != "OK" and r.get("log"):
            print(f"\n--- {r['slug']} log tail ---\n{r['log']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slugs", nargs="*", help="challenges to check (default: all)")
    parser.add_argument("--backend", choices=["auto", "local", "modal"], default="auto")
    parser.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--no-table", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true", help="print setup and test output")
    args = parser.parse_args()

    gallery, solutions = args.gallery.resolve(), args.solutions.resolve()
    if solutions.is_relative_to(gallery):
        sys.exit("reference solutions must live outside the gallery folder")
    manifest = json.loads((gallery / "manifest.json").read_text())
    entries = [e for e in manifest if not args.slugs or e["slug"] in args.slugs]
    missing = set(args.slugs) - {e["slug"] for e in entries}
    if missing:
        sys.exit(f"not in manifest: {', '.join(sorted(missing))}")

    local, remote = [], []
    for e in entries:
        if args.backend == "modal" or (args.backend == "auto" and toolchain(e["language"]) is None):
            remote.append(e)
        else:
            local.append(e)

    results: dict[str, dict] = {}
    for e in local:
        print(f"checking {e['slug']} ({e['language']}) locally ...", flush=True)
        results[e["slug"]] = check_local(e, gallery, solutions, args.verbose)
    if remote:
        for r in check_in_modal([e["slug"] for e in remote], gallery, solutions, args.verbose):
            results[r["slug"]] = r

    ordered = [results[e["slug"]] for e in entries]
    if args.json_out:
        args.json_out.write_text(json.dumps(ordered, indent=2))
    if not args.no_table:
        print_table(ordered)
    return 0 if all(r["verdict"] == "OK" for r in ordered) else 1


if __name__ == "__main__":
    sys.exit(main())
