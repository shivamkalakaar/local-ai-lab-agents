"""Inside a measurement Sandbox (copied there by measure.py): run Local Coder headless on gallery challenges and score
each run against the challenge's original tests. Prints one JSON line per run.

    python measure_runner.py --slugs invoicer,ratelimit --runs 5 --limit 900 --logs /tmp/measure
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
from importlib.metadata import distribution
from pathlib import Path

os.environ.update(LOCAL_CODER_SHARE_NET="1", LOCAL_CODER_CACHE_DIR="/cache")  # the demonstration's settings
from coder.guard import clean_env  # noqa: E402

GALLERY = Path(str(distribution("local-coder").locate_file("coder/gallery")))
TEST_DIRS = {"tests", "test", "__tests__", "spec"}
TEST_NAME = re.compile(r"^(test_.*\.py|.*_test\.py|conftest\.py|.*_test\.go|.*\.(test|spec)\.[cm]?[jt]sx?)$")
# Test configuration that an agent could edit to skip tests; restored with the tests before scoring.
TEST_CONFIG = {"pytest.ini", "tox.ini", "setup.cfg", "jest.config.js", "jest.config.ts", "vitest.config.js",
               "vitest.config.ts", ".mocharc.json", ".mocharc.js"}


def is_test(rel: Path) -> bool:
    return bool(set(rel.parts[:-1]) & TEST_DIRS) or bool(TEST_NAME.match(rel.name)) or rel.name in TEST_CONFIG


def files(root: Path):
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if path.is_file() and not set(rel.parts) & {"node_modules", "target", ".venv", "__pycache__", ".local-coder"}:
            yield rel


def restore_tests(original: Path, work: Path) -> None:
    """Put back every original test file, remove test files the agent added, and restore package.json's scripts."""
    for rel in files(work):
        if is_test(rel) and not (original / rel).exists():
            (work / rel).unlink()
    for rel in files(original):
        if is_test(rel):
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original / rel, work / rel)
    if (original / "package.json").exists() and (work / "package.json").exists():
        mine, theirs = json.loads((original / "package.json").read_text()), json.loads((work / "package.json").read_text())
        theirs["scripts"] = mine.get("scripts", {})
        (work / "package.json").write_text(json.dumps(theirs, indent=2) + "\n")


def shell(command: str, cwd: Path, timeout: int):
    try:
        r = subprocess.run(["/bin/sh", "-c", command], cwd=cwd, env=clean_env(cwd), capture_output=True, text=True,
                           timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return "timeout", ""


def one_run(entry: dict, index: int, limit: int, logs: Path) -> dict:
    original = GALLERY / entry["slug"]
    work = Path("/work") / f"{entry['slug']}-{index}"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(original, work)
    if entry.get("setup_command"):
        code, tail = shell(entry["setup_command"], work, 300)
        if code != 0:
            return {"slug": entry["slug"], "run": index, "solved": False, "error": "setup failed", "tail": tail[-500:]}
    log = logs / f"{entry['slug']}-{index}.jsonl"
    argv = ["python", "-m", "coder.cli", "run-task", "--auto", "--json", "--workspace", str(work),
            "--state-dir", f"/tmp/state-{entry['slug']}-{index}", "--base-url", "http://127.0.0.1:8080/v1",
            "--test-command", entry["test_command"], entry["task"]]
    start, timed_out = time.time(), False
    with log.open("w") as out:
        proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.DEVNULL, env={**os.environ})
        try:
            proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            timed_out = True
    seconds = round(time.time() - start, 1)
    events = []
    for line in log.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    end = next((e for e in reversed(events) if e.get("type") == "end"), {})
    usage = [e for e in events if e.get("type") == "usage"]
    restore_tests(original, work)
    code, tail = shell(entry["test_command"], work, 300)
    return {"slug": entry["slug"], "run": index, "solved": code == 0, "seconds": seconds, "timed_out": timed_out,
            "status": end.get("status", "timeout" if timed_out else "no_end_event"), "calls": end.get("calls"),
            "malformed": end.get("malformed"), "model_requests": len(usage),
            "prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in usage),
            "completion_tokens": sum(e.get("completion_tokens") or 0 for e in usage),
            "test_tail": tail[-600:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slugs", required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=900)
    parser.add_argument("--logs", type=Path, default=Path("/tmp/measure"))
    args = parser.parse_args()
    args.logs.mkdir(parents=True, exist_ok=True)
    manifest = {c["slug"]: c for c in json.loads((GALLERY / "manifest.json").read_text())}
    for index in range(1, args.runs + 1):  # interleave challenges so a late failure does not cost a whole challenge
        for slug in args.slugs.split(","):
            print(json.dumps(one_run(manifest[slug], index, args.limit, args.logs)), flush=True)


if __name__ == "__main__":
    main()
