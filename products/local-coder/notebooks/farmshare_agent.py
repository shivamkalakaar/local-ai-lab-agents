"""Run the normal Local Coder CLI and independently check the example's code."""

import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


PRODUCT = Path(__file__).resolve().parents[1]
EXAMPLE = PRODUCT / "pilot/vendor/polyglot-benchmark/python/exercises/practice/phone-number"


def run_agent(api, workspace, task, test_command, work):
    events = work / "agent-events.jsonl"
    argv = [sys.executable, "-B", "-m", "coder.cli", "run-task", "--workspace", str(workspace),
            "--state-dir", str(work / "agent-state"), "--base-url", api + "/v1", "--json"]
    if test_command:
        argv.extend(["--test-command", test_command])
    argv.extend(["--", task])
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    with events.open("w") as stream:
        proc = subprocess.run(argv, cwd=PRODUCT, env=env, stdout=stream)
    records = [json.loads(line) for line in events.read_text().splitlines()]
    end = next((e for e in reversed(records) if e["type"] == "end"), {})
    return dict(ok=proc.returncode == 0 and end.get("status") == "done", status=end.get("status"),
                calls=end.get("calls"), malformed=end.get("malformed"), answer=end.get("text"),
                tools=[e["name"] for e in records if e["type"] == "tool_result" and e["status"] == "ok"],
                workspace=str(workspace), events=str(events))


def check_example(api, work):
    source, tests = "phone_number.py", "phone_number_test.py"
    workspace = work / "phone-number"
    grading = work / "original-tests"
    for folder in (workspace, grading):
        folder.mkdir()
        for file in (source, tests):
            shutil.copyfile(EXAMPLE / file, folder / file)

    def grade():
        return subprocess.run([sys.executable, "-B", "-m", "unittest", "-q", "phone_number_test"],
                              cwd=grading, capture_output=True, text=True, timeout=60)

    before = grade()
    if before.returncode != 1 or "Ran " not in before.stderr or "FAILED (" not in before.stderr:
        raise RuntimeError("The original exercise did not produce its expected failing test result.")
    result = run_agent(api, workspace,
                       "Implement PhoneNumber in phone_number.py. Read the starter and the existing tests "
                       "to determine the behavior. Keep the tests unchanged and run them to verify your work.",
                       "python -m unittest -q phone_number_test", work)
    shutil.copyfile(workspace / source, grading / source)
    after = grade()
    original = (EXAMPLE / source).read_text().splitlines(keepends=True)
    edited = (grading / source).read_text().splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(original, edited, fromfile="a/" + source, tofile="b/" + source))
    (work / "agent.patch").write_text(diff)
    tests_intact = (EXAMPLE / tests).read_bytes() == (workspace / tests).read_bytes()
    return {**result, "ok": result["ok"] and after.returncode == 0 and bool(diff) and tests_intact,
            "exercise": "phone-number", "baseline": before.stderr.strip().splitlines()[-1],
            "verification": after.stderr.strip(), "original_tests_unchanged": tests_intact, "patch": diff}
