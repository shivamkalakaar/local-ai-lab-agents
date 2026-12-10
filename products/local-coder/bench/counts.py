"""Run only the upstream test files and read how many of their tests executed."""
import json
from pathlib import Path
import re
import shlex
import xml.etree.ElementTree as ET

from coder.tools.shell import detect_tests


def rust_targets(tests):
    # Cargo builds each top-level tests/*.rs file as one integration test target.
    return [Path(t).stem for t in tests if Path(t).parent == Path("tests") and Path(t).suffix == ".rs"]


def test_command(lang, work, tests):
    """The scorer's command for the upstream test files.

    Extra test files, unit tests inside solutions and doc tests don't run,
    so the self-check and the scorer count the same tests."""
    cmd = detect_tests(work)

    def listed(suffix):
        names = [shlex.quote(t) for t in tests if t.endswith(suffix)]
        if not names:
            raise ValueError(f"No upstream {suffix} test files")
        return " ".join(names)

    if lang == "python":
        return f"{cmd} {listed('.py')} --junitxml=.bench-count.xml"
    if lang == "javascript":
        # `npm test` runs `jest ./*`, which would also run any extra *.test.js file.
        return f"jest --runTestsByPath {listed('.js')} --json --outputFile=.bench-count.json"
    if lang == "rust":
        targets = rust_targets(tests)
        if not targets:
            raise ValueError("No upstream Rust integration tests")
        # Selecting targets also skips the library's unit tests and its doc tests.
        return cmd + "".join(f" --test {shlex.quote(t)}" for t in targets)
    return {
        "cpp": cmd + " -r xml -o .bench-count.xml",
        "go": "go test -json -count=1 ./...",
    }.get(lang, cmd)


def tests_run(lang, work, output, tests=()):
    def report_text(path):
        if path.resolve() != path or not path.is_file():
            raise ValueError("Missing or redirected test report")
        return path.read_text()

    try:
        if lang == "rust":
            summaries = re.findall(r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed;", output, re.M)
            return sum(int(p) + int(f) for p, f in summaries) if summaries else None
        if lang == "go":
            events = (json.loads(line) for line in output.splitlines() if line.startswith("{"))
            return sum(1 for e in events if e.get("Test") and e.get("Action") in {"pass", "fail"})
        if lang == "javascript":
            data = json.loads(report_text(work / ".bench-count.json"))
            return int(data["numPassedTests"]) + int(data["numFailedTests"])
        if lang == "java":
            files = list((work / "build/test-results/test").glob("TEST-*.xml"))
        else:
            files = [work / ".bench-count.xml"]
        if not files:
            return None
        cases = [case for path in files for case in ET.fromstring(report_text(path)).iter(
            "TestCase" if lang == "cpp" else "testcase") if case.find("skipped") is None]
        if lang == "cpp" and tests:
            # A solution header can declare its own Catch test cases. Count the upstream file's only.
            names = {Path(t).name for t in tests}
            cases = [c for c in cases if c.get("filename") is None or Path(c.get("filename")).name in names]
        return len(cases)
    except (ValueError, OSError, ET.ParseError, KeyError, TypeError):
        return None
