"""Validate a proposed harness variant before any GPU evaluation.

  python -m search.validate --archive A --variant vNNN [--no-tests] [--force]

Checks, in order (the first failures skip the later, slower checks):
1. Every path the proposer changed is on the allow-list of editable files (an allow-list, not a deny-list):
   harness/harness.toml, harness/prompts/<name>.txt|.md, harness/tools/<name>.py and predicted_fix.txt.
   scratch/ is allowed and discarded. Anything else, such as reference/coder/guard.py, rejects the variant.
2. The variant folder holds only editable files (no links), within size limits, and a predicted fix.
3. harness.toml parses; every file it names is in harness/prompts/; tool modules pass search/toolcheck.py and
   register every name in `variants`; HarnessConfig.load succeeds.
4. Its content hash (config without the name, plus tool sources) differs from every other variant's.
5. A small test subset passes with the variant loaded as the default harness (variant_plugin.py): the guard
   tests, the reply-repair tests and variant_checks.py. The subset first runs with the default harness; if that
   fails, the environment is broken and the job fails without a verdict.
The result goes to variants/vNNN/validation.json.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from .archive import Archive, content_hash, now, write_json
from .toolcheck import check_source, prompt_file_problems

HERE = Path(__file__).resolve().parent
EDITABLE = [re.compile(p) for p in (
    r"harness/harness\.toml",
    r"harness/prompts/[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:txt|md)",
    r"harness/tools/[a-z][a-z0-9_]*\.py",
    r"predicted_fix\.txt",
)]
DISCARDED = [re.compile(r"scratch/.+")]
MAX_FILE_BYTES = 64 * 1024
MAX_TOTAL_BYTES = 512 * 1024
TEST_FILES = ("conftest.py", "test_workspace.py", "test_repair.py")
VALIDATION_TESTS = (
    "tests/test_workspace.py::test_deny",
    "tests/test_workspace.py::test_shell_literal_code_and_unfinished_quotes",
    "tests/test_workspace.py::test_guard_rejects_outside_interpreter_operands",
    "tests/test_workspace.py::test_guard_allows_arithmetic_and_literal_patterns",
    "tests/test_workspace.py::test_guard_rejects_programs_hidden_from_the_operand_check",
    "tests/test_workspace.py::test_guard_allows_ordinary_pipes_and_literal_text",
    "tests/test_workspace.py::test_probe_table_allows",
    "tests/test_workspace.py::test_probe_table_refuses",
    "tests/test_repair.py",
    "tests/test_s11_variant.py",
)
TEST_TIMEOUT = 900


class EnvironmentBroken(RuntimeError):
    """The validation tests fail with the default harness, so they cannot judge a variant."""


def editable(rel):
    return any(p.fullmatch(rel) for p in EDITABLE)


def allowed_change(rel):
    return editable(rel) or any(p.fullmatch(rel) for p in DISCARDED)


def check_changes(changes):
    paths = sorted({*changes.get("added", []), *changes.get("modified", []), *changes.get("removed", [])})
    return [f"change to {p} is outside the editable files" for p in paths if not allowed_change(p)]


def check_files(harness_dir):
    problems, size = [], 0
    for path in sorted(harness_dir.rglob("*")):
        rel = "harness/" + path.relative_to(harness_dir).as_posix()
        if path.is_symlink():
            problems.append(f"{rel} is a link")
        elif path.is_file():
            if not editable(rel):
                problems.append(f"{rel} is not an editable file")
            n = path.stat().st_size
            size += n
            if n > MAX_FILE_BYTES:
                problems.append(f"{rel} is larger than {MAX_FILE_BYTES} bytes")
    if size > MAX_TOTAL_BYTES:
        problems.append(f"the variant's files total more than {MAX_TOTAL_BYTES} bytes")
    if not (harness_dir / "harness.toml").is_file():
        problems.append("harness/harness.toml is missing")
    return problems


def check_config(harness_dir):
    """(problems, HarnessConfig or None)."""
    from coder.harness_config import HarnessConfig

    try:
        raw = tomllib.loads((harness_dir / "harness.toml").read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        return [f"harness.toml does not parse: {e}"], None
    problems = prompt_file_problems(raw, harness_dir)
    registered = []
    for path in sorted((harness_dir / "tools").glob("*.py")):
        found, names = check_source(path.read_text(), f"harness/tools/{path.name}")
        problems += found
        registered += names
    named = raw.get("variants", [])
    for name in named if isinstance(named, list) else []:
        if name not in registered:
            problems.append(f"variants names {name!r}, but no module in harness/tools registers it")
    if problems:
        return problems, None
    try:
        return [], HarnessConfig.load(harness_dir / "harness.toml")
    except (OSError, ValueError, TypeError) as e:
        return [f"HarnessConfig.load failed: {e}"], None


def build_code_tree(archive, vid):
    """variants/vNNN/code: a copy of coder/ plus the variant's tool modules, the frozen bench/ by link, and the
    validation test subset. Evaluations run from this folder, so the variant's tool modules are importable."""
    base, dest = archive.code_root(), archive.code_dir(vid)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(base / "coder", dest / "coder", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    target = dest / "coder" / "tools" / "variants"
    for module in sorted((archive.harness_dir(vid) / "tools").glob("*.py")):
        if (target / module.name).exists():
            raise ValueError(f"harness/tools/{module.name} would replace a module in coder/tools/variants/")
        shutil.copy2(module, target / module.name)
    (dest / "bench").symlink_to(base / "bench", target_is_directory=True)
    (dest / "tests").mkdir()
    for name in TEST_FILES:
        shutil.copy2(base / "tests" / name, dest / "tests" / name)
    shutil.copy2(HERE / "variant_checks.py", dest / "tests" / "test_s11_variant.py")
    shutil.copy2(HERE / "variant_plugin.py", dest / "s11_variant_plugin.py")
    (dest / "pytest.ini").write_text("[pytest]\ntestpaths = tests\npythonpath = .\naddopts = -p no:cacheprovider\n")
    return dest


def run_tests(code_dir, config=None, timeout=TEST_TIMEOUT):
    env = {k: v for k, v in os.environ.items() if not k.startswith("S11_")}
    env.update(PYTHONPATH=str(code_dir), PYTHONDONTWRITEBYTECODE="1")
    if config is not None:
        env["S11_VARIANT_CONFIG"] = str(config)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "s11_variant_plugin", "-c", "pytest.ini", "--rootdir", ".",
           *VALIDATION_TESTS]
    try:
        proc = subprocess.run(cmd, cwd=code_dir, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout} s"
    return proc.returncode, (proc.stdout + proc.stderr)[-3000:]


def validate(archive, vid, *, tests=True):
    folder = archive.harness_dir(vid)
    meta = archive.meta(vid) or {}
    checks, problems = {}, []
    problems += check_changes(meta.get("changes", {}))
    problems += check_files(folder)
    if not (meta.get("predicted_fix") or "").strip():
        problems.append("no predicted fix: predicted_fix.txt is empty or missing")
    checks["paths"] = not problems
    config = digest = chash = None
    if not problems:
        found, config = check_config(folder)
        problems += found
        checks["config"] = not found
    if config is not None:
        digest, chash = config.digest(), content_hash(folder)
        for other in archive.variants():
            if other != vid and (archive.meta(other) or {}).get("content_hash") == chash:
                problems.append(f"same harness as {other} (content hash {chash[:12]})")
        checks["distinct"] = not problems
    if not problems:
        try:
            code = build_code_tree(archive, vid)
        except (OSError, ValueError) as e:
            problems.append(f"code tree: {e}")
        else:
            checks["code_tree"] = str(code.relative_to(archive.root))
            if tests:
                rc, tail = run_tests(code)
                if rc != 0:
                    raise EnvironmentBroken(f"validation tests fail with the default harness:\n{tail}")
                rc, tail = run_tests(code, archive.harness_file(vid))
                checks["tests"] = dict(passed=rc == 0, returncode=rc, tail=tail if rc else "")
                if rc != 0:
                    problems.append("validation tests fail with the variant loaded")
            else:
                checks["tests"] = "skipped"
    result = dict(variant=vid, ok=not problems, reasons=problems, checks=checks, digest=digest, content_hash=chash,
                  validated=now())
    if chash:
        archive.write_meta(vid, dict(meta, digest=digest, content_hash=chash))
    write_json(archive.variant_dir(vid) / "validation.json", result)
    archive.log("validated", variant=vid, ok=result["ok"], reasons=problems)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--no-tests", action="store_true")
    p.add_argument("--force", action="store_true", help="validate again even if validation.json exists")
    args = p.parse_args(argv)
    archive = Archive(args.archive)
    if archive.validation(args.variant) is not None and not args.force:
        print(f"{args.variant} is already validated.")
        return 0
    result = validate(archive, args.variant, tests=not args.no_tests)
    print(("valid" if result["ok"] else "invalid: " + "; ".join(result["reasons"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
