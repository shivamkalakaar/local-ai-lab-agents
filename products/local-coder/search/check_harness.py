"""Check the harness variant in harness/ before you finish. From the workspace root:

    python reference/check_harness.py

It loads harness/harness.toml the way Local Coder will, checks that every prompt file sits in harness/prompts/,
runs the static checks on harness/tools/*.py (see reference/toolcheck.py), imports the tool modules and builds
the tool list once. It prints OK and the tool list, or the problems it found. It changes no files.
"""

import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "harness"
sys.path.insert(0, str(HERE))


class _NoModel:
    hosted = False
    n_ctx = 65536

    def count(self, messages, tools, effort):
        return 0

    def complete(self, *args, **kwargs):
        raise RuntimeError("check_harness.py does not call a model.")


def problems(harness=HARNESS):
    from toolcheck import check_source, prompt_file_problems

    found = []
    try:
        raw = tomllib.loads((harness / "harness.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return [f"harness.toml does not parse: {e}"], None
    found += prompt_file_problems(raw, harness)
    registered = []
    for path in sorted((harness / "tools").glob("*.py")):
        p, names = check_source(path.read_text(), f"tools/{path.name}")
        found += p
        registered += names
    for name in raw.get("variants", []) if isinstance(raw.get("variants"), list) else []:
        if name not in registered:
            found.append(f"variants names {name!r}, but no module in harness/tools registers it")
    return found, raw


def main():
    found, _ = problems()
    if not found:
        from coder.harness_config import HarnessConfig
        from coder.loop import Session
        from coder.tools import variants

        try:
            config = HarnessConfig.load(HARNESS / "harness.toml")
            variants.__path__.append(str(HARNESS / "tools"))
            scratch = HERE.parent / "scratch"
            with tempfile.TemporaryDirectory(dir=scratch if scratch.is_dir() else None) as tmp:
                work = Path(tmp) / "work"
                work.mkdir()
                session = Session(_NoModel(), work, Path(tmp) / "state", harness=config)
                tools = list(session.tools)
        except Exception as e:  # noqa: BLE001 - report any load or build error to the proposer
            found.append(f"{type(e).__name__}: {e}")
    if found:
        print("NOT OK. Fix these before you finish:")
        print("\n".join(f"- {p}" for p in found))
        return 1
    print(f"OK. Config digest {config.digest()[:12]}. Tools: {', '.join(tools)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
