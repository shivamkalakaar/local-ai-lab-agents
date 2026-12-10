"""Own the model process for one notebook execution."""
import argparse
from pathlib import Path
import subprocess
import sys

from .protocol import CONFIG, atomic_json
from .run import read
from .server import start, stop


def smoke_gate(out, vendor):
    """Return why the full run can't start yet, or None."""
    from .report import report
    from .protocol import catalog, select
    reference = out/"smoke/config.json"
    if not reference.exists():
        return "Run the smoke on this freeze and review it before starting the full run."
    smoke = read(reference)
    frozen = smoke.get("protocol", {}).get("coder_snapshot")
    if frozen != CONFIG["coder_snapshot"]:
        return (f"The smoke ran on freeze {frozen}, but this notebook is freeze {CONFIG['coder_snapshot']}. "
                "Run and review the smoke on this freeze, in a new Drive folder.")
    if smoke["protocol"] != CONFIG:
        return "The smoke used other protocol settings than this freeze. Run and review the smoke again."
    # The report checks that every smoke row was made under this smoke configuration.
    stats = report(reference.parent, select(catalog(vendor), "smoke", "1/1", smoke.get("exceptions", {})))
    if stats["scored"] != 18:
        return "Complete and review all 18 smoke sessions before starting the full run."
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--shard", required=True)
    for name in ("cache", "vendor", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    slots = None
    reference = a.out/"smoke/config.json"
    if reference.exists():
        slots = read(reference)["server"]["parallel"]
    if a.mode == "full" and (problem := smoke_gate(a.out, a.vendor)):
        p.error(problem)
    folder = Path("/content/lc-c1-model")
    record = folder/"server.json"
    proc, base, measurements = start(folder, record, a.out/"build", expected_slots=slots)
    try:
        if reference.exists() and read(reference)["server"] != read(record):
            p.error("This shard's executable or flags differ from the smoke configuration.")
        if measurements:
            atomic_json(a.out/"smoke"/("slots-"+a.shard.replace("/","-")+".json"), measurements)
        return subprocess.call([sys.executable, "-m", "bench.run", "--mode", a.mode, "--shard", a.shard,
            "--vendor", a.vendor, "--cache", a.cache, "--out", a.out, "--base-url", base, "--server-record", record])
    finally:
        stop(proc)


if __name__ == "__main__":
    sys.exit(main())
