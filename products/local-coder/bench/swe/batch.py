"""Run bench.swe.run over whole splits with a pool of workers against one served model (LC3 Phase 1 baselines and
the S11 search evaluations).

  python -m bench.swe.batch --split search gate --out RUN --base-url http://127.0.0.1:8080/v1 --profile P \
         [--model M] [--harness-config H.toml] [--workers 6] [--task-timeout 2700] [--limit N]

Each task runs in its own process and writes RUN/<instance_id>/result.json; finished tasks are skipped, so a re-run
resumes. A task that exceeds --task-timeout (wall clock, the same for every model and harness) is killed with its
process group and recorded as unresolved with status "task_timeout". RUN/summary.json holds the resolved counts per
split and language, recomputed from every result.json on each call.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import SPLITS, write_json


def split_ids(names, limit=None):
    ids = []
    for name in names:
        rows = [line.strip() for line in (SPLITS / f"{name}.txt").read_text().splitlines() if line.strip()]
        ids += [(name, iid) for iid in rows[:limit]]
    return ids


def run_one(split, iid, out, args):
    dest = out / iid
    if (dest / "result.json").exists():
        return "skipped"
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "-m", "bench.swe.run", iid, "--out", str(dest), "--base-url", args.base_url,
           "--scratch", args.scratch, "--command-timeout", str(args.command_timeout)]
    for flag, value in (("--profile", args.profile), ("--model", args.model), ("--harness-config", args.harness_config),
                        ("--max-calls", args.max_calls)):
        if value is not None:
            cmd += [flag, str(value)]
    t0 = time.monotonic()
    with (dest / "runner.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=args.task_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            write_json(dest / "result.json", dict(instance_id=iid, split=split, resolved=False, status="task_timeout",
                                                  task_timeout=args.task_timeout,
                                                  total_s=round(time.monotonic() - t0, 1)))
            return "task_timeout"
    if not (dest / "result.json").exists():
        write_json(dest / "result.json", dict(instance_id=iid, split=split, resolved=False, status="runner_error",
                                              returncode=proc.returncode, total_s=round(time.monotonic() - t0, 1)))
        return "runner_error"
    return "done"


def summarize(out, ids):
    counts = defaultdict(lambda: dict(tasks=0, resolved=0))
    statuses = defaultdict(int)
    for split, iid in ids:
        path = out / iid / "result.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        for key in (split, f"{split}/{r.get('language', '?')}", "all"):
            counts[key]["tasks"] += 1
            counts[key]["resolved"] += bool(r.get("resolved"))
        statuses[r.get("status") or "?"] += 1
    summary = dict(expected=len(ids), finished=counts["all"]["tasks"], statuses=dict(statuses),
                   counts=dict(sorted(counts.items())))
    write_json(out / "summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", nargs="+", required=True, choices=["search", "gate", "test", "fresh"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--profile")
    p.add_argument("--model")
    p.add_argument("--harness-config", type=Path)
    p.add_argument("--max-calls", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--task-timeout", type=int, default=2700)
    p.add_argument("--command-timeout", type=int, default=300)
    p.add_argument("--limit", type=int, help="first N tasks of each split (smoke runs)")
    p.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    ids = split_ids(args.split, args.limit)
    write_json(args.out / "batch.json", dict(argv=sys.argv[1:], tasks=len(ids), started=time.strftime("%Y-%m-%dT%H:%M:%S")))
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, split, iid, args.out, args): iid for split, iid in ids}
        for future in futures:
            print(futures[future], future.result(), flush=True)
    summary = summarize(args.out, ids)
    print(json.dumps(summary["counts"].get("all", {})), summary["statuses"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
