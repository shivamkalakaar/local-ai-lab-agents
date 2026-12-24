"""Gold-twice / empty-once validation of built tasks, network off, a fresh grade container per run.

  python -m bench.swe.validate BATCH_FILE --shard I/N      (validate.sbatch runs one shard per array task)

A task is kept when the empty patch fails and the gold patch passes twice (host grade.py; the container's own
reward is recorded as a cross-check). Results: ROOT/validation/<id>.json, run logs in ROOT/validation/<id>/.
"""
import argparse
import os
import time
from pathlib import Path

from .common import ROOT, load_task, task_dir, write_json
from .taskenv import TaskEnv


def verdict(runs):
    empty, g1, g2 = runs["empty"], runs["gold1"], runs["gold2"]
    if any(r.get("test_patch_failed") for r in runs.values()):
        return "test_patch_apply_failed"
    if g1.get("status") == "patch_apply_failed" or g2.get("status") == "patch_apply_failed":
        return "gold_patch_apply_failed"
    if any(r.get("test_reason") == "timed out" for r in runs.values()):
        return "timeout"
    if empty.get("resolved"):
        return "empty_passes"
    if g1.get("resolved") and g2.get("resolved"):
        return "ok"
    if g1.get("resolved") or g2.get("resolved"):
        return "gold_flaky"
    passed = [(r.get("f2p") or [0])[0] + (r.get("p2p") or [0])[0] for r in (g1, g2)]
    return "gold_passes_nothing" if passed == [0, 0] else "gold_fails"  # the first usually means a broken test command


def validate(iid, root=ROOT, scratch=None):
    task = load_task(iid, root)
    sif = Path(root) / "sif" / f"{iid}.sif"
    out = Path(root) / "validation" / iid
    env = TaskEnv(task, sif, scratch, root=root)
    t0 = time.monotonic()
    runs = {"empty": env.grade(None, out=out / "empty")}
    solution = task_dir(iid, root) / "solution"
    runs["gold1"] = env.grade(None, out=out / "gold1", solution=solution)
    runs["gold2"] = env.grade(None, out=out / "gold2", solution=solution)
    rec = dict(instance_id=iid, split=task["split"], language=task["language"], verdict=verdict(runs),
               runs=runs, seconds=round(time.monotonic() - t0, 1), node=os.uname().nodename)
    write_json(Path(root) / "validation" / f"{iid}.json", rec)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("batch", type=Path)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    p.add_argument("--redo", action="store_true")
    args = p.parse_args(argv)
    i, n = map(int, args.shard.split("/"))
    ids = [x for x in args.batch.read_text().split() if x][i - 1::n]
    for iid in ids:
        if not args.redo and (args.root / "validation" / f"{iid}.json").exists():
            continue
        try:
            rec = validate(iid, args.root, args.scratch)
            print(f"{time.strftime('%T')} {iid}: {rec['verdict']} ({rec['seconds']} s)", flush=True)
        except Exception as error:  # recorded; the shard continues
            write_json(args.root / "validation" / f"{iid}.json",
                       dict(instance_id=iid, verdict=f"error: {error}"[:300]))
            print(f"{iid}: error {error}", flush=True)


if __name__ == "__main__":
    main()
