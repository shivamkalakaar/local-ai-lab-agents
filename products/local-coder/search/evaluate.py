"""Evaluation steps: one variant, one target model, one stage, run by bench/swe/batch.py.

  python -m search.evaluate env --archive A --variant V --target T --stage S      # shell lines for search_eval.sbatch
  python -m search.evaluate start --archive A --job ID --gpus 1 [--variant V --target T --stage S]
  python -m search.evaluate finish --archive A --variant V --target T --stage S --job ID --elapsed SECONDS --gpus 1

Stage 1 runs the first 15 search tasks (batch --limit 15). Stage 2 runs all 80 search tasks in the same run folder,
so batch skips the 15 already finished. The gate runs the 60 gate tasks. Each job serves the target on one GPU
with the S4 llama.cpp settings (as farmshare/lc3/swe_baseline.sbatch) and runs from the variant's code tree with
--harness-config. `finish` records the job's GPU-hours and the per-task results; a task without a result.json
leaves the stage unrecorded, so the driver runs the job again and batch resumes.
"""

import argparse
import json
import shlex
import sys
from pathlib import Path

from .archive import STAGES, Archive, expand


def profile_value(archive, profile):
    """A built-in profile name stays as is; a relative .toml/.json path is taken from the code folder."""
    if profile.endswith((".toml", ".json")) and not Path(expand(profile)).is_absolute():
        return str(archive.code_root() / expand(profile))
    return expand(profile)


def batch_settings(archive, vid, target, stage):
    split, limit = STAGES[stage]
    return dict(SPLIT=split, LIMIT="" if limit is None else str(limit),
                RUN_DIR=str(archive.run_dir(vid, target, split)), VARIANT_CODE=str(archive.code_dir(vid)),
                HARNESS=str(archive.harness_file(vid)))


def env_lines(archive, vid, target, stage):
    if archive.results(vid, stage, target) is not None:
        return ["export S11_SKIP=1"]
    t = archive.target(target)
    values = dict(MODEL_FILE=expand(t["model_file"]), ALIAS=t["alias"], PROFILE=profile_value(archive, t["profile"]),
                  SLOTS=str(t.get("slots", 4)), **batch_settings(archive, vid, target, stage))
    lines = [f"export {k}={shlex.quote(v)}" for k, v in values.items()]
    lines.append("SERVER_EXTRA=(" + " ".join(shlex.quote(a) for a in shlex.split(t.get("server_args", ""))) + ")")
    return lines


def finish(archive, vid, target, stage, *, job, elapsed_s, gpus=1, gpu_name=None):
    """Book the job's GPU-hours, then record the stage's per-task results (raises Incomplete if any are missing)."""
    hours = elapsed_s / 3600 * gpus
    archive.record_job(job, kind="eval", variant=vid, target=target, stage=stage, gpus=gpus, elapsed_s=elapsed_s,
                       gpu_hours=round(hours, 4), gpu_name=gpu_name, source="job")
    data = archive.record_results(vid, stage, target, job=str(job), gpu_hours=hours, elapsed_s=elapsed_s, gpus=gpus,
                                  gpu_name=gpu_name)
    archive.log("evaluated", variant=vid, target=target, stage=stage, resolved=data["resolved"],
                expected=data["expected"], gpu_hours=round(hours, 4), job=str(job))
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("env", "start", "finish"):
        s = sub.add_parser(name)
        s.add_argument("--archive", type=Path, required=True)
        s.add_argument("--variant", required=name != "start")
        s.add_argument("--target", required=name != "start")
        s.add_argument("--stage", choices=sorted(STAGES), required=name != "start")
        if name != "env":
            s.add_argument("--job", required=True)
            s.add_argument("--gpus", type=int, default=1)
            s.add_argument("--kind", default="eval")
        if name == "finish":
            s.add_argument("--elapsed", type=float, required=True)
            s.add_argument("--gpu-name")
    args = p.parse_args(argv)
    archive = Archive(args.archive)
    if args.command == "env":
        print("\n".join(env_lines(archive, args.variant, args.target, args.stage)))
    elif args.command == "start":
        archive.mark_started(args.job, kind=args.kind, gpus=args.gpus, variant=args.variant, target=args.target,
                             stage=args.stage)
    else:
        data = finish(archive, args.variant, args.target, args.stage, job=args.job, elapsed_s=args.elapsed,
                      gpus=args.gpus, gpu_name=args.gpu_name)
        print(json.dumps({k: data[k] for k in ("variant", "stage", "target", "resolved", "expected", "gpu_hours")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
