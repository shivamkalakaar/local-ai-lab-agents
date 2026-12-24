"""The S11 search driver: a state machine with one command, `next`.

  python -m search.drive init --config search/example.toml --archive /scratch/users/$USER/lc3/search/s11
  python -m search.drive next --archive A [--dry-run] [--ending-job ID] [--retry]
  python -m search.drive status --archive A
  python -m search.drive record-job --archive A --job ID --kind propose --gpus 4 --elapsed SECONDS

`next` reads state.json and the step markers, applies the pre-registered decisions (search/rules.py) and submits
the next Slurm jobs: baseline (only if Phase 1 results were not imported) -> propose -> validate -> stage1 ->
stage2 -> gate (when due) -> the next iteration, until the budget stops the search. Every job calls `next` when it
ends, so the search chains itself; `next` can also be run by hand at any time. It holds a lock, so two calls never
submit twice. It counts every GPU the user holds, never goes past 4, excludes barley-02 and oat-01, and never
cancels or changes a job. When GPUs are busy it submits a small CPU job that calls `next` again later.
"""

import argparse
import json
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import rules
from .archive import DEFAULT_ID, NAME, Archive, expand, now, read_json, read_splits, write_json
from .propose import proposal_dir
from .slurm import DryRun, Slurm

SCRIPTS = Path("farmshare") / "lc3"
PREREGISTRATION = "handoff/tasks/S11-preregistration.md"


@dataclass
class Job:
    name: str
    kind: str  # propose | validate | eval | wait
    script: str
    exports: dict
    gpus: int = 0
    marker: Path | None = None
    extra: list = field(default_factory=list)


# ---- configuration and init ------------------------------------------------------------------------------
def load_config(path):
    config = tomllib.loads(Path(path).read_text())
    config.setdefault("code", "/scratch/users/$USER/lc3/swe/code")
    config.setdefault("python", "/scratch/users/$USER/lc3/swe/.venv/bin/python")
    targets = config.get("targets", [])
    names = [t.get("name") for t in targets]
    if len(targets) != rules.N_TARGETS or len(set(names)) != len(names):
        raise ValueError(f"The config needs exactly {rules.N_TARGETS} targets with distinct names.")
    for t in targets:
        missing = {"name", "model_file", "profile", "alias"} - set(t)
        if missing or not NAME.match(t["name"]):
            raise ValueError(f"Target {t.get('name')!r}: needs a plain name and {', '.join(sorted(missing)) or 'nothing'}.")
        t.setdefault("slots", 4)
    proposer = config.get("proposer") or {}
    missing = {"model_file", "profile", "alias"} - set(proposer)
    if missing:
        raise ValueError(f"[proposer] needs {', '.join(sorted(missing))}.")
    proposer.setdefault("gpus", 4)
    if not 1 <= proposer["gpus"] <= rules.MAX_GPUS_PER_USER:
        raise ValueError(f"[proposer] gpus must be 1 to {rules.MAX_GPUS_PER_USER}.")
    return config


def profile_name(archive, profile):
    if profile.endswith((".toml", ".json")):
        from coder.model_profile import ModelProfile
        from .evaluate import profile_value
        return ModelProfile.load(profile_value(archive, profile)).name
    return profile


def init(root, config, *, force_baseline=False):
    archive = Archive(root)
    if archive.config_path.exists():
        raise FileExistsError(f"{archive.config_path} exists. Use a new archive folder.")
    (archive.root / "logs").mkdir(parents=True, exist_ok=True)
    splits = read_splits(Path(expand(config["code"])))
    write_json(archive.config_path, dict(config, splits=splits, preregistered=rules.preregistered(),
                                         preregistration=PREREGISTRATION, created=now()))
    archive.seed_default()
    for t in config["targets"]:
        if t.get("baseline_run"):
            problems = archive.import_baseline(t["name"], t["baseline_run"], profile=profile_name(archive, t["profile"]),
                                               force=force_baseline)
            archive.log("baseline_imported", target=t["name"], source=t["baseline_run"], problems=problems)
    state = dict(phase="baseline", iteration=0, completed=0, attempt=1, candidate=None, best=DEFAULT_ID,
                 confirmed=DEFAULT_ID, jobs={}, iterations=[], gates=[], stop_reason=None, final=None, error=None,
                 created=now())
    if not [j for j in specs(archive, state) if not j.marker.exists()]:
        start_iteration(archive, state)
    archive.save_state(state)
    archive.log("init", phase=state["phase"], targets=archive.targets())
    return archive


# ---- jobs ------------------------------------------------------------------------------------------------
def eval_job(archive, vid, target, stage):
    return Job(f"s11.{archive.root.name}.{stage}.{vid}.{target}", "eval", "search_eval.sbatch",
               dict(S11_VARIANT=vid, S11_TARGET=target, S11_STAGE=stage), gpus=1,
               marker=archive.results_path(vid, stage, target), extra=list(archive.target(target).get("slurm_args", [])))


def specs(archive, state):
    """The jobs of the current phase."""
    phase, run = state["phase"], archive.root.name
    if phase == "baseline":
        return [eval_job(archive, DEFAULT_ID, t, s) for t in archive.targets() for s in ("stage2", "gate")]
    if phase == "propose":
        i, a = state["iteration"], state["attempt"]
        p = archive.config()["proposer"]
        return [Job(f"s11.{run}.propose.it{i:03d}.a{a}", "propose", "search_propose.sbatch",
                    dict(S11_ITERATION=i, S11_ATTEMPT=a, S11_PARENT=state["best"]), gpus=p["gpus"],
                    marker=proposal_dir(archive, i, a) / "outcome.json", extra=list(p.get("slurm_args", [])))]
    if phase == "validate":
        vid = state["candidate"]
        return [Job(f"s11.{run}.validate.{vid}", "validate", "search_validate.sbatch", dict(S11_VARIANT=vid),
                    marker=archive.variant_dir(vid) / "validation.json")]
    if phase in ("stage1", "stage2"):
        return [eval_job(archive, state["candidate"], t, phase) for t in archive.targets()]
    if phase == "gate":
        return [eval_job(archive, state["best"], t, "gate") for t in archive.targets()]
    return []


def sbatch_argv(archive, job, begin=None):
    config, code = archive.config(), archive.code_root()
    exports = dict(S11_ARCHIVE=str(archive.root), S11_CODE=str(code), S11_PYTHON=expand(config["python"]),
                   **{k: str(v) for k, v in job.exports.items()})
    bad = [k for k, v in exports.items() if "," in v]
    if bad:
        raise ValueError(f"sbatch --export cannot carry commas: {', '.join(bad)}.")
    argv = ["sbatch", "--parsable", f"--job-name={job.name}", f"--exclude={rules.EXCLUDE_NODES}",
            f"--output={archive.root}/logs/%x-%j.out"]
    if job.gpus:
        argv.append(f"--gpus={job.gpus}")
    if begin:
        argv.append(f"--begin={begin}")
    argv += job.extra
    argv += ["--export=ALL," + ",".join(f"{k}={v}" for k, v in exports.items()), str(code / SCRIPTS / job.script)]
    return argv


# ---- decisions -------------------------------------------------------------------------------------------
def start_iteration(archive, state):
    reason = rules.budget_stop(state["completed"], archive.gpu_hours())
    if reason:
        finish(archive, state, reason)
    else:
        state.update(phase="propose", iteration=state["completed"] + 1, attempt=1, candidate=None)


def end_iteration(archive, state, vid, outcome):
    if vid:
        archive.record_decision(vid, "outcome", outcome)
    state["iterations"].append(dict(iteration=state["iteration"], variant=vid, outcome=outcome, best=state["best"]))
    state["completed"] += 1
    state["candidate"] = None
    archive.log("iteration_done", iteration=state["iteration"], variant=vid, outcome=outcome, best=state["best"])
    if rules.gate_due(state["completed"], state["best"], state["confirmed"]):
        if rules.gpu_budget_spent(archive.gpu_hours()):
            finish(archive, state, "gpu_hours")
        else:
            state["phase"] = "gate"
    else:
        start_iteration(archive, state)


def finish(archive, state, reason):
    if state.get("candidate"):
        archive.record_decision(state["candidate"], "outcome", "stopped_by_budget")
        state["iterations"].append(dict(iteration=state["iteration"], variant=state["candidate"],
                                        outcome="stopped_by_budget", best=state["best"]))
    final = rules.final_harness(state["confirmed"], DEFAULT_ID)
    state.update(phase="done", stop_reason=reason, final=final, candidate=None)
    meta = archive.meta(final) or {}
    write_json(archive.root / "final.json", dict(
        final=final, is_default=final == DEFAULT_ID, harness=f"variants/{final}/harness/harness.toml",
        digest=meta.get("digest"), predicted_fix=meta.get("predicted_fix"), stop_reason=reason,
        completed_iterations=state["completed"], best_at_stop=state["best"], gates=state["gates"],
        gpu_hours=dict(evaluation=archive.gpu_hours("eval"), proposer=archive.gpu_hours("propose")), stopped=now()))
    archive.log("search_stopped", reason=reason, final=final, completed=state["completed"])


def counts(archive, vid, results_stage, tasks_stage):
    """Resolved count per target of a variant on one stage's tasks, read from one stage's results."""
    tasks = archive.stage_tasks(tasks_stage)
    return {t: archive.resolved_on(vid, results_stage, t, tasks) for t in archive.targets()}


def advance(archive, state):
    """All jobs of the current phase have their markers: apply its decision and move on."""
    phase, vid = state["phase"], state.get("candidate")
    if phase == "baseline":
        archive.log("baseline_ready")
        start_iteration(archive, state)
    elif phase == "propose":
        outcome = read_json(proposal_dir(archive, state["iteration"], state["attempt"]) / "outcome.json")
        if outcome.get("variant"):
            state.update(candidate=outcome["variant"], phase="validate")
        elif state["attempt"] < rules.MAX_PROPOSE_ATTEMPTS:
            state["attempt"] += 1
        else:
            end_iteration(archive, state, None, "no_variant")
    elif phase == "validate":
        if not archive.validation(vid)["ok"]:
            end_iteration(archive, state, vid, "invalid")
        elif rules.gpu_budget_spent(archive.gpu_hours()):
            finish(archive, state, "gpu_hours")
        else:
            state["phase"] = "stage1"
    elif phase == "stage1":
        drop, info = rules.stage1_drop(counts(archive, vid, "stage1", "stage1"),
                                       counts(archive, state["best"], "stage2", "stage1"))
        archive.record_decision(vid, "stage1", dict(info, best_variant=state["best"]))
        if drop:
            end_iteration(archive, state, vid, "dropped_stage1")
        elif rules.gpu_budget_spent(archive.gpu_hours()):
            finish(archive, state, "gpu_hours")
        else:
            state["phase"] = "stage2"
    elif phase == "stage2":
        accept, info = rules.stage2_accept(counts(archive, vid, "stage2", "stage2"),
                                           counts(archive, state["best"], "stage2", "stage2"))
        archive.record_decision(vid, "stage2", dict(info, best_variant=state["best"]))
        if accept:
            state["best"] = vid
        end_iteration(archive, state, vid, "accepted" if accept else "rejected_stage2")
    elif phase == "gate":
        best, confirmed = state["best"], state["confirmed"]
        ok, info = rules.gate_confirm(counts(archive, best, "gate", "gate"), counts(archive, confirmed, "gate", "gate"))
        info = dict(info, after_iteration=state["completed"], variant=best, confirmed_variant=confirmed)
        archive.record_decision(best, "gate", info)
        state["gates"].append(dict(after_iteration=state["completed"], variant=best, against=confirmed, passed=ok,
                                   gain=info["gain"]))
        archive.log("gate", **info)
        if ok:
            state["confirmed"] = best
        else:
            state["best"] = confirmed
        start_iteration(archive, state)
    else:
        raise ValueError(f"Unknown phase {phase!r}.")


# ---- next ------------------------------------------------------------------------------------------------
def account_dead(archive, job, record, slurm):
    """Book the GPU-hours of a job that ended without writing its marker (killed, failed or timed out)."""
    if archive.job_record(record["id"]) is not None:
        return
    hours, source = slurm.gpu_hours(record["id"], job.gpus), "sacct"
    if hours is None:
        started = archive.started(record["id"])
        hours, source = ((time.time() - started["started"]) / 3600 * job.gpus, "start marker") if started else (0.0, "none")
    archive.record_job(record["id"], kind=job.kind, name=job.name, gpus=job.gpus, gpu_hours=round(hours, 4),
                       source=source, status="ended without a result", **job.exports)


def next_step(archive, slurm, *, ending_job=None, retry=False, out=print, max_rounds=50):
    with archive.lock():
        state = archive.state()
        if retry:
            state.update(error=None, jobs={})
        live = None
        for _ in range(max_rounds):
            if state["phase"] == "done":
                out(f"Search stopped ({state['stop_reason']}). Final harness: {state['final']}.")
                break
            if state.get("error"):
                out("Halted: " + state["error"])
                break
            todo = [j for j in specs(archive, state) if not j.marker.exists()]
            if not todo:
                advance(archive, state)
                state["jobs"] = {}
                continue
            if live is None:
                live = {j["id"]: j for j in slurm.jobs() if j["id"] != str(ending_job)}
            running, submit = [], []
            for job in todo:
                record = state["jobs"].get(job.name)
                if record and record["id"] in live:
                    running.append(job)
                    continue
                same = next((j for j in live.values() if j["name"] == job.name), None)
                if same:  # submitted earlier, but its id was not saved
                    state["jobs"][job.name] = dict(id=same["id"], attempts=(record or {}).get("attempts", 1))
                    running.append(job)
                    continue
                if record:
                    account_dead(archive, job, record, slurm)
                    if record["attempts"] >= rules.MAX_JOB_ATTEMPTS:
                        state["error"] = (f"{job.name} ended {record['attempts']} times without a result (last job "
                                          f"{record['id']}). Read logs/, fix the cause, then run `next --retry`.")
                        archive.log("halted", job=job.name, id=record["id"])
                        break
                submit.append(job)
            if state.get("error"):
                continue
            used = sum(j["gpus"] for j in live.values())
            blocked = []
            for job in submit:
                if job.gpus and used + job.gpus > rules.MAX_GPUS_PER_USER:
                    blocked.append(job)
                    continue
                job_id = str(slurm.submit(sbatch_argv(archive, job)))
                used += job.gpus
                attempts = state["jobs"].get(job.name, {}).get("attempts", 0) + 1
                state["jobs"][job.name] = dict(id=job_id, attempts=attempts, submitted=now())
                live[job_id] = dict(id=job_id, name=job.name, state="PENDING", gpus=job.gpus)
                running.append(job)
                archive.log("submitted", job=job.name, id=job_id, gpus=job.gpus, attempt=attempts)
                out(f"submitted {job.name} as {job_id}")
            waiter = f"s11.{archive.root.name}.wait"
            if blocked and not running and not any(j["name"] == waiter for j in live.values()):
                wait = Job(waiter, "wait", "search_wait.sbatch", {})
                job_id = slurm.submit(sbatch_argv(archive, wait, begin=f"now+{rules.WAIT_MINUTES}minutes"))
                archive.log("waiting_for_gpus", jobs=[j.name for j in blocked], used=used, waiter=str(job_id))
                out(f"{len(blocked)} job(s) wait for GPUs ({used} of {rules.MAX_GPUS_PER_USER} in use); "
                    f"`next` runs again in {rules.WAIT_MINUTES} minutes")
            elif running:
                out(f"phase {state['phase']}: {len(running)} job(s) queued or running")
            break
        archive.save_state(state)
        return state


def dry_run(archive, out=print):
    """Print the sbatch commands that `next` would submit now on an idle cluster. Changes nothing."""
    state = archive.state()
    if state["phase"] == "done" or state.get("error"):
        out(f"# phase {state['phase']}: nothing to submit. {state.get('error') or ''}".rstrip())
        return
    todo = [j for j in specs(archive, state) if not j.marker.exists()]
    if not todo:
        out(f"# phase {state['phase']} is complete; `next` would apply its decision and submit the next step.")
        return
    out(f"# phase {state['phase']}, iteration {state['iteration']}, best {state['best']}, "
        f"confirmed {state['confirmed']}")
    used, slurm = 0, DryRun(out)
    for job in todo:
        if job.gpus and used + job.gpus > rules.MAX_GPUS_PER_USER:
            out(f"# waits for GPUs: {job.name}")
            continue
        slurm.submit(sbatch_argv(archive, job))
        used += job.gpus


def status(archive, out=print):
    report = archive.report()
    out(json.dumps(report["state"], indent=1))
    out(f"GPU-hours: evaluation {report['gpu_hours']['evaluation']}, proposer {report['gpu_hours']['proposer']}")
    out(archive.summary_markdown())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("init")
    i.add_argument("--config", type=Path, required=True)
    i.add_argument("--archive", type=Path, required=True)
    i.add_argument("--force-baseline", action="store_true", help="import baselines despite harness/profile mismatches")
    n = sub.add_parser("next")
    n.add_argument("--archive", type=Path, required=True)
    n.add_argument("--dry-run", action="store_true")
    n.add_argument("--ending-job", help="the job calling `next` from its exit trap (it counts as ended)")
    n.add_argument("--retry", action="store_true", help="clear a halt and the job attempt counters")
    s = sub.add_parser("status")
    s.add_argument("--archive", type=Path, required=True)
    r = sub.add_parser("record-job")
    r.add_argument("--archive", type=Path, required=True)
    r.add_argument("--job", required=True)
    r.add_argument("--kind", required=True, choices=["propose", "validate", "eval"])
    r.add_argument("--gpus", type=int, required=True)
    r.add_argument("--elapsed", type=float, required=True)
    args = p.parse_args(argv)
    if args.command == "init":
        archive = init(args.archive, load_config(args.config), force_baseline=args.force_baseline)
        print(f"Archive ready: phase {archive.state()['phase']}.")
        return 0
    archive = Archive(args.archive)
    if args.command == "next":
        if args.dry_run:
            dry_run(archive)
        else:
            next_step(archive, Slurm(), ending_job=args.ending_job, retry=args.retry)
    elif args.command == "status":
        status(archive)
    else:
        archive.record_job(args.job, kind=args.kind, gpus=args.gpus, elapsed_s=args.elapsed,
                           gpu_hours=round(args.elapsed / 3600 * args.gpus, 4), source="job")
    return 0


if __name__ == "__main__":
    sys.exit(main())
