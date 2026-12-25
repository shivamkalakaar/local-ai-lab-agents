"""Fake mode: run the whole search loop with no model and no Slurm (tests and local checks).

FakeProposer edits the proposer workspace as a plan says (in place of the Local Coder agent). FakeEvaluator writes
canned per-task results into a run folder, as bench.swe.batch would, then records them with evaluate.finish.
FakeSlurm queues submitted jobs, and run() executes them one by one, calling `next` after each, as the job scripts'
exit traps do on FarmShare.
"""

import json
import re
import shlex
from pathlib import Path

from . import drive, propose, validate
from .archive import STAGES
from .evaluate import finish


class FakeProposer:
    """plans: iteration or (iteration, attempt) -> callable(workspace Path) that edits the workspace."""

    def __init__(self, plans):
        self.plans = plans

    def __call__(self, work, prompt, folder):
        iteration, attempt = map(int, re.fullmatch(r"it(\d+)-a(\d+)", folder.name).groups())
        plan = self.plans.get((iteration, attempt), self.plans.get(iteration))
        if plan is not None:
            plan(Path(work))
        (folder / "events.jsonl").write_text(json.dumps(dict(type="end", status="done", calls=1)) + "\n")
        return dict(status="done", calls=1, malformed=0, text="fake proposal")


class FakeEvaluator:
    """outcome(vid, target, split, task_id) -> resolved; hours: stage -> GPU-hours booked per job."""

    def __init__(self, outcome, hours=None):
        self.outcome, self.hours = outcome, hours or {}

    def __call__(self, archive, vid, target, stage, job):
        split = STAGES[stage][0]
        run = archive.run_dir(vid, target, split)
        for iid in archive.stage_tasks(stage):
            folder = run / iid
            if (folder / "result.json").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            resolved = bool(self.outcome(vid, target, split, iid))
            events = [dict(type="tool_call", name="read_file", args={"path": "src/x.py"}, id="c1"),
                      dict(type="tool_result", name="read_file", id="c1", status="ok", content="1 x = 1"),
                      dict(type="text", text="The fix "), dict(type="text", text="is done."),
                      dict(type="end", status="done", text="", calls=2, malformed=0)]
            (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            (folder / "patch.diff").write_text("--- a/src/x.py\n+++ b/src/x.py\n" if resolved else "")
            (folder / "result.json").write_text(json.dumps(dict(
                instance_id=iid, split=split, language="python", resolved=resolved, status="done", calls=2,
                grade_status="ok", f2p={"hidden": "never shown to the proposer"})))
        return finish(archive, vid, target, stage, job=job, elapsed_s=self.hours.get(stage, 0.1) * 3600, gpus=1,
                      gpu_name="fake")


class FakeSlurm:
    """Holds submitted jobs in a queue. Nothing runs until run() pops them."""

    def __init__(self, other_gpus=0):
        self.queue, self.submitted, self.n, self.peak_gpus = [], [], 0, 0
        self.other_gpus = other_gpus  # GPUs held by the user's jobs outside the search

    def jobs(self):
        live = [dict(id=j["id"], name=j["name"], state="PENDING", gpus=j["gpus"]) for j in self.queue]
        if self.other_gpus:
            live.append(dict(id="other", name="another-study", state="RUNNING", gpus=self.other_gpus))
        return live

    def submit(self, argv):
        self.n += 1
        options = dict(a[2:].split("=", 1) for a in argv[1:-1] if a.startswith("--") and "=" in a)
        exports = dict(kv.split("=", 1) for kv in options.get("export", "").split(",")[1:])
        job = dict(id=str(1000 + self.n), name=options["job-name"], gpus=int(options.get("gpus", 0)),
                   script=Path(argv[-1]).name, exports=exports, argv=shlex.join(argv))
        self.queue.append(job)
        self.submitted.append(job)
        self.peak_gpus = max(self.peak_gpus, self.other_gpus + sum(j["gpus"] for j in self.queue))
        return job["id"]

    def gpu_hours(self, job_id, gpus):
        return None


CODE = Path(__file__).resolve().parent.parent

FAKE_APPTAINER = '''#!{python}
# A stand-in for apptainer in tests. It logs its arguments and the Apptainer variables it received. For `exec` it runs
# the command on the host with NO isolation, except that it refuses network commands, so tests never use the network.
import json, os, subprocess, sys
args = sys.argv[1:]
with open({log!r}, "a") as fh:
    seen = sorted(k for k in os.environ if k.upper().startswith(("APPTAINER", "SINGULARITY")))
    fh.write(json.dumps(dict(argv=args, env=seen)) + "\\n")
if args == ["--version"]:
    print("apptainer version 0.0-fake")
    sys.exit(0)
if "exec" in args:
    command = args[args.index("env"):]
    if any(s in command[-1] for s in ("1.1.1.1", "pypi.org")):
        print("Network is unreachable")
        sys.exit(1)
    pwd = args[args.index("--pwd") + 1] if "--pwd" in args else None
    path = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    sys.exit(subprocess.run(command, cwd=pwd, env={{"PATH": path}}).returncode)
sys.exit(0)
'''


def fake_apptainer(folder):
    """Write the stand-in apptainer to folder/bin/apptainer. Returns (path, calls); calls() reads its log."""
    import sys

    folder = Path(folder)
    log, path = folder / "apptainer.log", folder / "bin" / "apptainer"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FAKE_APPTAINER.format(python=sys.executable, log=str(log)))
    path.chmod(0o755)

    def calls():
        return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    return path, calls


def config(code=CODE, python="python3", targets=("A", "B"), baseline_runs=None):
    """A search config for a local fake run (targets use the generic-openai profile)."""
    baseline_runs = baseline_runs or {}
    return dict(code=str(code), python=python,
                proposer=dict(model_file="proposer.gguf", profile="search/profiles/deepseek-v4.1-flash.toml",
                              alias="proposer", gpus=4, ctx=131072, server_args="--temp 1.0"),
                targets=[dict(name=t, model_file=f"{t}.gguf", profile="generic-openai", alias=t, slots=4,
                              **({"baseline_run": str(baseline_runs[t])} if t in baseline_runs else {}))
                         for t in targets])


def write_baseline(folder, ids, resolved, profile="generic-openai"):
    """A Phase 1 baseline run folder: one result.json per task for the default harness."""
    from coder.harness_config import HarnessConfig

    digest = HarnessConfig().digest()
    for iid in ids:
        task = Path(folder) / iid
        task.mkdir(parents=True, exist_ok=True)
        (task / "events.jsonl").write_text(json.dumps(dict(type="end", status="done", calls=1)) + "\n")
        (task / "result.json").write_text(json.dumps(dict(
            instance_id=iid, resolved=iid in resolved, status="done", profile=profile,
            harness_config=dict(name="default", sha256=digest))))
    return Path(folder)


def run(archive, proposer, evaluator, *, slurm=None, tests=False, max_jobs=2000, out=lambda *_: None,
        propose_hours=0.5):
    """Run the loop until the queue is empty (the search stopped or halted). Returns the final state."""
    slurm = slurm or FakeSlurm()
    drive.next_step(archive, slurm, out=out)
    for _ in range(max_jobs):
        if not slurm.queue:
            break
        job = slurm.queue.pop(0)
        env = job["exports"]
        if job["script"] == "search_propose.sbatch":
            propose.propose(archive, int(env["S11_ITERATION"]), int(env["S11_ATTEMPT"]), env["S11_PARENT"], proposer)
            archive.record_job(job["id"], kind="propose", gpus=job["gpus"], gpu_hours=propose_hours, source="fake")
        elif job["script"] == "search_validate.sbatch":
            validate.validate(archive, env["S11_VARIANT"], tests=tests)
        elif job["script"] == "search_eval.sbatch":
            evaluator(archive, env["S11_VARIANT"], env["S11_TARGET"], env["S11_STAGE"], job["id"])
        drive.next_step(archive, slurm, ending_job=job["id"], out=out)
    return archive.state()
