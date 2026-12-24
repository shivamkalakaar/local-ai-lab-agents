"""The S11 archive: one directory per harness variant, the search state and a ledger of finished jobs.

Layout under the archive root (on FarmShare: /scratch/users/$USER/lc3/search/<name>):

  search.json             frozen settings: targets, proposer, code folder, split lists, pre-registered constants
  state.json              phase, iteration, current best, confirmed harness, jobs of the current step
  log.jsonl               one line per step and decision
  final.json              written once, when the search stops
  jobs/<id>.json          one record per finished Slurm job, with its GPU-hours
  proposals/itNNN-aK/     the proposer's workspace, its events.jsonl and outcome.json
  variants/vNNN/
    harness/              the editable files: harness.toml, prompts/*.txt, tools/*.py
    meta.json             parent, iteration, predicted fix, content hash, changed paths
    validation.json       the checks run before any GPU evaluation
    code/                 the code tree that evaluations run: coder/ plus the variant's tool modules
    runs/<target>/<split>/<task>/   bench.swe.batch output (result.json, events.jsonl = the raw trace)
    results/<stage>/<target>.json   per-task results with trace links, counts, job and GPU-hours
    decision.json         stage 1, stage 2 and gate decisions with their numbers

Every write goes to a temporary file first and then os.replace, so readers never see half a file, and every
step can be re-run. Paths stored in the archive are relative to its root or keep $USER unexpanded.
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import socket
import time
from pathlib import Path

from . import rules

DEFAULT_ID = "v000"
# stage -> (split, number of leading tasks; None = the whole split)
STAGES = {"stage1": ("search", rules.STAGE1_TASKS), "stage2": ("search", None), "gate": ("gate", None)}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MANIFEST_PREFIX = "4c24319aae24a47a"  # S11-preregistration.md, "Fixed inputs"
PROMPT_HEADER = ("# Local Coder harness variant (HarnessConfig). Every knob and the file that reads it:\n"
                 "# reference/HARNESS_CONFIG.md. A prompt is inline text or {file = \"prompts/<name>.txt\"}.\n")


class Incomplete(RuntimeError):
    """A stage's run folder does not hold a result for every task yet."""


def expand(text):
    return os.path.expandvars(str(text))


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def variant_id(iteration):
    return f"v{iteration:03d}"


def content_hash(harness_dir):
    """Identity of a variant's behavior: the resolved config without its name, plus its tool modules."""
    from coder.harness_config import HarnessConfig

    harness_dir = Path(harness_dir)
    data = HarnessConfig.load(harness_dir / "harness.toml").to_dict()
    data.pop("name", None)
    tools = {p.name: sha256(p.read_bytes()) for p in sorted((harness_dir / "tools").glob("*.py"))}
    return sha256(json.dumps(dict(config=data, tools=tools), sort_keys=True, ensure_ascii=False))


def read_splits(code_root):
    """search and gate task lists from bench/swe/splits, after the pre-registered checksum checks."""
    splits = Path(code_root) / "bench" / "swe" / "splits"
    for line in (splits / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            if sha256((splits / name).read_bytes()) != digest:
                raise ValueError(f"bench/swe/splits/{name} does not match SHA256SUMS.")
    if not sha256((splits / "manifest.jsonl").read_bytes()).startswith(MANIFEST_PREFIX):
        raise ValueError("bench/swe/splits/manifest.jsonl is not the pre-registered manifest.")
    out = {}
    for name in ("search", "gate"):
        out[name] = [x.strip() for x in (splits / f"{name}.txt").read_text().splitlines() if x.strip()]
    if len(out["search"]) != rules.SEARCH_TASKS or len(out["gate"]) != rules.GATE_TASKS:
        raise ValueError("The search and gate splits do not have the pre-registered sizes.")
    return out


class Archive:
    def __init__(self, root):
        self.root = Path(root)

    # ---- files ----------------------------------------------------------------------------------------
    @property
    def config_path(self):
        return self.root / "search.json"

    def config(self):
        data = read_json(self.config_path)
        if data is None:
            raise FileNotFoundError(f"No search.json in {self.root}. Run `python -m search.drive init` first.")
        return data

    def code_root(self):
        return Path(expand(self.config()["code"]))

    def targets(self):
        return [t["name"] for t in self.config()["targets"]]

    def target(self, name):
        for t in self.config()["targets"]:
            if t["name"] == name:
                return t
        raise KeyError(f"Unknown target {name!r}.")

    def split_ids(self, split):
        return list(self.config()["splits"][split])

    def stage_tasks(self, stage):
        split, limit = STAGES[stage]
        ids = self.split_ids(split)
        return ids[:limit] if limit else ids

    def state(self):
        return read_json(self.root / "state.json")

    def save_state(self, state):
        state["updated"] = now()
        write_json(self.root / "state.json", state)

    def log(self, event, **fields):
        line = json.dumps(dict(t=now(), event=event, **fields), sort_keys=True, default=str)
        with (self.root / "log.jsonl").open("a") as f:
            f.write(line + "\n")

    def entries(self):
        path = self.root / "log.jsonl"
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

    @contextlib.contextmanager
    def lock(self, stale_s=1800, wait_s=300):
        """A mkdir lock: atomic on shared file systems where flock may not be."""
        path = self.root / ".lock"
        deadline = time.monotonic() + wait_s
        while True:
            try:
                path.mkdir()
                break
            except FileExistsError:
                try:
                    age = time.time() - path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > stale_s:
                    shutil.rmtree(path, ignore_errors=True)
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{path} is held by another `next`.") from None
                time.sleep(1)
        try:
            (path / "owner").write_text(f"{socket.gethostname()} {os.getpid()} {now()}\n")
            yield
        finally:
            shutil.rmtree(path, ignore_errors=True)

    # ---- variants -------------------------------------------------------------------------------------
    def variant_dir(self, vid):
        return self.root / "variants" / vid

    def harness_dir(self, vid):
        return self.variant_dir(vid) / "harness"

    def harness_file(self, vid):
        return self.harness_dir(vid) / "harness.toml"

    def code_dir(self, vid):
        return self.variant_dir(vid) / "code"

    def variants(self):
        folder = self.root / "variants"
        return sorted(p.name for p in folder.iterdir() if (p / "meta.json").exists()) if folder.exists() else []

    def meta(self, vid):
        return read_json(self.variant_dir(vid) / "meta.json")

    def write_meta(self, vid, meta):
        write_json(self.variant_dir(vid) / "meta.json", meta)

    def validation(self, vid):
        return read_json(self.variant_dir(vid) / "validation.json")

    def decision(self, vid):
        return read_json(self.variant_dir(vid) / "decision.json", {})

    def record_decision(self, vid, key, value):
        data = self.decision(vid)
        data[key] = value
        write_json(self.variant_dir(vid) / "decision.json", data)

    def seed_default(self):
        """v000: today's harness as editable files. Prompts go to files; the digest equals HarnessConfig()."""
        from coder.harness_config import HarnessConfig, _toml

        folder = self.harness_dir(DEFAULT_ID)
        (folder / "prompts").mkdir(parents=True, exist_ok=True)
        (folder / "tools").mkdir(exist_ok=True)
        data = HarnessConfig().to_dict()
        for key, text in data["prompts"].items():
            (folder / "prompts" / f"{key}.txt").write_text(text)
            data["prompts"][key] = {"file": f"prompts/{key}.txt"}
        (folder / "harness.toml").write_text(PROMPT_HEADER + _toml(data))
        loaded = HarnessConfig.load(folder / "harness.toml")
        if loaded.digest() != HarnessConfig().digest():
            raise AssertionError("The seeded default harness does not reproduce HarnessConfig().")
        self.write_meta(DEFAULT_ID, dict(id=DEFAULT_ID, parent=None, iteration=0, source="default",
                                         predicted_fix="The default harness: today's Local Coder (golden test).",
                                         digest=loaded.digest(), content_hash=content_hash(folder), created=now()))
        write_json(self.variant_dir(DEFAULT_ID) / "validation.json",
                   dict(ok=True, reasons=[], checks={"default": "reproduces HarnessConfig() byte for byte"}))

    # ---- results --------------------------------------------------------------------------------------
    def run_dir(self, vid, target, split):
        return self.variant_dir(vid) / "runs" / target / split

    def results_path(self, vid, stage, target):
        return self.variant_dir(vid) / "results" / stage / f"{target}.json"

    def results(self, vid, stage, target):
        return read_json(self.results_path(vid, stage, target))

    def record_results(self, vid, stage, target, *, job=None, gpu_hours=0.0, elapsed_s=None, gpus=None,
                       gpu_name=None, imported_from=None):
        """Read the stage's run folder and write results/<stage>/<target>.json. Raises Incomplete if a task is missing."""
        split = STAGES[stage][0]
        tasks = self.stage_tasks(stage)
        run = self.run_dir(vid, target, split)
        per_task, missing = {}, []
        for iid in tasks:
            r = read_json(run / iid / "result.json")
            if r is None:
                missing.append(iid)
                continue
            trace = run / iid / "events.jsonl"
            per_task[iid] = dict(resolved=bool(r.get("resolved")), status=r.get("status"),
                                 trace=str(trace.relative_to(self.root)) if trace.exists() else None)
        if missing:
            raise Incomplete(f"{vid} {stage} {target}: {len(missing)} of {len(tasks)} tasks have no result.json.")
        data = dict(variant=vid, stage=stage, target=target, split=split, tasks=tasks, per_task=per_task,
                    resolved=sum(v["resolved"] for v in per_task.values()), expected=len(tasks), job=job,
                    gpu_hours=round(gpu_hours, 4), elapsed_s=elapsed_s, gpus=gpus, gpu_name=gpu_name,
                    imported_from=imported_from, recorded=now())
        write_json(self.results_path(vid, stage, target), data)
        return data

    def resolved_on(self, vid, stage, target, tasks):
        """Resolved count of a variant on the given tasks, from one stage's results."""
        data = self.results(vid, stage, target)
        if data is None:
            raise Incomplete(f"No {stage} results for {vid} on {target}.")
        try:
            return sum(data["per_task"][t]["resolved"] for t in tasks)
        except KeyError as e:
            raise Incomplete(f"{vid} {stage} {target} has no result for {e.args[0]}.") from None

    def import_baseline(self, target, run_dir, *, profile=None, force=False):
        """Copy Phase 1 baseline results (the default harness on search + gate) into v000."""
        from coder.harness_config import HarnessConfig

        source = Path(expand(run_dir))
        want = HarnessConfig().digest()
        problems = []
        for stage, split in (("stage2", "search"), ("gate", "gate")):
            for iid in self.split_ids(split):
                r = read_json(source / iid / "result.json")
                if r is None:
                    problems.append(f"{iid}: no result.json")
                    continue
                sha = (r.get("harness_config") or {}).get("sha256")
                if sha is not None and sha != want:
                    problems.append(f"{iid}: harness sha256 {sha[:12]} is not the default")
                if profile is not None and r.get("profile") not in (None, profile):
                    problems.append(f"{iid}: profile {r.get('profile')} is not {profile}")
        if problems and not force:
            raise ValueError(f"Baseline {run_dir} for {target}: " + "; ".join(problems[:5])
                             + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))
        for stage, split in (("stage2", "search"), ("gate", "gate")):
            dest = self.run_dir(DEFAULT_ID, target, split)
            for iid in self.split_ids(split):
                if (source / iid).exists():
                    shutil.copytree(source / iid, dest / iid, dirs_exist_ok=True, symlinks=True)
            self.record_results(DEFAULT_ID, stage, target, imported_from=str(run_dir))
        return problems

    # ---- job ledger -----------------------------------------------------------------------------------
    def record_job(self, job_id, **data):
        write_json(self.root / "jobs" / f"{job_id}.json", dict(job=str(job_id), recorded=now(), **data))

    def job_record(self, job_id):
        return read_json(self.root / "jobs" / f"{job_id}.json")

    def mark_started(self, job_id, **data):
        write_json(self.root / "jobs" / f"{job_id}.start.json", dict(job=str(job_id), started=time.time(), **data))

    def started(self, job_id):
        return read_json(self.root / "jobs" / f"{job_id}.start.json")

    def job_records(self):
        folder = self.root / "jobs"
        if not folder.exists():
            return []
        return [read_json(p) for p in sorted(folder.glob("*.json")) if not p.name.endswith(".start.json")]

    def gpu_hours(self, kind="eval", variant=None):
        return round(sum(r.get("gpu_hours") or 0.0 for r in self.job_records()
                         if r.get("kind") == kind and (variant is None or r.get("variant") == variant)), 4)

    # ---- reports --------------------------------------------------------------------------------------
    def variant_row(self, vid, *, gate_details=True):
        meta = self.meta(vid) or {}
        validation = self.validation(vid) or {}
        row = dict(id=vid, parent=meta.get("parent"), iteration=meta.get("iteration"),
                   predicted_fix=meta.get("predicted_fix"), valid=validation.get("ok"),
                   reasons=validation.get("reasons", []), outcome=self.decision(vid).get("outcome"),
                   gpu_hours=self.gpu_hours("eval", vid), counts={})
        for stage in STAGES:
            for target in self.targets():
                data = self.results(vid, stage, target)
                if data:
                    row["counts"].setdefault(stage, {})[target] = [data["resolved"], data["expected"]]
        if vid == DEFAULT_ID:
            row["outcome"] = "default"
        return row

    def report(self):
        state = self.state() or {}
        return dict(state={k: state.get(k) for k in ("phase", "completed", "best", "confirmed", "stop_reason",
                                                     "final", "error")},
                    iterations=state.get("iterations", []), variants=[self.variant_row(v) for v in self.variants()],
                    gpu_hours=dict(evaluation=self.gpu_hours("eval"), proposer=self.gpu_hours("propose")),
                    budget=dict(max_iterations=rules.MAX_ITERATIONS, max_eval_gpu_hours=rules.MAX_EVAL_GPU_HOURS),
                    final=read_json(self.root / "final.json"))

    def summary_markdown(self):
        """The table the proposer reads first (archive/summary.md in its workspace)."""
        state = self.state() or {}
        targets = self.targets()
        lines = [f"# Search archive summary ({now()})", "",
                 f"- Targets (the small models that score each variant): {', '.join(targets)}.",
                 f"- Current best: {state.get('best')}. Confirmed on the gate split: {state.get('confirmed')}.",
                 f"- Completed iterations: {state.get('completed', 0)} of {rules.MAX_ITERATIONS}.",
                 "- Counts are resolved tasks / tasks. Stage 1 = the first 15 search tasks; stage 2 = all 80 search "
                 "tasks; gate = 60 held-out tasks (totals only; their tasks and traces are not shown).", "",
                 "| variant | parent | outcome | stage 1 | stage 2 | gate | predicted fix |",
                 "|---|---|---|---|---|---|---|"]
        for vid in self.variants():
            row = self.variant_row(vid)

            def cell(stage):
                c = row["counts"].get(stage, {})
                return ", ".join(f"{t} {c[t][0]}/{c[t][1]}" for t in targets if t in c) or "-"

            outcome = row["outcome"] or ("invalid" if row["valid"] is False else "pending")
            fix = (row["predicted_fix"] or "").replace("|", "/")
            lines.append(f"| {vid} | {row['parent'] or '-'} | {outcome} | {cell('stage1')} | {cell('stage2')} | "
                         f"{cell('gate')} | {fix} |")
        for item in state.get("iterations", []):
            if not item.get("variant"):
                lines.append(f"\nIteration {item['iteration']} produced no variant ({item['outcome']}).")
        return "\n".join(lines) + "\n"
