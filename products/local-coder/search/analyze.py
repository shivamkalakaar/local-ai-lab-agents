"""The pre-registered final comparison of S11: the default harness against the final harness on held-out tasks.

  python -m search.analyze --spec runs.json --out s11_analysis.json [--archive A] [--allow-missing]

The spec names the result folders of each arm (paths may use $USER; relative paths start at the spec's folder):
  {"targets": [t1, t2], "held_out": [h1, h2],
   "test":     {"default": {model: [run, ...]}, "final": {model: [run, ...]}},   3 runs per target, 1 per held-out model
   "fresh":    {"default": {model: [run]}, "final": {model: [run]}},
   "polyglot": {"default": [run], "final": [run]},                              Inkling 2 Mini, 1 run per arm
   "reference": {"mini-swe-agent": {model: run}}}                               optional, reported as rates only
A run is a bench.swe.batch folder (<task>/result.json), a JSON file {task: true|false}, or
{"polyglot": "<results>/full", "run": 1, "harness": "local-coder"} for bench.run output.

Primary endpoint (S11-preregistration.md): on the 160 test tasks, per task and arm the mean over the 3 runs; per
task the difference final - default, averaged over the 2 search targets; the estimate is the mean over tasks. The
95% CI is a paired percentile bootstrap over tasks (10,000 resamples, seed 0; percentiles by linear interpolation).
Supported if the lower bound is above 0. Secondary endpoints: (a) each search target; (b) each held-out model;
(c) the fresh set, all 96 tasks and the 93 from repos not in search or gate; (d) Aider Polyglot, non-regression if
the lower bound is above -2 points. Each has its own CI and no multiplicity claim.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from . import rules
from .archive import Archive, expand, read_json

SPLITS = Path(__file__).resolve().parent.parent / "bench" / "swe" / "splits"


def split_ids(name, splits=SPLITS):
    return [x.strip() for x in (Path(splits) / f"{name}.txt").read_text().splitlines() if x.strip()]


def fresh_clean_ids(splits=SPLITS):
    """Fresh tasks whose repo is in neither the search nor the gate split."""
    rows = [json.loads(x) for x in (Path(splits) / "manifest.jsonl").read_text().splitlines() if x.strip()]
    used = {r["repo"] for r in rows if r["split"] in ("search", "gate")}
    repo = {r["instance_id"]: r["repo"] for r in rows}
    return [i for i in split_ids("fresh", splits) if repo.get(i) not in used]


def _path(ref, base):
    path = Path(expand(ref))
    return path if path.is_absolute() else Path(base) / path


def load_run(ref, base="."):
    """{task id: resolved} from one run."""
    if isinstance(ref, dict) and "polyglot" in ref:
        folder = _path(ref["polyglot"], base) / "pairs" / f"r{ref.get('run', 1)}"
        harness = ref.get("harness", "local-coder")
        return {f"{p.parent.parent.name}/{p.parent.name}": bool(read_json(p).get("pass"))
                for p in folder.glob(f"*/*/{harness}.json")}
    path = _path(ref, base)
    if path.is_dir():
        return {p.parent.name: bool(read_json(p).get("resolved")) for p in path.glob("*/result.json")}
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        return {k: bool(v) for k, v in data.items()}
    return {r.get("instance_id") or r["id"]: bool(r.get("resolved", r.get("pass"))) for r in data}


def percentile(values, q):
    """Linear interpolation between order statistics (numpy's default) on sorted values."""
    pos = q * (len(values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (pos - lo) * (values[hi] - values[lo])


def bootstrap(diffs, resamples=rules.BOOTSTRAP_RESAMPLES, seed=rules.BOOTSTRAP_SEED, level=rules.CI_LEVEL):
    """Mean of per-task differences with a percentile bootstrap CI over tasks."""
    n = len(diffs)
    if n == 0:
        raise ValueError("No tasks to compare.")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    return dict(estimate=sum(diffs) / n, ci=[percentile(means, tail), percentile(means, 1 - tail)], n_tasks=n,
                resamples=resamples, seed=seed, level=level)


class Comparison:
    def __init__(self, base=".", allow_missing=False):
        self.base, self.allow_missing = base, allow_missing
        self.deviations, self.missing = [], {}

    def per_task(self, refs, ids, label):
        runs = [load_run(r, self.base) for r in refs]
        out = {}
        for i in ids:
            values = []
            for k, run in enumerate(runs):
                if i not in run:
                    self.missing.setdefault(label, []).append(f"run {k + 1}: {i}")
                values.append(float(run.get(i, False)))
            out[i] = sum(values) / len(values)
        if self.missing.get(label) and not self.allow_missing:
            raise ValueError(f"{label}: {len(self.missing[label])} results missing, e.g. {self.missing[label][:3]}. "
                             "Finish the runs or pass --allow-missing (missing counts as unresolved).")
        return out

    def paired(self, arms, models, ids, label, runs=None):
        """Per task: mean over runs per arm, final - default, averaged over models. Then the bootstrap."""
        diffs, rates, n_runs = [0.0] * len(ids), {}, {}
        for model in models:
            refs = {arm: arms[arm].get(model) for arm in ("default", "final")}
            if not refs["default"] or not refs["final"]:
                raise ValueError(f"{label}: no runs for {model} in both arms.")
            n_runs[model] = {arm: len(r) for arm, r in refs.items()}
            if runs is not None and any(len(r) != runs for r in refs.values()):
                self.deviations.append(f"{label}: {model} has {n_runs[model]} runs per arm; pre-registered {runs}.")
            means = {arm: self.per_task(refs[arm], ids, f"{label}/{model}/{arm}") for arm in refs}
            rates[model] = {arm: sum(means[arm].values()) / len(ids) for arm in refs}
            for k, i in enumerate(ids):
                diffs[k] += (means["final"][i] - means["default"][i]) / len(models)
        return dict(bootstrap(diffs), models=list(models), runs=n_runs, rates=rates)


def analyze(spec, base=".", archive=None, allow_missing=False, splits=SPLITS):
    c = Comparison(base, allow_missing)
    targets, held_out = spec["targets"], spec.get("held_out", [])
    if len(targets) != rules.N_TARGETS:
        raise ValueError(f"Need {rules.N_TARGETS} search targets.")
    test = split_ids("test", splits)
    if len(test) != rules.TEST_TASKS:
        c.deviations.append(f"test split has {len(test)} tasks; pre-registered {rules.TEST_TASKS}.")
    primary = c.paired(spec["test"], targets, test, "primary", rules.PRIMARY_RUNS)
    primary["supported"] = primary["ci"][0] > 0
    secondary = {"a_each_target": {t: c.paired(spec["test"], [t], test, f"a/{t}", rules.PRIMARY_RUNS)
                                   for t in targets},
                 "b_held_out": {m: c.paired(spec["test"], [m], test, f"b/{m}", rules.HELD_OUT_RUNS) for m in held_out}}
    if spec.get("fresh"):
        fresh, clean = split_ids("fresh", splits), fresh_clean_ids(splits)
        for ids, size, label in ((fresh, rules.FRESH_TASKS, "all"), (clean, rules.FRESH_CLEAN_TASKS, "clean")):
            if len(ids) != size:
                c.deviations.append(f"fresh {label} has {len(ids)} tasks; pre-registered {size}.")
        models = [m for m in spec["fresh"]["default"] if m in spec["fresh"]["final"]]
        out = {}
        for name, ids in ((f"all_{len(fresh)}", fresh), (f"clean_{len(clean)}", clean)):
            out[name] = {m: c.paired(spec["fresh"], [m], ids, f"c/{name}/{m}") for m in models}
            if all(t in models for t in targets):
                out[name]["targets_mean"] = c.paired(spec["fresh"], targets, ids, f"c/{name}/targets")
        secondary["c_fresh"] = out
    if spec.get("polyglot"):
        arms = {arm: {"inkling-2-mini": spec["polyglot"][arm]} for arm in ("default", "final")}
        ids = spec.get("polyglot_exercises") or sorted(set().union(*(load_run(r, base)
                                                                     for arm in arms.values() for r in arm["inkling-2-mini"])))
        if len(ids) != rules.POLYGLOT_EXERCISES:
            c.deviations.append(f"Polyglot has {len(ids)} exercises; pre-registered {rules.POLYGLOT_EXERCISES}.")
        d = c.paired(arms, ["inkling-2-mini"], ids, "d/polyglot", rules.HELD_OUT_RUNS)
        d["estimate_points"] = 100 * d["estimate"]
        d["ci_points"] = [100 * x for x in d["ci"]]
        d["non_regression"] = d["ci_points"][0] > rules.POLYGLOT_MIN_LOWER_POINTS
        secondary["d_polyglot"] = d
    reference = {}
    for name, models in (spec.get("reference") or {}).items():
        reference[name] = {}
        for model, ref in models.items():
            run = load_run(ref, base)
            reference[name][model] = dict(rate=sum(run.get(i, False) for i in test) / len(test), runs=1)
    result = dict(preregistration="handoff/tasks/S11-preregistration.md", settings=rules.preregistered(),
                  primary=primary, secondary=secondary, reference=reference, deviations=c.deviations,
                  missing={k: len(v) for k, v in c.missing.items()})
    if archive is not None:
        report = archive.report()
        result["search"] = dict(final=report["final"], iterations=report["iterations"], variants=report["variants"],
                                gpu_hours=report["gpu_hours"])
        result["final_harness"] = (report["final"] or {}).get("final")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    result = analyze(spec, base=args.spec.parent, archive=Archive(args.archive) if args.archive else None,
                     allow_missing=args.allow_missing)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    pr = result["primary"]
    print(f"primary: {pr['estimate']:+.4f} [{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}], supported={pr['supported']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
