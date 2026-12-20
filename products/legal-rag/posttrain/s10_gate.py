"""S10 Stage A gate (rule fixed in handoff/tasks/S10-looped-gemma.md before any arm was scored): Stage B runs only if
the better looped arm (A1 naive, A2 damped) reaches dev-subset F1 >= base F1 - 0.020. Every arm is compared with the
base model's dev rows on the same questions, all rescored at support threshold 0 (the frozen configuration).

    python -m posttrain.s10_gate --gold <splits>/gold/dev.jsonl --questions <splits>/dev400-s10.jsonl \\
        --base <runs>/dev-pipeline-k20-rerank1 --arms A1=<runs>/s10-a1-naive A2=<runs>/s10-a2-damped \\
        A3=<runs>/s10-a3-thinking --out gate.json

Differences are paired per question and source-weighted, with 95% intervals from the contract-cluster bootstrap used
for every Legal RAG study. Arms that are not complete are reported as incomplete and cannot pass the gate.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval.legal_score import bootstrap
from eval.score import assess, score
from eval.split import read_rows
from eval.threshold_sweep import rethreshold

MARGIN = 0.020
LOOPED = ("A1", "A2")


def load(run):
    return {r["id"]: r for r in (json.loads(f.read_bytes()) for f in Path(run).glob("*/*.json"))}


def at_zero(rows):
    return {q: rethreshold(r, 0.0) for q, r in rows.items()}


def paired(cases, arm, base):
    diffs = defaultdict(lambda: defaultdict(list))
    for case in cases:
        a, b = (assess(case, rows[case["id"]], None)[0]["f1"] for rows in (arm, base))
        diffs[case["id"].split("/")[0]][case["snippets"][0]["file_path"]].append(a - b)
    sources = [[v for block in blocks.values() for v in block] for blocks in diffs.values()]
    return sum(sum(v) / len(v) for v in sources) / len(sources), bootstrap(diffs)


def gate(cases, base, arms):
    base, arms = at_zero(base), {name: at_zero(rows) for name, rows in arms.items()}
    ids = {c["id"] for c in cases}
    missing = ids - base.keys()
    if missing:
        raise ValueError(f"Base run lacks {len(missing)} subset questions")
    out = dict(rule=f"Stage B runs if max(F1 A1, F1 A2) >= base F1 - {MARGIN}", questions=len(cases),
               base=dict(f1=score(cases, base)["f1"]), arms={})
    for name, rows in arms.items():
        lacking = len(ids - rows.keys())
        if lacking:
            out["arms"][name] = dict(complete=False, missing=lacking)
            continue
        result = score(cases, rows)
        delta, interval = paired(cases, rows, base)
        out["arms"][name] = dict(complete=True, f1=result["f1"], precision=result["precision"],
                                 recall=result["recall"], errors=result["errors"],
                                 mean_seconds=result["mean_seconds"], delta_f1=delta, delta_interval_95=interval)
    looped = [out["arms"][n] for n in LOOPED if out["arms"].get(n, {}).get("complete")]
    best = max((a["f1"] for a in looped), default=None)
    out["gate"] = ("pending" if len(looped) < len(LOOPED) else
                   "pass" if best >= out["base"]["f1"] - MARGIN else "fail")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--arms", required=True, nargs="+", help="NAME=run directory")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.gold.name != "dev.jsonl" or args.gold.parent.name != "gold":
        p.error("The gate uses <splits>/gold/dev.jsonl only")
    wanted = {r["id"] for r in read_rows(args.questions)}
    cases = [c for c in read_rows(args.gold) if c["id"] in wanted]
    if len(cases) != len(wanted):
        p.error("Every subset question needs a dev gold row")
    arms = {}
    for spec in args.arms:
        name, _, run = spec.partition("=")
        config = json.loads((Path(run) / "config.json").read_bytes())
        if config["threshold"] != 0:
            p.error(f"{run} was not run at the frozen threshold 0")
        arms[name] = load(run)
    out = gate(cases, load(args.base), arms)
    text = json.dumps(out, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
