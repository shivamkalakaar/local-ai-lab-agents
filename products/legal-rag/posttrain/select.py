"""Choose the fine-tuned checkpoint on the dev split, with a rule fixed before any dev run was scored:
the highest source-weighted character F1 (frozen configuration, support threshold 0); candidates within 0.001 F1 go
to the earlier epoch (less training).

    python -m posttrain.select --gold <splits>/gold/dev.jsonl --runs <dev run epoch1> <dev run epoch2> \\
        --adapters <adapter-epoch1.gguf> <adapter-epoch2.gguf> --out selection.json

A candidate run must be complete (all dev questions predicted). The output names the chosen adapter and lists every
candidate's scores, error counts and the base model's dev score if --base is given (rescored at threshold 0).
"""
import argparse
import json
from pathlib import Path

from eval.score import score
from eval.split import read_rows
from eval.threshold_sweep import rethreshold


def load(run):
    return {r["id"]: r for r in (json.loads(f.read_bytes()) for f in Path(run).glob("*/*.json"))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--runs", required=True, nargs="+", type=Path)
    p.add_argument("--adapters", required=True, nargs="+", type=Path)
    p.add_argument("--base", type=Path, help="base model dev run, rescored at threshold 0 for reference")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.gold.name != "dev.jsonl" or args.gold.parent.name != "gold":
        p.error("Selection uses <splits>/gold/dev.jsonl only")
    if len(args.runs) != len(args.adapters):
        p.error("One adapter per run")
    cases = read_rows(args.gold)
    candidates = []
    for epoch, (run, adapter) in enumerate(zip(args.runs, args.adapters), 1):
        config = json.loads((run / "config.json").read_bytes())
        if config["threshold"] != 0:
            p.error(f"{run} was not run at the frozen threshold 0")
        preds = load(run)
        result = score(cases, preds)
        if result["missing"]:
            p.error(f"{run} is incomplete: {result['missing']} dev questions missing")
        candidates.append(dict(epoch=epoch, run=str(run), adapter=str(adapter), f1=result["f1"],
                               precision=result["precision"], recall=result["recall"], errors=result["errors"]))
    best = candidates[0]
    for c in candidates[1:]:
        if c["f1"] > best["f1"] + 0.001:
            best = c
    out = dict(rule="highest dev F1 at threshold 0; within 0.001 the earlier epoch", candidates=candidates,
               chosen=best)
    if args.base:
        base = score(cases, {q: rethreshold(r, 0.0) for q, r in load(args.base).items()})
        out["base_dev"] = dict(run=str(args.base), f1=base["f1"], precision=base["precision"], recall=base["recall"])
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
