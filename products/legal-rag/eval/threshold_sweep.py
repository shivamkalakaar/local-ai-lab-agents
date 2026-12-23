"""Select the support-check threshold on the dev split from saved answer runs, with no further model calls.

    python -m eval.threshold_sweep --gold <splits>/gold/dev.jsonl --predictions <runs>/dev-pipeline --out sweep.json

Each saved claim keeps its MiniCheck score and cited sentence IDs, and each run keeps the resolved citations. For every
threshold in the grid, a claim counts as supported when its score is at least the threshold; the evidence is then
rebuilt from the supported claims exactly as eval/run.py builds it (whole sentences in answer order, 2,048-character
budget) and scored with eval/score.py. The script refuses any gold file other than the dev split, so the selected
threshold never depends on test questions.

The selection rule, fixed before any run was scored: the highest source-weighted character F1; among ties within
0.001, the larger threshold (fewer unsupported claims shown to users).
"""
import argparse
import json
from pathlib import Path

from legal_rag.corpus import atomic_write
from .run import evidence_spans
from .score import score
from .split import read_rows


def grid(start=0.0, stop=0.95, step=0.05):
    return [round(start + i * step, 4) for i in range(round((stop - start) / step) + 1)]


def rethreshold(row, threshold, truncate=False):
    """Re-apply a support threshold to a saved run. truncate=False reproduces the evidence rule of the runs scored
    before 2026-12-23 (S8, S9, S10); pass truncate=True for runs whose config.json records evidence="truncate"."""
    claims = [dict(c, supported=c["score"] >= threshold) for c in row.get("claims", [])]
    citations = row.get("citations", {})
    selected = [(sid, citations[sid]) for c in claims if c["supported"] for sid in c["sids"] if sid in citations]
    return dict(row, claims=claims, spans=evidence_spans(selected, truncate))


def sweep(cases, predictions, thresholds):
    rows = []
    for t in thresholds:
        result = score(cases, {q: rethreshold(r, t) for q, r in predictions.items()})
        rows.append(dict(threshold=t, f1=result["f1"], precision=result["precision"], recall=result["recall"],
                         unsupported_claim_rate=result["unsupported_claim_rate"], answered=result["answered"]))
    best = max(rows, key=lambda r: (round(r["f1"], 3), r["threshold"]))
    return dict(questions=len(cases), predictions=len(predictions), grid=rows, best=best)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--predictions", required=True, type=Path, help="run directory written by eval/run.py")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.gold.name != "dev.jsonl" or args.gold.parent.name != "gold":
        p.error("Thresholds are selected on <splits>/gold/dev.jsonl only")
    cases = read_rows(args.gold)
    config = json.loads((args.predictions / "config.json").read_bytes())
    if config["mode"] not in ("pipeline", "agent"):
        p.error("Threshold selection needs an answer run (pipeline or agent)")
    wanted = {c["id"] for c in cases}
    predictions = {}
    for path in args.predictions.glob("*/*.json"):
        row = json.loads(path.read_bytes())
        if row.get("id") in wanted:
            predictions[row["id"]] = row
    report = dict(run=str(args.predictions), mode=config["mode"], **sweep(cases, predictions, grid()))
    if args.out:
        atomic_write(args.out, json.dumps(report, indent=1).encode())
    for r in report["grid"]:
        mark = "  <- selected" if r is report["best"] else ""
        print(f"threshold {r['threshold']:.2f}  F1 {r['f1']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}"
              f"  unsupported {r['unsupported_claim_rate'] or 0:.3f}{mark}")


if __name__ == "__main__":
    main()
