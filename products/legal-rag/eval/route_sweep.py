"""Routing accuracy on the dev split over a grid of router thresholds, for selecting --route-min-score and
--route-min-margin.

    uv run python -m eval.route_sweep --corpus work/corpora/eval-714.json --splits work/splits --out work/route-sweep.json

The router ranks all documents of the corpus. With --corpus the router sees titles only; with --index it also sees the
one-line document summaries stored in the index, as the deployed router does.
The script reads only <splits>/gold/dev.jsonl. It has no option to read another split, so thresholds selected
with it never depend on test questions.

Measures, each as a share of all dev questions:
  accuracy  the route names a gold document (the routing_accuracy of eval/score.py; no route counts as incorrect)
  routed    a route is used at all
  wrong     a route is used and names no gold document; search is then restricted to the wrong document
"""
import argparse
import json
from pathlib import Path

from legal_rag.corpus import atomic_write
from legal_rag.route import MIN_MARGIN, MIN_SCORE, Router, accept
from .split import nfc, read_rows


def grid(start, stop, step):
    count = round((stop - start) / step)
    return [round(start + i * step, 4) for i in range(count + 1)]


def measure(tops, golds, min_score, min_margin):
    n = len(golds)
    routed = correct = 0
    for top, gold in zip(tops, golds, strict=True):
        if top and accept(top[0], top[2], min_score, min_margin):
            routed += 1
            correct += top[1] in gold
    return dict(min_score=min_score, min_margin=min_margin, accuracy=correct / n, routed=routed / n,
                wrong=(routed - correct) / n, precision=correct / routed if routed else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", type=Path, help="eval-714 corpus manifest (titles only)")
    source.add_argument("--index", type=Path, help="eval-714 index directory (titles and the stored summaries, as deployed)")
    p.add_argument("--splits", required=True, type=Path, help="directory written by eval/split.py")
    p.add_argument("--max-wrong", type=float, default=None,
                   help="also report the best setting whose wrong-route share is at most this value")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.index:
        import lancedb
        table = lancedb.connect(args.index).open_table("docs").to_arrow().select(["doc_id", "title", "summary"])
        docs = [dict(doc_id=nfc(d["doc_id"]), title=d["title"], summary=d["summary"]) for d in table.to_pylist()]
        features = "titles and summaries"
    else:
        manifest = json.loads(args.corpus.read_bytes())
        docs = [dict(doc_id=nfc(d["doc_id"]), title=d["title"], summary="") for d in manifest["documents"]]
        features = "titles only"
    router = Router(docs)
    cases = read_rows(args.splits / "gold" / "dev.jsonl")
    tops = [router.top(case["query"]) for case in cases]
    golds = [{nfc(s["file_path"]) for s in case["snippets"]} for case in cases]
    rows = [measure(tops, golds, s, m) for s in grid(0, .8, .02) for m in grid(0, .2, .01)]
    # Highest accuracy first; among ties, fewer wrong routes, then the stricter (larger) thresholds.
    rows.sort(key=lambda r: (-r["accuracy"], r["wrong"], -r["min_score"], -r["min_margin"]))
    current = measure(tops, golds, MIN_SCORE, MIN_MARGIN)
    top1 = sum(bool(t) and t[1] in g for t, g in zip(tops, golds)) / len(cases)
    report = dict(split="dev", questions=len(cases), documents=len(docs), features=features,
                  top1_without_thresholds=top1, no_prefix=sum(t is None for t in tops) / len(cases),
                  current_defaults=current, best=rows[0], grid=rows)
    if args.max_wrong is not None:
        bounded = [r for r in rows if r["wrong"] <= args.max_wrong]
        report["best_within_max_wrong"] = dict(max_wrong=args.max_wrong, **(bounded[0] if bounded else {}))
    if args.out:
        atomic_write(args.out, json.dumps(report, indent=1).encode())

    def line(label, r):
        precision = "n/a" if r.get("precision") is None else f"{r['precision']:.3f}"
        return (f"{label:<26} score>={r['min_score']:.2f} margin>={r['min_margin']:.2f}  accuracy {r['accuracy']:.3f}"
                f"  routed {r['routed']:.3f}  wrong {r['wrong']:.3f}  precision {precision}")

    print(f"dev: {len(cases)} questions, {len(docs)} documents, router features: {features}")
    print(f"best document is gold without thresholds: {top1:.3f}; no usable prefix: {report['no_prefix']:.3f}")
    print(line("current defaults", current))
    print(line("highest accuracy", rows[0]))
    if "best_within_max_wrong" in report and "accuracy" in report["best_within_max_wrong"]:
        print(line(f"best with wrong<={args.max_wrong}", report["best_within_max_wrong"]))
    for r in rows[1:10]:
        print(line("", r))


if __name__ == "__main__":
    main()
