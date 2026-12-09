"""Score the legal suite of the harness benchmark with the authors' scorer (LegalBench-RAG).

    ../../hw1/.venv/bin/python legal_score.py RUN_FOLDER [RUN_FOLDER ...] [--out legal_scores.json]

Run it where the gold spans are (the release archive), not on the machine that ran the harnesses.
Each RUN_FOLDER is an output folder of run_benchmark.py --suite legal (or of reference/run_reference.py);
the shards of one benchmark are merged. Every harness found in the rows gets its own table rows.
The gold comes from the release archive through Codex's legal_eval/official_mini.py, which checks the
archive's fingerprint and the published mini selection (776 questions, 72 documents).
Precision and recall are the upstream QAResult / BenchmarkResult code from an unmodified checkout,
with the upstream weights (each source counts a quarter). A question with no placed quote, or one a
harness never finished, has empty evidence and scores zero on both, as an empty retrieval would.

--keys FILE scores only those questions (reference/legal_subset.json, or a plain JSON list of keys such
as "cuad-1885" or ids such as "cuad/1885"), for every harness. Sources are still weighted equally among
the sources the subset holds. A key a run never answered counts as empty evidence, as above.

The paired difference between the harnesses uses the bootstrap of ../legal_eval/evaluate.py
(compare): resampled by contract within each source, sources weighted equally, 3,000 draws.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEGAL_EVAL = HERE.parent / "legal_eval"
CACHE = Path.home() / "Library" / "Caches" / "Tinkering" / "legalbench-rag"
HARNESSES = ("ours", "mini", "claude-code", "codex")  # table order; other names follow in the order found
NAMES = {"ours": "Agent Studio (ours)", "mini": "mini-swe-agent v2.4.6",
         "claude-code": "Claude Code (Opus 5.5)", "codex": "Codex (GPT-6.2 Astra)"}


def harness_order(rows):
    found = dict.fromkeys(r["harness"] for r in rows)
    return [h for h in HARNESSES if h in found] + [h for h in found if h not in HARNESSES]


def nfc(text):
    return unicodedata.normalize("NFC", text)


def gold(archive, upstream):
    sys.path.insert(0, str(LEGAL_EVAL))
    sys.path.insert(0, str(upstream))
    from official_mini import SOURCES, fetch_mini  # Codex's reader of the release (read-only use)
    from legalbenchrag.benchmark_types import QAGroundTruth

    rows, _ = fetch_mini(archive)
    cases = {}
    for source, index, row in rows:
        cases[f"{source}/{index}"] = (source, QAGroundTruth.model_validate(dict(row, tags=[source])))
    return list(cases.items()), SOURCES


def bootstrap(diffs, seed=174, draws=3000):
    """diffs: {source: {contract: [per-question differences]}} -> 95% interval of the mean difference."""
    rng = random.Random(seed)
    strata = [[(sum(v), len(v)) for v in groups.values()] for groups in diffs.values() if groups]
    out = []
    for _ in range(draws):
        means = []
        for blocks in strata:
            sample = rng.choices(blocks, k=len(blocks))
            means.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
        out.append(sum(means) / len(means))
    out.sort()
    return [out[int(0.025 * draws)], out[int(0.975 * draws) - 1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--archive", type=Path, default=CACHE / "official.zip")
    ap.add_argument("--upstream", type=Path, default=CACHE / "upstream")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--keys", type=Path, help="score only these questions: a JSON list of keys, or a file with a 'keys' list")
    args = ap.parse_args()

    modules = ["legalbenchrag/benchmark.py", "legalbenchrag/benchmark_types.py", "legalbenchrag/run_benchmark.py"]
    if subprocess.check_output(["git", "-C", str(args.upstream), "status", "--porcelain", "--", *modules], text=True):
        raise SystemExit("Use an unmodified checkout of the upstream scorer.")
    commit = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    cases, sources = gold(args.archive, args.upstream)
    if args.keys:
        data = json.loads(args.keys.read_text())
        wanted = {k.replace("/", "-") for k in (data["keys"] if isinstance(data, dict) else data)}
        unknown = sorted(wanted - {qid.replace("/", "-") for qid, _ in cases})
        if unknown:
            raise SystemExit(f"{args.keys}: unknown question keys {unknown[:5]}")
        cases = [c for c in cases if c[0].replace("/", "-") in wanted]
    from legalbenchrag.run_benchmark import BenchmarkResult, QAResult
    from legalbenchrag.benchmark_types import RetrievedSnippet

    rows = [r for run in args.runs for r in json.loads((run / "results.json").read_text())]
    by = {(r["model"], r["harness"], r["run"], r["qid"]): r for r in rows}
    counts = Counter(source for _, (source, _) in cases)
    weights = [0.25 / counts[source] for _, (source, _) in cases]
    report = {"benchmark": "LegalBench-RAG-mini", "upstream_commit": commit, "questions": len(cases),
              "runs": [str(r) for r in args.runs], "models": {}}
    lines = [f"# Legal benchmark: precision and recall (authors' scorer, commit {commit[:7]})\n"]
    if args.keys:
        report["subset"] = {"file": str(args.keys), "questions": len(cases), "by_source": dict(counts)}
        lines = [f"# Legal benchmark: precision and recall (authors' scorer, commit {commit[:7]}), "
                 f"subset {args.keys.name}: {len(cases)} questions\n"]
    per_question = {}

    for model in dict.fromkeys(r["model"] for r in rows):
        report["models"][model] = {}
        lines.append(f"\n## {model}\n")
        lines.append("| Harness | Run | Answered | Precision | Recall | " + " | ".join(f"{s} P / R" for s in sources) + " |")
        lines.append("|---|---|---|---|---|" + "---|" * len(sources))
        for h in harness_order(rows):
            for k in sorted({r["run"] for r in rows if r["model"] == model and r["harness"] == h}):
                results, answered = [], 0
                for qid, (source, gt) in cases:
                    r = by.get((model, h, k, qid))
                    names = {nfc(s.file_path): s.file_path for s in gt.snippets}
                    snips = [RetrievedSnippet(file_path=names.get(nfc(f), nfc(f)), span=(a, b), score=1.0)
                             for f, a, b in (r or {}).get("spans", [])]
                    answered += bool(snips)
                    res = QAResult(qa_gt=gt, retrieved_snippets=snips)
                    results.append(res)
                    per_question[(model, h, k, qid)] = (source, gt.snippets[0].file_path, res.precision, res.recall)
                bench = BenchmarkResult(qa_result_list=results, weights=weights)
                entry = {"answered": answered, "missing": sum((model, h, k, q) not in by for q, _ in cases),
                         "precision": bench.avg_precision, "recall": bench.avg_recall, "by_source": {}}
                cells = []
                for s in sources:
                    if not counts[s]:  # only possible with --keys: the subset has no question from s
                        entry["by_source"][s] = {"precision": None, "recall": None}
                        cells.append("n/a")
                        continue
                    rec, prec = bench.get_avg_recall_and_precision(s)
                    entry["by_source"][s] = {"precision": prec, "recall": rec}
                    cells.append(f"{prec:.1%} / {rec:.1%}")
                report["models"][model][f"{h}/r{k}"] = entry
                lines.append(f"| {NAMES.get(h, h)} | {k} | {answered}/{len(cases)} | {entry['precision']:.1%} | "
                             f"{entry['recall']:.1%} | " + " | ".join(cells) + " |")
        both = sorted({r["run"] for r in rows if r["model"] == model and r["harness"] == "ours"}
                      & {r["run"] for r in rows if r["model"] == model and r["harness"] == "mini"})
        for k in both:
            for metric, i in (("precision", 2), ("recall", 3)):
                diffs = {s: defaultdict(list) for s in sources}
                for qid, (source, _) in cases:
                    o, m = per_question[(model, "ours", k, qid)], per_question[(model, "mini", k, qid)]
                    diffs[source][o[1]].append(o[i] - m[i])
                held = [g for g in diffs.values() if g]  # all four sources unless --keys leaves one out
                mean = sum(sum(x for v in g.values() for x in v) / sum(len(v) for v in g.values())
                           for g in held) / len(held)
                lo, hi = bootstrap(diffs)
                report["models"][model][f"ours_minus_mini_{metric}/r{k}"] = {"difference": mean, "interval_95": [lo, hi]}
                lines.append(f"\nOurs − mini, {metric}, run {k}: {mean:+.1%} (95% interval {lo:+.1%} to {hi:+.1%}, "
                             "resampled by contract within source).")
    report["per_question"] = [{"model": m, "harness": h, "run": k, "qid": q, "precision": v[2], "recall": v[3]}
                              for (m, h, k, q), v in per_question.items()]
    text = "\n".join(lines) + "\n"
    print(text)
    out = args.out or args.runs[0] / "legal_scores.json"
    out.write_text(json.dumps(report, indent=1))
    (out.with_suffix(".md")).write_text(text)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
