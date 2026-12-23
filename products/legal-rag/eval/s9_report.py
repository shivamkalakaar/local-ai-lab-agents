"""Study S9 aggregates on the Mac (test gold never leaves it): the frozen Legal RAG configuration on the held-out test
split of LegalBench-RAG, with the comparisons named in the study design (BM25 and the Study S3 harnesses), the
pre-registered unsupported-statement report at support 0.5, and the pipeline-versus-agent comparison on dev.

    python -m eval.s9_report --index work/index/eval-714 --out work/runs/s9-results.json

All paths default to the S9 runs under work/. Every F1, precision and recall is the source-weighted character score of
eval/score.py (the benchmark authors' scorer), with 95% intervals from the contract-cluster bootstrap; paired
differences are per question with the same bootstrap (posttrain/s8_report.paired).

Comparisons on the 776 LegalBench-RAG-mini questions use the saved Study S3 answers of Gemma 4 31B under Agent Studio
and mini-swe-agent (~/Library/Caches/Tinkering/legal-runs/gemma), which searched only the 72 mini documents; Legal RAG
routes among all 714 documents. The dev comparison re-applies support threshold 0.0 to the saved dev pipeline run with
eval.threshold_sweep.rethreshold, which reproduces the frozen dev F1 of the threshold sweep.

The sentence ceiling (exploratory, not pre-registered) is the score of a system that cites exactly the index sentences
overlapping each reference span.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from eval.score import char_metrics, score
from eval.split import read_rows
from eval.threshold_sweep import rethreshold
from eval.upstream.benchmark_types import QAGroundTruth
from legal_rag.corpus import atomic_write
from legal_rag.index import Index
from posttrain.s8_report import paired
from posttrain.s10_gate import load

WORK = Path("work")
S3_RUNS = Path.home() / "Library" / "Caches" / "Tinkering" / "legal-runs" / "gemma"
FROZEN = dict(mode="pipeline", k=20, rerank=True, threshold=0.0, route_min_score=0.58, route_min_margin=0.0)
METRICS = ("f1", "precision", "recall")


def summary(cases, rows, index=None, **kw):
    s = score(cases, rows, index, **kw)
    keep = ("questions", "answered", "missing", "errors", "f1", "precision", "recall", "document_hit",
            "routing_accuracy", "sentence_recall", "valid_citations", "checked_citations", "citation_validity_rate",
            "unsupported_claims", "claims", "unsupported_claim_rate", "mean_seconds", "median_seconds",
            "mean_gpu_seconds", "interval_95", "by_source")
    return {k: s[k] for k in keep if k in s}


def error_kinds(rows):
    kinds = Counter()
    for r in rows.values():
        if r.get("errors"):
            last = str(r["errors"][-1])
            kind = ("invalid JSON object" if "not a JSON object" in last else
                    "more than 16 claims" if "at most 16 claims" in last else
                    "unknown sentence ID" if "Unknown sentence ID" in last else "other")
            kinds[kind] += 1
    return dict(kinds)


def over_budget_only(rows):
    """Questions whose answer had supported claims with resolved citations but no evidence, because every cited
    sentence alone exceeds the 2,048-character budget of eval/run.evidence_spans (scored as misses)."""
    by = Counter()
    for q, r in rows.items():
        if r.get("claims") and not r.get("spans") and not r.get("errors"):
            cited = [r["citations"][s] for c in r["claims"] if c["supported"] for s in c["sids"] if s in r["citations"]]
            if cited and all(c["end"] - c["start"] > 2048 for c in cited):
                by[q.split("/")[0]] += 1
    return dict(total=sum(by.values()), by_source=dict(by))


def sentence_ceiling(cases, index):
    """Source-weighted means as in eval/score.py, computed with char_metrics directly because some reference spans
    cover more than the 2,048-character evidence budget the scorer enforces on system output."""
    by = {m: {} for m in METRICS}
    over = 0
    for c in cases:
        gold = QAGroundTruth(query=c["query"], snippets=c["snippets"])
        sents = sorted({(g.file_path, s["start"], s["end"]) for g in gold.snippets
                        for s in index.intersect(g.file_path, *g.span)})
        over += sum(b - a for _, a, b in sents) > 2048
        values = char_metrics(gold, sents)
        for m in METRICS:
            by[m].setdefault(c["id"].split("/")[0], []).append(values[m])
    mean = lambda xs: sum(xs) / len(xs)
    out = {m: mean([mean(v) for v in by[m].values()]) for m in METRICS}
    out["by_source"] = {s: {m: mean(by[m][s]) for m in METRICS} for s in by["f1"]}
    out["over_budget"] = over
    return out


def s3_arms():
    arms = {"agent-studio": {}, "mini-swe-agent": {}}
    for shard in sorted(S3_RUNS.glob("2026*-legal-s*of8")):
        for r in json.loads((shard / "results.json").read_bytes()):
            arms[{"ours": "agent-studio", "mini": "mini-swe-agent"}[r["harness"]]][r["qid"]] = r
    return arms


def runs_dir(path):
    rows = {}
    for p in path.glob("*/*.json"):
        row = json.loads(p.read_bytes())
        rows[row["id"]] = row
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--gold", type=Path, default=WORK / "splits" / "gold")
    p.add_argument("--pipeline", type=Path, default=WORK / "runs" / "s9-test-pipeline")
    p.add_argument("--bm25", type=Path, default=WORK / "runs" / "s9-test-bm25")
    p.add_argument("--bm25-mini", type=Path, default=WORK / "parity" / "bm25")
    p.add_argument("--dev-pipeline", type=Path, default=WORK / "runs" / "dev-pipeline-k20-rerank1")
    p.add_argument("--dev-agent", type=Path, default=WORK / "runs" / "s9-dev-agent")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    index = Index(args.index)
    test, mini, dev = (read_rows(args.gold / f"{n}.jsonl") for n in ("test", "mini776", "dev"))

    config = json.loads((args.pipeline / "config.json").read_bytes())
    for key, value in FROZEN.items():
        if config.get(key) != value:
            p.error(f"Test run {key}={config.get(key)!r}, frozen value {value!r}")
    pipeline, bm25 = load(args.pipeline), runs_dir(args.bm25)
    for name, rows in (("pipeline", pipeline), ("bm25", bm25)):
        if {c["id"] for c in test} - rows.keys():
            p.error(f"{name} lacks test questions")

    out = dict(study="S9", frozen=FROZEN, index_sha256=config["index"], questions_sha256=config["questions"],
               splits=dict(test=len(test), dev=len(dev), mini776=len(mini)))
    out["test"] = dict(
        pipeline=summary(test, pipeline, index, mode="pipeline", k=20),
        bm25=summary(test, bm25, mode="bm25", k=10),
        pipeline_errors=error_kinds(pipeline),
        over_budget_only=over_budget_only(pipeline),
        unsupported_at_0_5={k: v for k, v in summary(test, {q: rethreshold(r, 0.5) for q, r in pipeline.items()}).items()
                            if k in ("unsupported_claims", "claims", "unsupported_claim_rate", "f1", "answered")},
        pipeline_minus_bm25={m: paired(test, pipeline, bm25, m) for m in METRICS},
        sentence_ceiling=sentence_ceiling(test, index))

    ids = {c["id"] for c in mini}
    arms = dict(pipeline={q: r for q, r in pipeline.items() if q in ids}, **s3_arms(), bm25_72=runs_dir(args.bm25_mini))
    for name, rows in arms.items():
        if ids - rows.keys():
            p.error(f"{name} lacks {len(ids - rows.keys())} mini questions")
    out["mini776"] = dict(
        arms={k: summary(mini, v) for k, v in arms.items()},
        paired={f"pipeline-{b}": {m: paired(mini, arms["pipeline"], arms[b], m) for m in METRICS}
                for b in ("agent-studio", "mini-swe-agent")},
        sentence_ceiling=sentence_ceiling(mini, index))

    dev_pipeline = {q: rethreshold(r, 0.0) for q, r in load(args.dev_pipeline).items()}
    out["dev"] = dict(pipeline=summary(dev, dev_pipeline, index, mode="pipeline", k=20))
    if (args.dev_agent / "config.json").exists():
        agent = load(args.dev_agent)
        if {c["id"] for c in dev} - agent.keys():
            p.error("agent run lacks dev questions")
        out["dev"]["agent"] = summary(dev, agent, index, mode="agent", k=20)
        out["dev"]["agent_config"] = json.loads((args.dev_agent / "config.json").read_bytes())
        out["dev"]["agent_errors"] = error_kinds(agent)
        out["dev"]["agent_minus_pipeline"] = {m: paired(dev, agent, dev_pipeline, m) for m in METRICS}

    atomic_write(args.out, json.dumps(out, indent=2, allow_nan=False).encode())
    t = out["test"]["pipeline"]
    print(f"test pipeline F1 {t['f1']:.4f} {t['interval_95']['f1']}  bm25 F1 {out['test']['bm25']['f1']:.4f}")
    print(f"unsupported at 0.5: {out['test']['unsupported_at_0_5']}")
    for k, v in out["mini776"]["arms"].items():
        print(f"mini776 {k:15s} F1 {v['f1']:.4f} P {v['precision']:.4f} R {v['recall']:.4f}")
    for k, v in out["mini776"]["paired"].items():
        print(f"{k:24s} dF1 {100 * v['f1']['delta']:+.2f} [{100 * v['f1']['interval_95'][0]:+.2f}, "
              f"{100 * v['f1']['interval_95'][1]:+.2f}]")
    print(f"dev pipeline F1 {out['dev']['pipeline']['f1']:.4f}", "agent:" if "agent" in out["dev"] else "agent pending",
          out["dev"].get("agent", {}).get("f1", ""))


if __name__ == "__main__":
    main()
