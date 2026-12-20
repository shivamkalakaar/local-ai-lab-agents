"""Score complete question sets, preserving missing predictions as zero evidence.

Character metrics use LegalBench-RAG 431bc8f. Source weighting and the contract
bootstrap follow harness_benchmark/legal_score.py. All intervals are fractions.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from legal_rag.corpus import atomic_write
from legal_rag.index import Index
from .legal_score import bootstrap
from .split import nfc, read_rows
from .upstream.benchmark_types import QAGroundTruth, RetrievedSnippet
from .upstream.run_benchmark import QAResult


def char_metrics(gold, spans):
    retrieved = [RetrievedSnippet(file_path=nfc(d), span=(a, b), score=1.) for d, a, b in spans]
    result = QAResult(qa_gt=gold, retrieved_snippets=retrieved)
    p, r = result.precision, result.recall
    return dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.,
                document_hit=float(any(s.file_path == g.file_path for s in retrieved for g in gold.snippets)))


def intersects(d, a, b, g):
    return nfc(d) == g.file_path and a < g.span[1] and b > g.span[0]


def assess(case, row, index):
    gold = QAGroundTruth(query=case["query"], snippets=case["snippets"])
    spans = row.get("spans", [])
    if any(a < 0 or b <= a for _, a, b in spans) or sum(b-a for _, a, b in spans) > 2048:
        raise ValueError(f"Invalid evidence spans in {case['id']}")
    values = char_metrics(gold, spans)
    docs = {g.file_path for g in gold.snippets}
    if "route" in row:
        values["routing_accuracy"] = float((row["route"] or {}).get("doc_id") in docs)
    if row.get("mode") in {"bm25", "search"}:
        k = row["k"]
        ranked = row.get("ranked_spans", [])[:k]
        values[f"P@{k}"] = sum(any(intersects(*s, g) for g in gold.snippets) for s in ranked) / k
        values[f"R@{k}"] = sum(any(intersects(*s, g) for s in ranked) for g in gold.snippets) / len(gold.snippets)
        for key, val in char_metrics(gold, ranked).items():
            if key in {"precision", "recall"}:
                values[f"character_{key}@{k}"] = val
    valid = total = 0
    if index is not None:
        wanted = {s["sid"] for g in gold.snippets for s in index.intersect(g.file_path, *g.span)}
        cited = {s["sid"] for d, a, b in spans for s in index.intersect(nfc(d), a, b)}
        values["sentence_recall"] = len(cited & wanted) / len(wanted) if wanted else 0.
        references = row.get("citations", {})
        used = ([sid for claim in row.get("claims", []) for sid in claim["sids"]]
                if row.get("mode") in {"pipeline", "agent"} else list(references))
        for sid in used:
            total += 1
            c = references.get(sid)
            if not c:
                continue
            d, a, b = c["doc_id"], c["start"], c["end"]
            if d in index.meta and c["text"] == index.text(d)[a:b] and any(
                    s["sid"] == sid and s["start"] == a and s["end"] == b for s in index.intersect(d, a, b)):
                valid += 1
    return values, valid, total


def score(cases, predictions, index=None, mode=None, k=10):
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    latencies, gpu = [], []
    missing = errors = claims = unsupported = valid = citations = answered = 0
    for case in cases:
        qid = case["id"]
        row = predictions.get(qid)
        if row is None:
            missing += 1
            row = dict(mode=mode, k=k, route=None) if mode else {}
        values, v, t = assess(case, row, index)
        source, doc = qid.split("/")[0], case["snippets"][0]["file_path"]
        for metric, value in values.items():
            strata[metric][source][doc].append(value)
        answered += bool(row.get("spans"))
        errors += bool(row.get("errors"))
        cs = row.get("claims", [])
        claims += len(cs)
        unsupported += sum(not c["supported"] for c in cs)
        valid += v
        citations += t
        if row.get("seconds") is not None:
            latencies.append(row["seconds"])
        if "gpu_seconds" in row:
            gpu.append(row["gpu_seconds"])
    result = dict(questions=len(cases), answered=answered, missing=missing, errors=errors, by_source={},
                  valid_citations=valid, checked_citations=citations, citation_validity_rate=valid/citations if citations else None,
                  unsupported_claims=unsupported, claims=claims, unsupported_claim_rate=unsupported/claims if claims else None,
                  mean_seconds=statistics.mean(latencies) if latencies else None,
                  median_seconds=statistics.median(latencies) if latencies else None,
                  mean_gpu_seconds=statistics.mean(gpu) if gpu else None, interval_95={})
    for metric, groups in strata.items():
        means = []
        for source, blocks in groups.items():
            mean = statistics.mean(v for values in blocks.values() for v in values)
            means.append(mean)
            result["by_source"].setdefault(source, {})[metric] = mean
        result[metric] = statistics.mean(means)
        result["interval_95"][metric] = bootstrap(groups)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gold", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path)
    group.add_argument("--s3", type=Path, nargs="+", help="S3 shard directories containing results.json")
    p.add_argument("--s3-corpus", type=Path, help="Rebuild S3 spans from saved answer strings and the 72 source files")
    p.add_argument("--index", type=Path, help="index for sentence recall and independent citation validation")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = read_rows(args.gold)
    by_run, settings = defaultdict(dict), {}
    if args.s3_corpus and not args.s3:
        p.error("--s3-corpus requires S3 shard inputs")
    if args.s3:
        texts = None
        if args.s3_corpus:
            from .s3_quotes import answer_to_spans
            texts = {nfc(p.relative_to(args.s3_corpus).as_posix()): p.read_text(encoding="utf-8")
                     for p in args.s3_corpus.rglob("*.txt")}
            if len(texts) != 72:
                p.error("Expected the S3 mini corpus with 72 documents")
        for shard in args.s3:
            for r in json.loads((shard / "results.json").read_bytes()):
                run = f"{r['model']}/{r['harness']}/r{r['run']}"
                if r["qid"] in by_run[run]:
                    p.error(f"Duplicate S3 result for {run} {r['qid']}")
                if texts is not None:
                    r = dict(r, spans=answer_to_spans(r["answer"], texts)["spans"])
                by_run[run][r["qid"]] = r
    else:
        config = json.loads((args.predictions / "config.json").read_bytes())
        run = config["mode"]
        settings[run] = dict(mode=run, k=config["k"])
        by_run[run] = {}
        for path in args.predictions.glob("*/*.json"):
            row = json.loads(path.read_bytes())
            if row["id"] in by_run[run]:
                p.error(f"Duplicate prediction for {row['id']}")
            by_run[run][row["id"]] = row
    index = Index(args.index) if args.index else None
    report = {run: score(cases, rows, index, **settings.get(run, {})) for run, rows in by_run.items()}
    atomic_write(args.out, json.dumps(report, indent=2, allow_nan=False).encode())
    for run, metrics in report.items():
        print(f"{run}: P {metrics['precision']:.4%} R {metrics['recall']:.4%}, {metrics['missing']} missing")


if __name__ == "__main__":
    main()
