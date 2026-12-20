"""S8 final scoring on the Mac (test gold never leaves it): base Gemma, fine-tuned Gemma and Claude Sonnet 5.5 on the
776 LegalBench-RAG-mini questions, with the hypotheses fixed in handoff/tasks/S8-post-training.md on 2026-12-11.

    python -m posttrain.s8_report --gold work/splits/gold/mini776.jsonl --base work/runs/test-base \\
        --ft work/runs/test-ft-ft-v1 --sonnet work/runs/test-sonnet --out work/runs/s8-results.json

Paired differences are per question, source-weighted, with 95% intervals from the contract-cluster bootstrap used in
every Legal RAG study. H3 prices the fine-tuned model's measured GPU-seconds per question (the whole system: routing,
search, reranking, generation and the support check, one request at a time on one L40S) at Modal's L40S sandbox rate
(GPU, 4 cores, 16 GiB) from its pricing page on 2026-12-11, and compares that with Sonnet's measured API cost per
question (the generator call alone, so the comparison favours Sonnet).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval.legal_score import bootstrap
from eval.score import assess, score
from eval.split import read_rows
from legal_rag.corpus import atomic_write
from posttrain.s10_gate import load

L40S_SANDBOX_USD_PER_SECOND = 0.000553 + 4 * 0.00003942 + 16 * 0.00000667  # 0.000817
L40S_GPU_USD_PER_SECOND = 0.000553
NON_INFERIORITY = 0.020


def paired(cases, a, b, metric="f1"):
    diffs = defaultdict(lambda: defaultdict(list))
    for case in cases:
        x, y = (assess(case, rows[case["id"]], None)[0][metric] for rows in (a, b))
        diffs[case["id"].split("/")[0]][case["snippets"][0]["file_path"]].append(x - y)
    sources = [[v for block in blocks.values() for v in block] for blocks in diffs.values()]
    return dict(delta=sum(sum(v) / len(v) for v in sources) / len(sources), interval_95=bootstrap(diffs))


def summary(cases, rows):
    s = score(cases, rows)
    return dict(f1=s["f1"], precision=s["precision"], recall=s["recall"], interval_95=s["interval_95"],
                by_source=s["by_source"], answered=s["answered"], errors=s["errors"], claims=s["claims"],
                mean_seconds=s["mean_seconds"], median_seconds=s["median_seconds"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--ft", required=True, type=Path)
    p.add_argument("--sonnet", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    cases = read_rows(args.gold)
    ids = {c["id"] for c in cases}
    arms = dict(base=load(args.base), ft=load(args.ft), sonnet=load(args.sonnet))
    for name, rows in arms.items():
        if ids - rows.keys():
            p.error(f"{name} lacks {len(ids - rows.keys())} of {len(ids)} questions")
    out = dict(questions=len(cases), arms={k: summary(cases, v) for k, v in arms.items()}, paired={})
    for a, b in (("ft", "base"), ("ft", "sonnet"), ("sonnet", "base")):
        out["paired"][f"{a}-{b}"] = {m: paired(cases, arms[a], arms[b], m) for m in ("f1", "precision", "recall")}
    ft_gpu = sum(arms["ft"][q]["gpu_seconds"] for q in ids) / len(ids)
    sonnet_usd = sum(arms["sonnet"][q]["cost_usd"] for q in ids) / len(ids)
    ft_usd = ft_gpu * L40S_SANDBOX_USD_PER_SECOND
    out["cost"] = dict(ft_gpu_seconds_per_question=ft_gpu, ft_usd_per_question=ft_usd,
                       ft_usd_per_question_gpu_only=ft_gpu * L40S_GPU_USD_PER_SECOND,
                       sonnet_usd_per_question=sonnet_usd, sonnet_usd_total=sonnet_usd * len(ids),
                       ratio_ft_to_sonnet=ft_usd / sonnet_usd,
                       sonnet_reasoning_tokens=sum(arms["sonnet"][q].get("reasoning_tokens", 0) for q in ids))
    h2 = out["paired"]["ft-sonnet"]["f1"]["interval_95"][0]
    out["hypotheses"] = dict(
        H1=out["paired"]["ft-base"]["f1"]["interval_95"][0] > 0,
        H2_non_inferior=h2 > -NON_INFERIORITY, H2_exceeds=h2 > 0,
        H3=out["cost"]["ratio_ft_to_sonnet"] <= 0.1)
    atomic_write(args.out, json.dumps(out, indent=2, allow_nan=False).encode())
    for k, v in out["arms"].items():
        print(f"{k:7s} F1 {v['f1']:.4f}  P {v['precision']:.4f}  R {v['recall']:.4f}  errors {v['errors']}")
    for k, v in out["paired"].items():
        f = v["f1"]
        print(f"{k:12s} dF1 {100 * f['delta']:+.2f} points [{100 * f['interval_95'][0]:+.2f}, {100 * f['interval_95'][1]:+.2f}]")
    c = out["cost"]
    print(f"cost per question: fine-tuned ${c['ft_usd_per_question']:.4f} ({c['ft_gpu_seconds_per_question']:.1f} GPU-s), "
          f"Sonnet ${c['sonnet_usd_per_question']:.4f}; ratio {c['ratio_ft_to_sonnet']:.2f}")
    print(json.dumps(out["hypotheses"]))


if __name__ == "__main__":
    main()
