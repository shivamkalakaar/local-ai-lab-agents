"""S8 serving-cost analysis (added after the test results at the user's request; not pre-registered, and it does not
change the outcome of H3). Writes work/runs/s8-cost-analysis.json for site/s8_report.py.

    python -m posttrain.s8_cost --gold work/splits/gold/mini776.jsonl --ft work/runs/test-ft-ft-v1 \\
        --throughput work/runs/throughput-ft-c1 work/runs/throughput-ft-c4 work/runs/throughput-ft-c8 \\
        --sonnet-usd-per-question 0.01515 --out work/runs/s8-cost-analysis.json

Method. H3 priced the whole fine-tuned system (routing, search, reranking, generation, support check) at one request
at a time: 10.48 s per question on the full test run. The llama.cpp logs of that run attribute 7,376.13 s over 776
questions to generation (sum of the per-request "total time"), so generation took 9.51 s per question and the rest of
the system 0.98 s. The throughput job (posttrain/throughput.sbatch) replayed the same traced prompts for every fourth
test question at 1, 4 and 8 concurrent requests on one L40S. Generation time at concurrency c is the full-run value
scaled by the measured ratio (subset time at c) / (subset time at 1), which keeps the concurrency-1 row identical to
the H3 measurement. The rest of the system is kept at its one-request-at-a-time value, an upper bound.

Rates. Modal's L40S sandbox rate (GPU, 4 cores, 16 GiB; pricing page on 2026-12-11), the rate H3 used. An owned L40S:
the retail price of one card straight-line over three years, plus its 350 W board power at the September 2026 US
commercial electricity price, at full utilization and at half utilization (capital per busy hour doubles; idle power
is not counted). Owned-hardware figures exclude the host machine, cooling, space and staff.
One-time GPU-hours are from Slurm accounting (elapsed time x GPUs) of the jobs that generated the training answers
(2133484, 2152850), trained the adapter (2159432, 2160457, 2160926, 2162596) and selected the checkpoint on dev
(2164257, 2164258, 2167391, 2167392). Feasibility tests and one crashed attempt (2154991, 0.14 GPU-hours) are excluded.
"""
import argparse
import json
from pathlib import Path

from eval.score import score
from eval.split import read_rows
from legal_rag.corpus import atomic_write
from posttrain.s10_gate import load

GENERATOR_SECONDS_FULL_RUN = 7376.13  # llama.cpp logs of the 8 shards of job 2168820, 782 requests
CARD_USD, YEARS, BOARD_KW, USD_PER_KWH = 8695.0, 3, 0.350, 0.1427
OWNED_FULL = CARD_USD / (YEARS * 8760) + BOARD_KW * USD_PER_KWH
RATES = [
    dict(name="Modal L40S sandbox (rate used for H3)", usd_per_hour=round((0.000553 + 4 * 0.00003942 + 16 * 0.00000667) * 3600, 4),
         basis="Rented: GPU, 4 cores and 16 GiB per second, Modal pricing page, 2026-12-11", source="https://modal.com/pricing"),
    dict(name="Owned L40S, 100% utilization", usd_per_hour=round(OWNED_FULL, 4),
         basis=f"${CARD_USD:,.0f} card over {YEARS} years plus 350 W at {100 * USD_PER_KWH:.2f} cents per kWh",
         source="https://www.newegg.com/p/N82E16888892001"),
    dict(name="Owned L40S, 50% utilization", usd_per_hour=round(2 * CARD_USD / (YEARS * 8760) + BOARD_KW * USD_PER_KWH, 4),
         basis="As above, with the card busy half of the time (capital cost per busy hour doubles)", source="https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a"),
]
POWER_SOURCE = "https://www.pny.com/File%20Library/Company/Support/product-briefs/data-center-gpus/NVIDIA-L40S-Product-Brief.pdf"
GPU_HOURS = dict(training_answers=13.51 + 3.15, training=3.26 + 3.26 + 3.26 + 3.06, checkpoint_selection=3.18 + 2.04 + 1.13 + 1.96)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--ft", required=True, type=Path)
    p.add_argument("--throughput", required=True, type=Path, nargs="+")
    p.add_argument("--sonnet-usd-per-question", required=True, type=float)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    cases = read_rows(args.gold)
    ft = load(args.ft)
    system = sum(ft[c["id"]]["gpu_seconds"] for c in cases) / len(cases)
    generator = GENERATOR_SECONDS_FULL_RUN / len(cases)
    levels = [(json.loads((d / "config.json").read_bytes()), d) for d in args.throughput if (d / "config.json").exists()]
    levels.sort(key=lambda x: x[0]["concurrency"])
    one = next(cfg for cfg, _ in levels if cfg["concurrency"] == 1)
    throughput = []
    for cfg, d in levels:
        rows = load(d)
        subset = [c for c in cases if c["id"] in rows]
        throughput.append(dict(concurrency=cfg["concurrency"], questions=cfg["questions"],
                               gpu_seconds_per_question=cfg["gpu_seconds_per_question"],
                               generator_seconds_scaled=generator * cfg["gpu_seconds_per_question"] / one["gpu_seconds_per_question"],
                               same_first_reply=cfg["same_first_reply"], identical_evidence=sum(
                                   rows[c["id"]]["spans"] == ft[c["id"]]["spans"] for c in subset),
                               f1_subset=score(subset, rows)["f1"], errors=cfg["errors"]))
    f1_original_subset = score([c for c in cases if c["id"] in load(levels[0][1])], ft)["f1"]
    sonnet = args.sonnet_usd_per_question
    cost = []
    for rate in RATES:
        for t in throughput:
            seconds = t["generator_seconds_scaled"] + (system - generator)
            usd = seconds * rate["usd_per_hour"] / 3600
            cost.append(dict(rate=rate["name"], concurrency=t["concurrency"], seconds_per_question=seconds, usd=usd,
                             ratio_to_sonnet=usd / sonnet,
                             generator_only_usd=t["generator_seconds_scaled"] * rate["usd_per_hour"] / 3600,
                             generator_only_ratio_to_sonnet=t["generator_seconds_scaled"] * rate["usd_per_hour"] / 3600 / sonnet))
    total_hours = sum(GPU_HOURS.values())
    out = dict(
        note="Added after the test results; not pre-registered. H3 is unchanged.",
        seconds_per_question=dict(system=system, generator=generator, retrieval_and_checks=system - generator),
        throughput=throughput, f1_subset_evaluated_run=f1_original_subset,
        rates_usd_per_hour=RATES + [dict(name="L40S board power", usd_per_hour=None, basis="350 W maximum board power",
                                         source=POWER_SOURCE)],
        cost_per_question=cost, sonnet_usd_per_question=sonnet,
        training=dict(gpu_hours=total_hours, components=GPU_HOURS,
                      usd_by_rate=[dict(rate=r["name"], usd=total_hours * r["usd_per_hour"]) for r in RATES]))
    atomic_write(args.out, json.dumps(out, indent=2, allow_nan=False).encode())
    print(f"system {system:.3f} s, generator {generator:.3f} s, other {system - generator:.3f} s per question")
    for t in throughput:
        print(f"c={t['concurrency']}: subset {t['gpu_seconds_per_question']:.3f} s -> generator {t['generator_seconds_scaled']:.3f} s; "
              f"same reply {t['same_first_reply']}/{t['questions']}, identical evidence {t['identical_evidence']}, F1 {t['f1_subset']:.4f}")
    for c in cost:
        print(f"{c['rate'][:34]:34s} c={c['concurrency']}: ${c['usd']:.5f} ({c['ratio_to_sonnet']:.3f} of Sonnet); generator only {c['generator_only_ratio_to_sonnet']:.3f}")
    print(f"one-time {total_hours:.2f} GPU-hours:", {r['rate'][:20]: round(r['usd'], 2) for r in out['training']['usd_by_rate']})


if __name__ == "__main__":
    main()
