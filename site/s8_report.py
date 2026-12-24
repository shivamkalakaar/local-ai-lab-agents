"""Build the report page for Study S8: a fine-tuned, self-hosted Gemma 4 31B compared with the base model and with
Claude Sonnet 5.5 on legal evidence selection (776 LegalBench-RAG-mini questions, Legal RAG pipeline mode).

    python3 site/s8_report.py                # refresh the public data file when the private inputs exist, then build
    python3 site/s8_report.py --no-refresh   # build from docs/research/data/s8-results.json only
    python3 site/s8_report.py --check        # check the built page against the public data file; write nothing

Private inputs (on the scoring machine only; never copied into docs/):
  products/legal-rag/work/runs/s8-results.json   aggregates written by products/legal-rag/posttrain/s8_report.py
  products/legal-rag/work/runs/test-*/           per-question runs of the three arms
  products/legal-rag/work/splits/gold/mini776.jsonl  test reference spans
  the LegalBench-RAG archive (--corpus)          text of the two example passages
  products/legal-rag/work/runs/s2-h4-results.json  second H4 check (62 S2 questions); shown as pending until it exists
  products/legal-rag/work/runs/s8-cost-analysis.json  serving-cost analysis added after the test results (not
                                                      pre-registered); shown as pending until it exists

The refresh step recomputes, from the per-question runs, the counts that s8-results.json does not hold (cited sentences,
evidence characters, retries, unsupported statements, per-question wins, the F1 difference without the base model's
invalid answers) and the two illustrative examples. Before it uses them it reproduces every arm's F1, precision and
recall and the paired F1 interval of s8-results.json with its own scorer and stops if any value differs. Numbers that
cannot be recomputed here (training facts, the dev checkpoint scores, the paired sentence-recall interval, which needs
the evaluation index) come from RECORDED below, each copied from handoff/tasks/S8-post-training.md or the shared
handoff log, and were checked against the runs on 2026-12-19 where the runs allow it.

Outputs: docs/research/data/s8-results.json (aggregates and two short CC BY 4.0 examples only) and
docs/research/fine-tuning-evidence-selection.html, in the shared site style (docs/lab.css, docs/lab-nav.css,
site/lab_navigation.py), with a redirect stub at the former address docs/research/s8-fine-tuning.html. The page names
studies in words; the study ID below is kept only in the data file.
"""
from __future__ import annotations

import argparse
import getpass
import html
import json
import math
import random
import re
import unicodedata
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path

from lab_navigation import footer, moved_page, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = ROOT / "products" / "legal-rag" / "work"
RESULTS = PRIVATE / "runs" / "s8-results.json"
S2_RESULTS = PRIVATE / "runs" / "s2-h4-results.json"
COST_ANALYSIS = PRIVATE / "runs" / "s8-cost-analysis.json"
RUNS = {"base": PRIVATE / "runs" / "test-base", "ft": PRIVATE / "runs" / "test-ft-ft-v1",
        "sonnet": PRIVATE / "runs" / "test-sonnet"}
GOLD = PRIVATE / "splits" / "gold" / "mini776.jsonl"
CORPUS = Path.home() / "Library" / "Caches" / "Tinkering" / "legalbench-rag" / "official.zip"
PUBLIC = ROOT / "docs" / "research" / "data" / "s8-results.json"
OUT = ROOT / "docs" / "research" / "fine-tuning-evidence-selection.html"
OLD = ROOT / "docs" / "research" / "s8-fine-tuning.html"  # former address; now a redirect stub
DQA = "../products/harness-benchmark.html"  # report of the document question answering study (the H4 no-harm check)

STUDY = "S8"  # internal study ID, written to the data file only
TITLE = "A Fine-Tuned Self-Hosted Open-Weight Model Compared with a Frontier Model on Legal Evidence Selection"
ARMS = ("base", "ft", "sonnet")
LABEL = {"base": "Gemma 4 31B, base", "ft": "Gemma 4 31B, fine-tuned", "sonnet": "Claude Sonnet 5.5"}
SHORT = {"base": "base model", "ft": "fine-tuned model", "sonnet": "Claude Sonnet 5.5"}
PAIRS = (("ft-base", "Fine-tuned minus base"), ("ft-sonnet", "Fine-tuned minus Claude Sonnet 5.5"),
         ("sonnet-base", "Claude Sonnet 5.5 minus base"))
SOURCES = (("privacy_qa", "PrivacyQA", 7), ("contractnli", "ContractNLI", 18), ("maud", "MAUD", 18),
           ("cuad", "CUAD", 29))
OPEN_SOURCES = ("cuad", "contractnli")  # CC BY 4.0: the only sources whose text may appear on the page
EXAMPLE_MAX_REFERENCE = 400  # characters of reference text, for the example selection rule
EXCERPT = 280  # characters shown per sentence; longer sentences are shortened

# Facts that the scoring machine cannot recompute. Sources: handoff/tasks/S8-post-training.md ("Results so far" and
# the v2 plan), the handoff log (2026-12-11 to 2026-12-19), products/legal-rag/posttrain/{train.py,train.sbatch,
# select.py,s8_report.py} and the run configurations. Split sizes were recounted from work/splits on 2026-12-19.
RECORDED = {
    "preregistered": "2026-12-11",
    "splits": {"test": {"questions": 776, "documents": 72}, "dev": {"questions": 1310, "documents": 142},
               "train": {"questions": 4798, "documents": 500}},
    "sft": {"plain": 3073, "plain_empty": 219, "hinted": 1070, "total": 4362, "hinted_attempted": 1272,
            "validation_held_out": 100, "plain_threshold": 0.5},
    "training": {"method": "LoRA on a 4-bit quantized copy of the base weights (QLoRA), Unsloth with the Hugging Face "
                           "Trainer", "rank": 16, "alpha": 32, "learning_rate": 1e-4, "schedule": "cosine with 5% warmup",
                 "effective_batch": 16, "epochs": 2, "steps": 534, "max_length": 16384, "gpu": "one NVIDIA L40S",
                 "untrained_adapter_control": {"identical": 3, "checked": 3}},
    "checkpoint": {"rule": "the highest development F1 at support threshold 0, with the earlier epoch chosen when "
                           "two candidates are within 0.001",
                   "dev_f1": {"epoch_1": 0.5907, "epoch_2": 0.5946, "base": 0.5610}, "chosen": "epoch 2"},
    "sentence_recall_ft_minus_base_points": {"delta": 1.83, "interval_95": [0.74, 2.96]},
    "config": {"mode": "pipeline", "k": 20, "reranker": "ibm-granite/granite-embedding-reranker-english-r2",
               "route_min_score": 0.58, "route_min_margin": 0.0, "support_threshold": 0.0, "evidence_budget": 2048,
               "max_output_tokens": 1600, "retries": 1, "llama_cpp": "b13146", "quantization": "Q8_0",
               "adapter_sha256_prefix": "b1cbf54f", "index_digest_prefix": "4d9bb902",
               "support_model": "lytang/MiniCheck-Flan-T5-Large", "unsupported_threshold": 0.5},
    "pricing": {"l40s_sandbox_usd_per_second": 0.000817, "l40s_gpu_usd_per_second": 0.000553,
                "source": "Modal pricing page, 2026-12-11 (L40S with 4 CPU cores and 16 GiB memory)"},
}

# key: (authors as cited in the text, year, full entry in HTML, link)
REFS = {
    "dettmers2023": ("Dettmers et al.", "2023",
                     "Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. 2023. QLoRA: Efficient "
                     "Finetuning of Quantized LLMs. In <i>NeurIPS 2023</i>. arXiv:2305.14314.",
                     "https://arxiv.org/abs/2305.14314"),
    "efron1993": ("Efron and Tibshirani", "1993",
                  "Bradley Efron and Robert J. Tibshirani. 1993. <i>An Introduction to the Bootstrap</i>. Chapman &amp; Hall.",
                  "https://doi.org/10.1201/9780429246593"),
    "gemma2026": ("Gemma Team", "2026", "Gemma Team. 2026. Gemma 4 Technical Report. arXiv:2607.02770.",
                  "https://arxiv.org/abs/2607.02770"),
    "ggml2023": ("ggml-org", "2023", "ggml-org. 2023. llama.cpp: LLM inference in C/C++. GitHub repository.",
                 "https://github.com/ggml-org/llama.cpp"),
    "hendrycks2021": ("Hendrycks et al.", "2021",
                      "Dan Hendrycks, Collin Burns, Anya Chen, and Spencer Ball. 2021. CUAD: An Expert-Annotated NLP Dataset "
                      "for Legal Contract Review. In <i>NeurIPS 2021</i>. arXiv:2103.06268.",
                      "https://arxiv.org/abs/2103.06268"),
    "hu2021": ("Hu et al.", "2021",
               "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu "
               "Chen. 2021. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685. In <i>ICLR 2022</i>.",
               "https://arxiv.org/abs/2106.09685"),
    "koreeda2021": ("Koreeda and Manning", "2021",
                    "Yuta Koreeda and Christopher D. Manning. 2021. ContractNLI: A Dataset for Document-level Natural Language "
                    "Inference for Contracts. In <i>Findings of the Association for Computational Linguistics: EMNLP 2021</i>. "
                    "arXiv:2110.01799.", "https://arxiv.org/abs/2110.01799"),
    "pipitone2024": ("Pipitone and Houir Alami", "2024",
                     "Nicholas Pipitone and Ghita Houir Alami. 2024. LegalBench-RAG: A Benchmark for Retrieval-Augmented "
                     "Generation in the Legal Domain. arXiv:2408.10343.", "https://arxiv.org/abs/2408.10343"),
    "ravichander2019": ("Ravichander et al.", "2019",
                        "Abhilasha Ravichander, Alan W Black, Shomir Wilson, Thomas Norton, and Norman Sadeh. 2019. Question "
                        "Answering for Privacy Policies: Combining Computational and Legal Perspectives. In <i>EMNLP 2019</i>. "
                        "arXiv:1911.00841.", "https://arxiv.org/abs/1911.00841"),
    "tang2024": ("Tang et al.", "2024",
                 "Liyan Tang, Philippe Laban, and Greg Durrett. 2024. MiniCheck: Efficient Fact-Checking of LLMs on "
                 "Grounding Documents. In <i>EMNLP 2024</i>. arXiv:2404.10774.", "https://arxiv.org/abs/2404.10774"),
    "wang2023": ("Wang et al.", "2023",
                 "Steven H. Wang, Antoine Scardigli, Leonard Tang, Wei Chen, Dimitry Levkin, Anya Chen, Spencer Ball, Thomas "
                 "Woodside, Oliver Zhang, and Dan Hendrycks. 2023. MAUD: An Expert-Annotated Legal NLP Dataset for Merger "
                 "Agreement Understanding. In <i>EMNLP 2023</i>. arXiv:2301.00876.", "https://arxiv.org/abs/2301.00876"),
    "zelikman2022": ("Zelikman et al.", "2022",
                     "Eric Zelikman, Yuhuai Wu, Jesse Mu, and Noah D. Goodman. 2022. STaR: Bootstrapping Reasoning With "
                     "Reasoning. In <i>NeurIPS 2022</i>. arXiv:2203.14465.", "https://arxiv.org/abs/2203.14465"),
}
USER_PATH = re.compile(r"(?<![\w.-])/(?:Users|home/users|scratch/users)/[A-Za-z0-9._-]+")


# ------------------------------------------------------------------ refresh: private inputs -> public data file

def nfc(s):
    return unicodedata.normalize("NFC", s)


def char_scores(spans, gold):
    """Character precision, recall and F1 exactly as LegalBench-RAG's QAResult (upstream commit 431bc8f)."""
    retrieved = sum(b - a for _, a, b in spans)
    relevant = sum(g[2] - g[1] for g in gold)
    hit = sum(max(0, min(b, gb) - max(a, ga)) for d, a, b in spans for gd, ga, gb in gold if nfc(d) == gd)
    p = hit / retrieved if retrieved else 0.0
    r = hit / relevant if relevant else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def bootstrap(diffs, seed=174, draws=3000):
    """The contract-cluster bootstrap of products/legal-rag/eval/legal_score.py, reproduced exactly."""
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


def weighted(cases, values):
    """Source-weighted mean and contract-cluster interval of per-question values (None = question left out)."""
    groups = defaultdict(lambda: defaultdict(list))
    for c in cases:
        v = values.get(c["id"])
        if v is not None:
            groups[c["id"].split("/")[0]][c["snippets"][0]["file_path"]].append(v)
    sources = [[v for block in blocks.values() for v in block] for blocks in groups.values()]
    return sum(sum(v) / len(v) for v in sources) / len(sources), bootstrap(groups)


def load_run(folder):
    return {r["id"]: r for r in (json.loads(f.read_bytes()) for f in Path(folder).glob("*/*.json"))}


def retried(row):
    return bool(row.get("retries") or (row.get("trace") or {}).get("retries"))


def corpus_text(archive):
    z = zipfile.ZipFile(archive)
    names = {nfc(n[len("corpus/"):]): n for n in z.namelist() if n.startswith("corpus/")}
    cache = {}

    def text(doc):
        if doc not in cache:
            cache[doc] = z.read(names[nfc(doc)]).decode("utf-8")
        return cache[doc]
    return text, z  # the caller closes the archive


def excerpt(text):
    text = " ".join(text.split())
    if len(text) <= EXCERPT:
        return text, False
    cut = text[:EXCERPT].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…", True


def derived(results, cases, rows, archive):
    """Counts and checks from the per-question runs, plus the two examples. Raises if the scorer disagrees."""
    ids = [c["id"] for c in cases]
    gold = {c["id"]: [(nfc(s["file_path"]), *s["span"]) for s in c["snippets"]] for c in cases}
    scores = {k: {q: char_scores(rows[k][q].get("spans", []), gold[q]) for q in ids} for k in ARMS}
    for k in ARMS:  # reproduce s8-results.json before using anything computed here
        for i, metric in enumerate(("precision", "recall", "f1")):
            mine = weighted(cases, {q: scores[k][q][i] for q in ids})[0]
            if abs(mine - results["arms"][k][metric]) > 1e-9:
                raise SystemExit(f"scorer mismatch: {k} {metric} {mine} vs {results['arms'][k][metric]}")
    f1 = {k: {q: scores[k][q][2] for q in ids} for k in ARMS}
    d, ci = weighted(cases, {q: f1["ft"][q] - f1["base"][q] for q in ids})
    ref = results["paired"]["ft-base"]["f1"]
    if abs(d - ref["delta"]) > 1e-9 or any(abs(x - y) > 1e-9 for x, y in zip(ci, ref["interval_95"])):
        raise SystemExit("bootstrap mismatch with s8-results.json")

    out = {"arms": {}, "paired": {}}
    for k in ARMS:
        r = rows[k]
        claims = [c for q in ids for c in r[q].get("claims", [])]
        a = dict(statements=len(claims),
                 mean_cited_sentences=sum(len({s for c in r[q].get("claims", []) for s in c["sids"]}) for q in ids) / len(ids),
                 mean_evidence_characters=sum(sum(b - a for _, a, b in r[q].get("spans", [])) for q in ids) / len(ids),
                 questions_retried=sum(retried(r[q]) for q in ids),
                 invalid_after_retry=sum(bool(r[q].get("errors")) for q in ids))
        if all(c.get("score") is not None for c in claims):
            a["unsupported_statements"] = sum(c["score"] < RECORDED["config"]["unsupported_threshold"] for c in claims)
            a["unsupported_share"] = a["unsupported_statements"] / len(claims)
        if k == "sonnet":
            a["answers_with_reasoning_tokens"] = sum(r[q].get("reasoning_tokens", 0) > 0 for q in ids)
            a["model_calls"] = sum(r[q].get("model_calls", 0) for q in ids)
        if a["invalid_after_retry"] != results["arms"][k]["errors"]:
            raise SystemExit(f"error count mismatch for {k}")
        out["arms"][k] = a
    for a, b in (("ft", "base"), ("ft", "sonnet"), ("sonnet", "base")):
        better = sum(f1[a][q] > f1[b][q] for q in ids)
        worse = sum(f1[a][q] < f1[b][q] for q in ids)
        out["paired"][f"{a}-{b}"] = {"questions_better": better, "questions_worse": worse,
                                     "questions_tied": len(ids) - better - worse}
    invalid = {q for q in ids if rows["base"][q].get("errors")}
    d, ci = weighted(cases, {q: f1["ft"][q] - f1["base"][q] for q in ids if q not in invalid})
    out["paired"]["ft-base"]["f1_without_base_invalid"] = {"delta": d, "interval_95": ci, "questions": len(ids) - len(invalid)}

    def share(k, q):
        cs = rows[k][q].get("claims", [])
        return sum(c["score"] < RECORDED["config"]["unsupported_threshold"] for c in cs) / len(cs) if cs else None
    both = {q: (share("ft", q), share("base", q)) for q in ids}
    both = {q: x - y for q, (x, y) in both.items() if x is not None and y is not None}
    d, ci = weighted(cases, both)
    out["paired"]["ft-base"]["unsupported_share"] = {"delta": d, "interval_95": ci, "questions": len(both)}
    out["index_digest_prefix"] = json.loads((RUNS["base"] / "config.json").read_bytes())["index"][:8]
    if json.loads((RUNS["ft"] / "config.json").read_bytes())["index"][:8] != out["index_digest_prefix"]:
        raise SystemExit("base and fine-tuned runs used different indexes")

    # Examples: CUAD and ContractNLI questions with under 400 reference characters; the largest F1 difference in each
    # direction between the fine-tuned model and Claude Sonnet 5.5 (first in benchmark order on a tie).
    eligible = [c for c in cases if c["id"].split("/")[0] in OPEN_SOURCES
                and sum(s["span"][1] - s["span"][0] for s in c["snippets"]) < EXAMPLE_MAX_REFERENCE]
    gap = {c["id"]: f1["ft"][c["id"]] - f1["sonnet"][c["id"]] for c in eligible}
    pick = [max(eligible, key=lambda c: gap[c["id"]]), min(eligible, key=lambda c: gap[c["id"]])]
    text, z = corpus_text(archive)
    examples = []
    with z:
        for case, favoured in zip(pick, ("ft", "sonnet")):
            q, src = case["id"], case["id"].split("/")[0]
            refs = [excerpt(text(d)[a:b]) + (b - a,) for d, a, b in gold[q]]
            arms = {}
            for k in ARMS:
                spans = rows[k][q].get("spans", [])
                cited = []
                for d, a, b in spans:
                    inside = sum(max(0, min(b, gb) - max(a, ga)) for gd, ga, gb in gold[q] if gd == nfc(d))
                    t, cut = excerpt(text(d)[a:b])
                    cited.append(dict(characters=b - a, reference_characters=inside, excerpt=t, shortened=cut))
                p, r, f = scores[k][q]
                arms[k] = dict(precision=p, recall=r, f1=f, statements=len(rows[k][q].get("claims", [])), cited=cited)
            examples.append(dict(id=q, source=dict(SOURCES_NAMES)[src], licence="CC BY 4.0", favoured=favoured,
                                 document=Path(gold[q][0][0]).stem, question=case["query"],
                                 f1_difference_ft_minus_sonnet=gap[q],
                                 reference=[dict(characters=n, excerpt=t, shortened=cut) for t, cut, n in refs],
                                 arms=arms))
    out["examples"] = dict(rule=dict(sources=["CUAD", "ContractNLI"], max_reference_characters=EXAMPLE_MAX_REFERENCE,
                                     eligible=len(eligible)), items=examples)
    return out


SOURCES_NAMES = [(k, n) for k, n, _ in SOURCES]


def s2_summary(path):
    """Aggregates of the second H4 check, or a pending marker if the file is missing or not in the expected form."""
    if not path.exists():
        return {"status": "pending"}
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
        p, arms = r["primary"], r["arms"]
        acc = {k: arms[k]["accuracy"]["overall"] for k in ("base", "ft")}
        return {"status": "complete", "items": int(r["items"]), "tasks": int(r["tasks"]), "unit": r.get("unit"),
                "base_correct": int(acc["base"]["correct"]), "ft_correct": int(acc["ft"]["correct"]),
                "n": int(acc["base"]["n"]), "difference": float(p["difference"]),
                "interval_95": [float(x) for x in p["interval_95"]], "mcnemar_p": float(p["mcnemar_p"]),
                "no_regression": bool(p["h4_no_regression"]), "configs_equal": bool(r.get("configs_equal")),
                "bootstrap": r.get("bootstrap", {}).get("method")}
    except (KeyError, TypeError, ValueError) as exc:
        print(f"warning: {path.name} is not in the expected form ({exc!r}); the S2 check is shown as pending")
        return {"status": "pending"}


def https(url):
    url = str(url or "").strip()
    return url if re.match(r"^https?://[^\s\"<>]+$", url) else ""


def cost_summary(path):
    """The serving-cost analysis (not pre-registered), or a pending marker if the file is missing or malformed."""
    if not path.exists():
        return {"status": "pending"}
    try:
        r = json.loads(path.read_text(encoding="utf-8"))
        sec = r["seconds_per_question"]
        return {
            "status": "complete", "preregistered": False, "note": str(r.get("note") or ""),
            "seconds_per_question": {k: float(sec[k]) for k in ("system", "generator", "retrieval_and_checks")},
            "throughput": [{"concurrency": int(t["concurrency"]), "questions": int(t["questions"]),
                            "gpu_seconds_per_question": float(t["gpu_seconds_per_question"]),
                            "same_first_reply": int(t["same_first_reply"]),
                            "identical_evidence": None if t.get("identical_evidence") is None else int(t["identical_evidence"]),
                            "generator_seconds_scaled": float(t["generator_seconds_scaled"]),
                            "f1_subset": None if t.get("f1_subset") is None else float(t["f1_subset"])}
                           for t in r["throughput"]],
            "f1_subset_evaluated_run": None if r.get("f1_subset_evaluated_run") is None else float(r["f1_subset_evaluated_run"]),
            "rates": [{"name": str(x["name"]), "basis": str(x["basis"]), "source": https(x.get("source")),
                       "usd_per_hour": None if x.get("usd_per_hour") is None else float(x["usd_per_hour"])}
                      for x in r["rates_usd_per_hour"]],
            "cost_per_question": [{"rate": str(x["rate"]), "concurrency": int(x["concurrency"]), "usd": float(x["usd"]),
                                   "seconds_per_question": float(x["seconds_per_question"]),
                                   "ratio_to_sonnet": float(x["ratio_to_sonnet"]),
                                   "generator_only_ratio_to_sonnet": float(x["generator_only_ratio_to_sonnet"])}
                                  for x in r["cost_per_question"]],
            "sonnet_usd_per_question": float(r["sonnet_usd_per_question"]),
            "training": {"gpu_hours": float(r["training"]["gpu_hours"]),
                         "components": {k: float(v) for k, v in r["training"]["components"].items()},
                         "usd_by_rate": [{"rate": str(x["rate"]), "usd": float(x["usd"])}
                                         for x in r["training"]["usd_by_rate"]]},
        }
    except (KeyError, TypeError, ValueError) as exc:
        print(f"warning: {path.name} is not in the expected form ({exc!r}); the serving-cost section is shown as pending")
        return {"status": "pending"}


def public_from(results, extra, s2, cost_analysis):
    arms = {}
    for k in ARMS:
        a = results["arms"][k]
        arms[k] = dict(label=LABEL[k], f1=a["f1"], precision=a["precision"], recall=a["recall"],
                       interval_95={m: a["interval_95"][m] for m in ("f1", "precision", "recall")},
                       routing_accuracy_interval_95=a["interval_95"]["routing_accuracy"],
                       by_source={s: {m: a["by_source"][s][m] for m in ("precision", "recall", "f1", "routing_accuracy")}
                                  for s, _, _ in SOURCES},
                       questions_with_evidence=a["answered"], mean_seconds=a["mean_seconds"],
                       citations=dict(valid=results["citations"][k]["valid"], checked=results["citations"][k]["checked"]),
                       sentence_recall=results["citations"][k]["sentence_recall"],
                       sentence_recall_interval_95=results["citations"][k]["sentence_recall_ci"],
                       **extra["arms"][k])
    paired = {}
    for key, _ in PAIRS:
        paired[key] = {m: results["paired"][key][m] for m in ("f1", "precision", "recall")}
        paired[key].update(extra["paired"].get(key, {}))
    c = results["cost"]
    cost = dict(ft_gpu_seconds_per_question=c["ft_gpu_seconds_per_question"], ft_usd_per_question=c["ft_usd_per_question"],
                ft_usd_per_question_gpu_only=c["ft_usd_per_question_gpu_only"],
                sonnet_usd_per_question=c["sonnet_usd_per_question"], sonnet_usd_total=c["sonnet_usd_total"],
                ratio_ft_to_sonnet=c["ratio_ft_to_sonnet"],
                ratio_ft_to_sonnet_gpu_only=c["ft_usd_per_question_gpu_only"] / c["sonnet_usd_per_question"],
                sonnet_reasoning_tokens=c["sonnet_reasoning_tokens"])
    if extra["index_digest_prefix"] != RECORDED["config"]["index_digest_prefix"]:
        raise SystemExit("index digest differs from the recorded one")
    return dict(study=STUDY, title=TITLE, generated=date.today().isoformat(), questions=results["questions"],
                note="Aggregates only. Per-question outputs and the test reference spans are not released.",
                sources=[dict(key=k, name=n, questions=results["questions"] // len(SOURCES), documents=d)
                         for k, n, d in SOURCES],
                arms=arms, paired=paired, cost=cost, hypotheses=results["hypotheses"], recorded=RECORDED,
                examples=extra["examples"], s2_check=s2, cost_analysis=cost_analysis)


def refresh(args):
    old = json.loads(args.public.read_text(encoding="utf-8")) if args.public.exists() else None
    s2, ca = s2_summary(args.s2), cost_summary(args.cost)
    if not args.results.exists():
        if old is None:
            raise SystemExit(f"neither {args.results.name} nor the public data file exists")
        old["s2_check"] = s2 if s2["status"] == "complete" else old.get("s2_check", s2)
        old["cost_analysis"] = ca if ca["status"] == "complete" else old.get("cost_analysis", ca)
        data = old
    else:
        results = json.loads(args.results.read_text(encoding="utf-8"))
        if all(p.exists() for p in RUNS.values()) and GOLD.exists() and args.corpus.exists():
            cases = [json.loads(line) for line in GOLD.read_text().splitlines() if line.strip()]
            rows = {k: load_run(p) for k, p in RUNS.items()}
            if any(len(rows[k]) != results["questions"] for k in ARMS):
                raise SystemExit("a run folder is incomplete")
            extra = derived(results, cases, rows, args.corpus)
        elif old is not None:
            print("warning: per-question runs, gold or corpus missing; keeping the derived numbers of the public file")
            extra = dict(arms={k: {m: v for m, v in old["arms"][k].items() if m in DERIVED_ARM} for k in ARMS},
                         paired={k: {m: v for m, v in old["paired"][k].items() if m not in ("f1", "precision", "recall")}
                                 for k in old["paired"]},
                         index_digest_prefix=RECORDED["config"]["index_digest_prefix"], examples=old["examples"])
        else:
            raise SystemExit("the per-question runs are needed for the first refresh")
        data = public_from(results, extra, s2, ca)
    text = json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    names = {n for n in (Path.home().name, getpass.getuser()) if len(n) >= 4}
    if USER_PATH.search(text) or any(re.search(re.escape(n), text, re.I) for n in names):
        raise SystemExit("refusing to write the public data file: it contains a user path or name")
    args.public.parent.mkdir(parents=True, exist_ok=True)
    args.public.write_text(text, encoding="utf-8")
    print(f"wrote {args.public} (S2 check: {data['s2_check']['status']}; "
          f"serving cost: {data['cost_analysis']['status']})")
    return data


DERIVED_ARM = {"statements", "mean_cited_sentences", "mean_evidence_characters", "questions_retried",
               "invalid_after_retry", "unsupported_statements", "unsupported_share", "answers_with_reasoning_tokens",
               "model_calls"}


# ------------------------------------------------------------------ formatting

def esc(x) -> str:
    return html.escape(str(x))


def minus(s: str) -> str:
    return s.replace("-", "−")


def f3(x) -> str:
    return f"{x:.3f}"


def f2(x) -> str:
    return f"{x:.2f}"


def pts(x, digits=2) -> str:
    """A difference of fractions in points (x 100), signed, with a true minus sign."""
    return minus(f"{100 * x:+.{digits}f}")


def ci_pts(ci, digits=2) -> str:
    return f"{pts(ci[0], digits)} to {pts(ci[1], digits)}"


def rec_pts(x) -> str:
    return minus(f"{x:+.2f}")


def pct(x, digits=1) -> str:
    return f"{100 * x:.{digits}f}%"


def n0(x) -> str:
    return f"{round(x):,}"


def usd(x, digits=4) -> str:
    return f"${x:.{digits}f}"


def citep(*keys) -> str:
    return "(" + "; ".join(f'<a href="#ref-{k}">{REFS[k][0]}, {REFS[k][1]}</a>' for k in keys) + ")"


def citet(key) -> str:
    return f'<a href="#ref-{key}">{REFS[key][0]} ({REFS[key][1]})</a>'


def ul(items, cls="points") -> str:
    items = [i for i in items if i]
    return f'<ul class="{cls}">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def table(head, rows, cls="data", text_cols=()) -> str:
    """First column is a row header; other columns are right-aligned numbers unless listed in text_cols."""
    num = lambda i: i and i not in text_cols
    th = "".join(('<th class="n" scope="col">' if num(i) else '<th scope="col">') + f"{h}</th>" for i, h in enumerate(head))
    body = "".join("<tr>" + "".join((f'<th scope="row">{c}</th>' if i == 0 else
                                     f'<td class="n">{c}</td>' if num(i) else f"<td>{c}</td>")
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


TN: dict = {}  # table numbers in order of appearance, set by number_tables()


def number_tables(d):
    keys = ["splits", "models", "scores", "hypotheses", "source"] + (["cost"] if cost_done(d) else [])
    TN.clear()
    TN.update({k: i for i, k in enumerate(keys, 1)})


def tref(key) -> str:
    return f'<a href="#table-{key}">Table {TN[key]}</a>'


def caption(key, text) -> str:
    """Paper style: the caption sits above its table."""
    return f'<p class="caption" id="table-{key}"><b>Table {TN[key]}.</b> {text}</p>'


def ol(items) -> str:
    return '<ol class="points">' + "".join(f"<li>{i}</li>" for i in items if i) + "</ol>"


def p2(x, digits=2) -> str:
    """A difference in points (x 100) with a minus sign only when negative."""
    return minus(f"{100 * x:.{digits}f}")


def ci2(ci, digits=2) -> str:
    return f"{p2(ci[0], digits)} to {p2(ci[1], digits)}"


def either(items):
    """'1', '1 or 8', '1, 4 or 8'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


# ------------------------------------------------------------------ page sections (short paper layout)

def cost_done(d):
    return (d.get("cost_analysis") or {}).get("status") == "complete"


def s2_state(d):
    s = d.get("s2_check") or {}
    return s if s.get("status") == "complete" else None


def h4_ok(d):
    """True or False once all three parts are in, None while part (c) is pending."""
    ft, base = d["arms"]["ft"], d["arms"]["base"]
    u = d["paired"]["ft-base"]["unsupported_share"]["interval_95"]
    test_ok = (ft["citations"]["valid"] == ft["citations"]["checked"]
               and base["citations"]["valid"] == base["citations"]["checked"] and (u[0] <= 0 <= u[1] or u[1] < 0))
    s = s2_state(d)
    return None if s is None and test_ok else test_ok and (s is None or s["no_regression"])


def check_prose(d):
    """The page text states these directions in words. Stop if the data say otherwise."""
    a, h = d["arms"], d["hypotheses"]
    claims = {
        "H1 supported": h["H1"], "H2 exceeds": h["H2_exceeds"], "H3 not supported": not h["H3"],
        "Sonnet recall above fine-tuned": a["sonnet"]["recall"] > a["ft"]["recall"],
        "Sonnet precision below fine-tuned": a["sonnet"]["precision"] < a["ft"]["precision"],
        "Sonnet cites more sentences": a["sonnet"]["mean_cited_sentences"] > a["ft"]["mean_cited_sentences"],
        "fine-tuned F1 up on every source": all(a["ft"]["by_source"][s]["f1"] > a["base"]["by_source"][s]["f1"]
                                                for s, _, _ in SOURCES),
        "fine-tuned model has no invalid answer": a["ft"]["invalid_after_retry"] == 0,
    }
    wrong = [k for k, ok in claims.items() if not ok]
    if wrong:
        raise SystemExit(f"the page text no longer matches the data: {wrong}")


def sources_split(d):
    a, names = d["arms"], dict(SOURCES_NAMES)
    ahead = [names[s] for s, _, _ in SOURCES if a["sonnet"]["by_source"][s]["f1"] > a["ft"]["by_source"][s]["f1"]]
    behind = [names[s] for s, _, _ in SOURCES if a["sonnet"]["by_source"][s]["f1"] < a["ft"]["by_source"][s]["f1"]]
    return " and ".join(ahead), " and ".join(behind)


def example(d, source):
    return next((e for e in (d.get("examples") or {}).get("items", []) if e["source"] == source), None)


def lede_cost(d):
    """One sentence on the serving-cost analysis, which was added after the test results."""
    if not cost_done(d):
        return ""
    ca = d["cost_analysis"]
    top = max(t["concurrency"] for t in ca["throughput"])
    rows = {x["rate"]: x["ratio_to_sonnet"] for x in ca["cost_per_question"] if x["concurrency"] == top}
    rented = next((v for k, v in rows.items() if k.startswith("Modal")), None)
    owned = sorted(v for k, v in rows.items() if k.startswith("Owned"))
    if rented is None or not owned:
        return ""
    return (f" In an analysis added after the test results, serving {top} requests at once on one GPU lowered the "
            f"ratio to {f2(rented)} at the same rental rate and to {f2(owned[0])}–{f2(owned[-1])} on an owned GPU.")


def scores_table(d):
    a = d["arms"]
    cell = lambda k, m: (f'{f3(a[k][m])} <span class="thsub">[{f3(a[k]["interval_95"][m][0])}, '
                         f'{f3(a[k]["interval_95"][m][1])}]</span>')
    short = {"base": "Base", "ft": "Fine-tuned (ours)", "sonnet": "Claude Sonnet 5.5"}
    rows = [(short[k], *[cell(k, m) for m in ("f1", "precision", "recall")]) for k in ARMS]
    return (caption("scores", f"Scores on the {d['questions']:,} test questions, with 95% CIs in brackets. Base and "
                              "fine-tuned are Gemma 4 31B.")
            + table(("Model", "F1", "Precision", "Recall"), rows))


def hypotheses_table(d):
    p, a, c, h = d["paired"], d["arms"], d["cost"], d["hypotheses"]
    s, u, ok = s2_state(d), p["ft-base"]["unsupported_share"], h4_ok(d)
    yes = lambda b: "Supported" if b else "Not supported"
    rows = [
        ("H1", f'F1 {pts(p["ft-base"]["f1"]["delta"])} points ({ci2(p["ft-base"]["f1"]["interval_95"])})', yes(h["H1"])),
        ("H2", f'F1 {pts(p["ft-sonnet"]["f1"]["delta"])} points ({ci2(p["ft-sonnet"]["f1"]["interval_95"])})',
         "Supported; the fine-tuned model is better" if h["H2_exceeds"] else yes(h["H2_non_inferior"])),
        ("H3", f'Cost ratio {f2(c["ratio_ft_to_sonnet"])}', yes(h["H3"])),
        ("H4", f'(a) {a["ft"]["citations"]["valid"]:,} of {a["ft"]["citations"]["checked"]:,} citations valid<br>'
               f'(b) {pts(u["delta"])} points ({ci2(u["interval_95"])})<br>'
               + (f'(c) {s["ft_correct"]} of {s["n"]} correct, against {s["base_correct"]} of {s["n"]}' if s
                  else "(c) pending"),
         "Pending" if ok is None else yes(ok)),
    ]
    return (caption("hypotheses", "Outcome of each hypothesis. Differences are the fine-tuned model minus the "
                                  "comparison model, with 95% CIs.")
            + table(("Hypothesis", "Result", "Outcome"), rows, text_cols=(1, 2)))


def source_table(d):
    a = d["arms"]
    rows = [(name, *[f3(a[k]["by_source"][key]["f1"]) for k in ARMS]) for key, name, _ in SOURCES]
    rows.append(("All four, equal weight", *[f3(a[k]["f1"]) for k in ARMS]))
    docs = ", ".join(f"{name} {n}" for _, name, n in SOURCES)
    return (caption("source", f"F1 by dataset, {d['questions'] // 4} test questions each (test documents: {docs}). "
                              "Per-dataset CIs were not computed.")
            + table(("Dataset", "Base", "Fine-tuned", "Claude Sonnet 5.5"), rows))


def rate_label(name):
    """Short rate names for Table 6 and the rate sources."""
    if name.startswith("Modal"):
        return "Rented (Modal)"
    m = re.search(r"(\d+)% utilization", name)
    if m:
        return {"100": "Owned, busy all the time", "50": "Owned, busy half the time"}.get(m[1], f"Owned, busy {m[1]}%")
    return name


def diff_chart(d):
    """Figure 1: paired differences (points) with 95% CIs, as dots and whiskers. Inline SVG tracks in an HTML grid,
    so the labels stay legible at phone width; each value is also printed at the end of its row."""
    bounds = [abs(100 * x) for key, _ in PAIRS for m in ("f1", "precision", "recall")
              for x in d["paired"][key][m]["interval_95"]]
    top = 5 * math.ceil(max(bounds) / 5)
    pos = lambda v: (100 * v + top) / (2 * top) * 100
    tick_vals = list(range(-top, top + 1, 5))
    grid = "".join(f'<line class="g" x1="{pos(t / 100):.2f}%" x2="{pos(t / 100):.2f}%" y1="0" y2="100%"/>'
                   for t in tick_vals if t)
    zero = f'<line class="z" x1="{pos(0):.2f}%" x2="{pos(0):.2f}%" y1="0" y2="100%"/>'
    ticks = "".join(f'<span class="{"minor" if t % 10 else "major"}" style="left:{pos(t / 100):.2f}%">'
                    f'{minus(f"{t:+d}") if t else "0"}</span>' for t in tick_vals)
    names = {"f1": "F1", "precision": "Precision", "recall": "Recall"}
    groups = []
    for key, title in PAIRS:
        rows = []
        for m in ("f1", "precision", "recall"):
            v = d["paired"][key][m]
            lo, hi, x = pos(v["interval_95"][0]), pos(v["interval_95"][1]), pos(v["delta"])
            tip = f"{names[m]}, {title.lower()}: {pts(v['delta'])} points (95% CI {ci_pts(v['interval_95'])})"
            rows.append(
                f'<div class="dw-row {m}" title="{esc(tip)}"><span class="rname">{names[m]}</span>'
                f'<svg class="dw-track" aria-hidden="true" focusable="false">{grid}{zero}'
                f'<line class="w" x1="{lo:.2f}%" x2="{hi:.2f}%" y1="11" y2="11"/>'
                f'<line class="w" x1="{lo:.2f}%" x2="{lo:.2f}%" y1="7" y2="15"/>'
                f'<line class="w" x1="{hi:.2f}%" x2="{hi:.2f}%" y1="7" y2="15"/>'
                f'<circle class="d" cx="{x:.2f}%" cy="11" r="5"/></svg>'
                f'<span class="val">{pts(v["delta"], 1)}</span></div>')
        groups.append(f'<div class="dw-grp"><p class="glabel">{title}</p>{"".join(rows)}</div>')
    axis = f'<div class="dw-axis" aria-hidden="true"><span></span><div class="ticks">{ticks}</div><span></span></div>'
    return (f'<div class="dw" role="group" aria-label="Paired differences in F1, precision and recall with 95% '
            f'confidence intervals; each value is printed at the end of its row.">{"".join(groups)}{axis}'
            f'<p class="dw-xlabel">Difference in points (score × 100). Right of 0 favours the first-named model.</p></div>')


def both(items):
    """'1', '1 and 8', '1, 4 and 8'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def abstract(d):
    a, c = d["arms"], d["cost"]
    return ("We test whether a fine-tuned open-weight model, run on one GPU, can match a frontier model on a narrow legal "
            "task. The task is to pick the sentences of a contract or privacy policy that answer a question. We trained "
            f"a low-rank adapter for Gemma 4 31B on {RECORDED['sft']['total']:,} of its own answers that agreed with "
            f"human labels. On the {d['questions']:,} test questions of LegalBench-RAG-mini, with the same input for "
            f"every model, the fine-tuned model reached an F1 of {f3(a['ft']['f1'])}, against {f3(a['base']['f1'])} for "
            f"the base model and {f3(a['sonnet']['f1'])} for Claude Sonnet 5.5. Served one question at a time on a "
            f"rented GPU, it cost {f2(c['ratio_ft_to_sonnet'])} times as much per question as Claude Sonnet 5.5, so it "
            "missed our pre-registered target of one tenth." + lede_cost(d))


def introduction(d):
    fb, fs = d["paired"]["ft-base"]["f1"], d["paired"]["ft-sonnet"]["f1"]
    ok = h4_ok(d)
    harm = ("Fine-tuning did no measurable harm on citations, on unsupported statements or on a separate "
            "question-answering task." if ok else
            "The no-harm check (H4) is still running." if ok is None else
            "Fine-tuning did harm at least one property it was not trained for (Section 3.3).")
    cost = ("The pre-registered cost target was not met. Serving several questions at once, or owning the GPU, lowers "
            "the cost a great deal, in an analysis added after the results." if cost_done(d)
            else "The pre-registered cost target was not met.")
    return (
        "<p>Some organizations want to keep their documents on hardware they control. Open-weight models can run there, "
        "but they are often weaker than the frontier models offered through an API. Fine-tuning on one narrow task may "
        "close the gap.</p>"
        f"<p>We test this on legal evidence selection with three models: Gemma 4 31B {citep('gemma2026')}, the same "
        "model after fine-tuning, and Claude Sonnet 5.5. All three get the same input. We fixed the hypotheses and the "
        f"main metric on {RECORDED['preregistered']}, before any training and before any call to Claude Sonnet 5.5, "
        "and we report the results whatever their direction. The main findings are:</p>"
        + ol([f"Fine-tuning raised F1 by {p2(fb['delta'])} points (95% CI {ci2(fb['interval_95'])}).",
              f"The fine-tuned model scored {p2(fs['delta'])} points above Claude Sonnet 5.5 "
              f"({ci2(fs['interval_95'])}). Claude Sonnet 5.5 found more of each answer but also cited much more text "
              "outside it.",
              harm, cost]))


def method(d):
    sp, sft, t, ck, r = (RECORDED["splits"], RECORDED["sft"], RECORDED["training"], RECORDED["checkpoint"],
                         RECORDED["config"])
    ex = example(d, "ContractNLI")
    sample = f", for example: “{esc(ex['question'])}”" if ex else "."
    splits = table(("Split", "Questions", "Documents", "Use"), [
        ("Train", f"{sp['train']['questions']:,}", f"{sp['train']['documents']:,}", "Build the training data"),
        ("Development", f"{sp['dev']['questions']:,}", f"{sp['dev']['documents']:,}",
         "Fix the settings and choose the checkpoint"),
        ("Test", f"{sp['test']['questions']:,}", f"{sp['test']['documents']:,}", "Final scoring, one run per model"),
    ], text_cols=(3,))
    models = table(("Model", "How it runs", "Decoding"), [
        (LABEL["base"], f"One GPU, llama.cpp {citep('ggml2023')}, 8-bit weights", "Temperature 0, thinking off"),
        (LABEL["ft"] + " (ours)", "As above, with our adapter", "Temperature 0, thinking off"),
        (LABEL["sonnet"], "OpenRouter API", "Provider default (no temperature setting accepted), no reasoning requested"),
    ], text_cols=(1, 2))
    return (
        '<h3 id="task">2.1 Task</h3>'
        f"<p>Each question names one document{sample} Our retrieval system, Legal RAG, finds that document and keeps its "
        f"{r['k']} best passages. The model sees them as numbered sentences. It answers with short statements, each "
        "citing the sentences that support it, or with nothing if the answer is not there. The cited sentences, up to "
        f"{r['evidence_budget']:,} characters, are the model's evidence. All settings were fixed on the development "
        "split before the test runs.</p>"
        '<h3 id="data">2.2 Data</h3>'
        f"<p>The questions come from LegalBench-RAG {citep('pipitone2024')}, which marks each answer as exact character "
        f"spans in the document. It draws on PrivacyQA {citep('ravichander2019')}, ContractNLI {citep('koreeda2021')}, "
        f"MAUD {citep('wang2023')} and CUAD {citep('hendrycks2021')}. The test set is LegalBench-RAG-mini, with "
        f"{sp['test']['questions'] // 4} questions from each dataset ({tref('splits')}). No document is in more than one "
        "split. All PrivacyQA documents are in the test split, so the model never trained on PrivacyQA.</p>"
        + caption("splits", "Data splits.") + splits
        + '<h3 id="models">2.3 Models</h3>'
        f"<p>Claude Sonnet 5.5 received the exact messages sent to the base model ({tref('models')}).</p>"
        + caption("models", "The three models. Retrieval, instruction, output limit and the single retry for an "
                            "invalid answer are the same for all.") + models
        + '<h3 id="training">2.4 Training</h3>'
        "<p>We used only the human labels and Gemma's own answers, never another model's output. The base model "
        "answered each training question. We kept an answer when its cited sentences matched the human answer well "
        f"(precision and recall of at least {sft['plain_threshold']}): {sft['plain']:,} answers, plus "
        f"{sft['plain_empty']:,} that correctly cited nothing. When an answer failed, we showed the model the right "
        "sentence numbers as a hint and kept its new answer only if it cited exactly those sentences. We stored these "
        f"{sft['hinted']:,} answers without the hint, as in STaR {citep('zelikman2022')}. The training set had "
        f"{sft['total']:,} examples.</p>"
        f"<p>LoRA {citep('hu2021')} trains a small add-on to the model, the adapter, and leaves the original weights "
        f"unchanged. We trained a rank-{t['rank']} adapter for {t['epochs']} epochs ({t['steps']} steps, learning rate "
        f"{t['learning_rate']:g}, batch size {t['effective_batch']}) on {t['gpu']} GPU. The base weights were held in "
        f"4-bit form, as in QLoRA {citep('dettmers2023')}. The epoch-2 checkpoint had the higher development F1 "
        f"({ck['dev_f1']['epoch_2']:.4f}, against {ck['dev_f1']['epoch_1']:.4f} after epoch 1 and "
        f"{ck['dev_f1']['base']:.4f} for the base model), so we ran it once on the test set.</p>"
        '<h3 id="metrics">2.5 Metrics</h3>'
        "<p>Precision is the share of the selected characters that fall inside the human answer. Recall is the share of "
        "the human answer that was selected. F1 combines the two. We use the benchmark authors' scorer and give the "
        "four datasets equal weight. All models answer the same questions, so differences are paired. We give them in "
        "points (score × 100). The 95% confidence intervals (CI) come from a bootstrap "
        f"{citep('efron1993')} that resamples whole documents, since questions about one document are related. For H4, "
        "a citation is valid if it points to a real sentence of the document, and a statement is unsupported if "
        f"MiniCheck {citep('tang2024')} scores it below {r['unsupported_threshold']}.</p>"
        '<h3 id="hypotheses">2.6 Hypotheses</h3>'
        f"<p>We fixed four hypotheses on {RECORDED['preregistered']}.</p>"
        + ol(["<b>H1.</b> The fine-tuned model has a higher F1 than the base model (CI above 0).",
              "<b>H2.</b> It is not worse than Claude Sonnet 5.5 by more than 2 points (lower CI bound above −2.0). It "
              "beats Claude Sonnet 5.5 if the lower bound is above 0.",
              "<b>H3.</b> Its cost per question is at most one tenth of Claude Sonnet 5.5's.",
              "<b>H4.</b> Fine-tuning does no harm on (a) citation validity, (b) unsupported statements or (c) the 62 "
              f'questions of our <a href="{DQA}">document question answering study</a>. Each CI must include 0 or favour '
              "the fine-tuned model."]))


def results(d):
    a, p = d["arms"], d["paired"]
    fb = p["ft-base"]
    wo = fb["f1_without_base_invalid"]
    ahead, behind = sources_split(d)
    s, u = s2_state(d), fb["unsupported_share"]
    cuad, cnli = example(d, "CUAD"), example(d, "ContractNLI")
    examples = ""
    if cuad and cnli:
        so = cuad["arms"]["sonnet"]
        extra = [c for c in so["cited"] if not c["reference_characters"]]
        ref = cuad["reference"][0]["excerpt"] if len(cuad["reference"]) == 1 else None
        examples = (
            "<p>Two examples show the pattern. A CUAD question asks for a contract's governing law."
            + (f" The answer is one sentence: “{esc(ref)}”" if ref else "") + " Both Gemma models cited only that "
            f"sentence (F1 {f2(cuad['arms']['ft']['f1'])}). Claude Sonnet 5.5 cited it plus {len(extra)} other sentences "
            f"({sum(c['characters'] for c in extra):,} extra characters), so its precision fell to {f2(so['precision'])} "
            f"(F1 {f2(so['f1'])}). In the ContractNLI question of Section 2.1 the reverse happened. Both Gemma models "
            "cited nothing, although the answer sentence was in their input, and Claude Sonnet 5.5 cited it exactly "
            f"(F1 {f2(cnli['arms']['sonnet']['f1'])}). These are the largest differences in each direction among the "
            f"{d['examples']['rule']['eligible']} CUAD and ContractNLI questions with answers under "
            f"{d['examples']['rule']['max_reference_characters']} characters. They show the kind of difference, not how "
            "often it occurs.</p>")
    if s:
        same = s["ft_correct"] == s["base_correct"]
        s2_text = (f" (c) On the {s['n']} questions of the document question answering study, "
                   + (f"both models answered {s['ft_correct']} correctly" if same else
                      f"the fine-tuned model answered {s['ft_correct']} correctly and the base model {s['base_correct']}")
                   + f" (McNemar test, p = {s['mcnemar_p']:.3f}).")
    else:
        s2_text = " (c) The check on the questions of the document question answering study is pending."
    cit = lambda k: f"{a[k]['citations']['valid']:,} of {a[k]['citations']['checked']:,}"
    return (
        f"<p>{tref('scores')} gives the scores, {tref('hypotheses')} the outcome of each hypothesis and Figure 1 the "
        "paired differences.</p>"
        + scores_table(d) + hypotheses_table(d)
        + '<figure class="figure-card" id="figure-1">' + diff_chart(d)
        + f"<figcaption><b>Figure 1.</b> Paired differences on the {d['questions']:,} test questions. Dots are "
          "estimates and whiskers are 95% CIs. F1, the main metric, is in the accent colour.</figcaption></figure>"
        + '<h3 id="effect">3.1 Effect of fine-tuning</h3>'
        f"<p>The fine-tuned model beat the base model on {fb['questions_better']} questions, lost on "
        f"{fb['questions_worse']} and tied on {fb['questions_tied']}. The base model gave no valid answer on "
        f"{a['base']['invalid_after_retry']} questions, even after a retry; the fine-tuned model always gave one. "
        f"Without those {a['base']['invalid_after_retry']} questions the gain is still {p2(wo['delta'])} points "
        f"({ci2(wo['interval_95'])}). F1 rose on all four datasets ({tref('source')}), including PrivacyQA, which had "
        "no training questions.</p>"
        + source_table(d)
        + '<h3 id="sonnet">3.2 Comparison with Claude Sonnet 5.5</h3>'
        f"<p>Claude Sonnet 5.5 cited {f2(a['sonnet']['mean_cited_sentences'])} sentences per question; the fine-tuned "
        f"model cited {f2(a['ft']['mean_cited_sentences'])}. The extra sentences gave Claude Sonnet 5.5 higher recall "
        f"({f3(a['sonnet']['recall'])} against {f3(a['ft']['recall'])}) but lower precision "
        f"({f3(a['sonnet']['precision'])} against {f3(a['ft']['precision'])}). The metric counts every extra character "
        "against precision. So the fine-tuned model wins by selecting less extra text, not by finding more of the "
        f"answer. Claude Sonnet 5.5 had the higher F1 on {ahead}, and the fine-tuned model on {behind}.</p>"
        + examples
        + '<h3 id="harm">3.3 No harm from fine-tuning (H4)</h3>'
        f"<p>(a) Every citation was valid: {cit('base')} for the base model, {cit('ft')} for the fine-tuned model and "
        f"{cit('sonnet')} for Claude Sonnet 5.5. (b) MiniCheck judged {pct(a['base']['unsupported_share'])} of the base "
        f"model's statements and {pct(a['ft']['unsupported_share'])} of the fine-tuned model's unsupported. Per question, "
        f"over the {u['questions']} questions in which both models made statements, the change was {p2(u['delta'])} "
        f"points ({ci2(u['interval_95'])}).{s2_text}</p>")


def cost(d):
    c = d["cost"]
    pr = RECORDED["pricing"]
    pre = (
        '<h3 id="cost-h3">4.1 Pre-registered measurement (H3)</h3>'
        "<p>Serving one question at a time, the fine-tuned system held the GPU for "
        f"{c['ft_gpu_seconds_per_question']:.1f} seconds per question, covering retrieval, generation and checks. At "
        f"Modal's L40S price (${pr['l40s_sandbox_usd_per_second'] * 3600:.2f} per hour, with 4 CPU cores and 16 GiB of "
        f"memory) this is {usd(c['ft_usd_per_question'])} per question. Claude Sonnet 5.5 cost "
        f"{usd(c['sonnet_usd_per_question'])} per question through the API ({usd(c['sonnet_usd_total'], 2)} in total). "
        f"The ratio is {f2(c['ratio_ft_to_sonnet'])}, above the target of 0.10, so H3 is not supported. The comparison "
        "favours Claude Sonnet 5.5, because it counts our whole system but only the model call of Claude Sonnet 5.5.</p>")
    if not cost_done(d):
        return pre
    ca = d["cost_analysis"]
    th = sorted(ca["throughput"], key=lambda t: t["concurrency"])
    one, top = th[0], th[-1]
    rates = {x["name"]: x for x in ca["rates"]}
    f1s = both([f3(t["f1_subset"]) for t in th if t["f1_subset"] is not None])
    rows = [(esc(rate_label(x["rate"])), f'${rates[x["rate"]]["usd_per_hour"]:.2f}', str(x["concurrency"]),
             f'{x["seconds_per_question"]:.1f}', usd(x["usd"]), f2(x["ratio_to_sonnet"]))
            for x in ca["cost_per_question"]]
    tr = ca["training"]
    train_usd = {x["rate"]: x["usd"] for x in tr["usd_by_rate"]}
    rented_train = next(v for k, v in train_usd.items() if k.startswith("Modal"))
    owned_train = sorted(v for k, v in train_usd.items() if k.startswith("Owned"))
    post = (
        '<h3 id="cost-added">4.2 Analysis added after the results (not pre-registered)</h3>'
        "<p>A GPU server can answer several questions at once. We re-sent the prompts of every fourth test question "
        f"({top['questions']:,} questions) to the fine-tuned server, {either([str(t['concurrency']) for t in th])} at a "
        f"time. At {top['concurrency']} at a time, generation per question took "
        f"{top['generator_seconds_scaled'] / one['generator_seconds_scaled']:.2f} times as long as at one at a time, "
        f"and {top['identical_evidence']:,} of {top['questions']:,} answers cited the same evidence as before. F1 stayed "
        f"the same ({f1s} at {both([str(t['concurrency']) for t in th if t['f1_subset'] is not None])} at a time). "
        f"{tref('cost')} prices this time at three hourly rates. The owned-GPU rates spread the $8,695 card price over "
        "3 years and add 350 W of power at 14.27 cents per kWh. They leave out the host computer, cooling, space and "
        "staff.</p>"
        + caption("cost", "Cost per question of the whole fine-tuned system on one L40S. The ratio is to the API cost "
                          f"of Claude Sonnet 5.5, {usd(ca['sonnet_usd_per_question'])} per question. Retrieval and "
                          "checks keep their one-at-a-time duration, so costs at higher concurrency are upper bounds. "
                          'Rate sources are under <a href="#rate-sources">References</a>.')
        + table(("Rate", "USD per hour", "Requests at once", "Seconds per question", "USD per question", "Ratio"),
                rows, cls="data cost")
        + f"<p>Building the adapter took {tr['gpu_hours']:.1f} GPU-hours, a one-time cost of {usd(rented_train, 2)} on "
          f"the rented GPU or {usd(owned_train[0], 2)} to {usd(owned_train[-1], 2)} on an owned one.</p>")
    return pre + post


def limitations(d):
    a, c = d["arms"], d["cost"]
    ctl = RECORDED["training"]["untrained_adapter_control"]
    return (
        ul(["Each model ran once. The CIs do not cover run-to-run variation.",
            "The instruction was developed with Gemma and given unchanged to Claude Sonnet 5.5. An instruction written "
            "for Claude Sonnet 5.5 might raise its score.",
            "The metric penalizes extra text. A metric that rewards recall more could reverse the comparison with "
            "Claude Sonnet 5.5.",
            "The study covers one task, one benchmark and one fine-tuned model."
            + (" Section 4.2 was not pre-registered and uses a quarter of the test questions." if cost_done(d) else "")])
        + '<h3 id="deviations">5.1 Deviations from the plan</h3>'
        + ul(["Claude Sonnet 5.5 accepts no temperature setting, so it ran at its default instead of temperature 0. Of "
              f"its {d['questions']:,} answers, {a['sonnet']['answers_with_reasoning_tokens']} reported reasoning "
              "tokens, though none were requested.",
              "We load the adapter at run time on the unchanged 8-bit weights instead of merging it into them, so both "
              "Gemma models share one weight file. An untrained adapter reproduced the base model's replies "
              f"({ctl['identical']} of {ctl['checked']} prompts).",
              "The format check of Claude Sonnet 5.5 ran on the first 10 test questions instead of 100 development "
              "questions. Those answers stayed in the test run. The only change after the check was removing the "
              "temperature setting, which the API had rejected.",
              f"The Claude Sonnet 5.5 run cost {usd(c['sonnet_usd_total'], 2)}, not the planned $7, because its "
              "tokenizer produced 1.47 times as many prompt tokens as Gemma's."]))


def conclusion(d):
    text = ("<p>Fine-tuning on a few thousand of its own filtered answers made Gemma 4 31B more precise at legal "
            "evidence selection, enough to score above Claude Sonnet 5.5 on this benchmark. It did so by selecting less "
            "extra text. Served one question at a time on a rented GPU, it was not ten times cheaper than the API.")
    if cost_done(d):
        text += (" With batching or an owned GPU it costs a small fraction of the API price, but that analysis came "
                 "after the results.")
    return text + "</p>"


def code_and_data(d):
    r = RECORDED["config"]
    return (
        "<p>Aggregate results are in <a href=\"data/s8-results.json\">data/s8-results.json</a>. Per-question outputs "
        "and the test answers are not released. The code is in <code>products/legal-rag/</code> of the project "
        "repository, with training in <code>posttrain/train.py</code>, scoring in <code>posttrain/s8_report.py</code> "
        "and cost in <code>posttrain/s8_cost.py</code>. This page is built by <code>site/s8_report.py</code>. The "
        f"adapter's SHA-256 begins <code>{r['adapter_sha256_prefix']}</code>. The examples quote CUAD and ContractNLI "
        f"(CC BY 4.0). Data generated {esc(d['generated'])}.</p>")


def references_html(d) -> str:
    items = sorted(REFS.items(), key=lambda kv: kv[1][0].lower())
    out = ('<ul class="bib">' + "".join(
        f'<li id="ref-{k}">{entry} <a href="{url}">{esc(url.split("//", 1)[1])}</a></li>' for k, (_, _, entry, url) in items)
        + "</ul>")
    rates = [x for x in (d.get("cost_analysis") or {}).get("rates", []) if x["source"]] if cost_done(d) else []
    if rates:
        out += ('<h3 id="rate-sources">Sources of the hourly rates (Section 4.2)</h3><ul class="bib">' + "".join(
            f'<li>{esc(x["name"])}: {esc(x["basis"])}. <a href="{esc(x["source"])}">{esc(x["source"].split("//", 1)[1])}</a></li>'
            for x in rates) + "</ul>")
    return out


CSS = """
.paper{width:min(760px,calc(100% - 64px));margin:0 auto;padding-block:56px 72px}
.paper .kicker{margin-bottom:10px}
.paper h1{max-width:none}
.paper .byline{margin-top:12px;color:var(--muted);font-size:var(--fs-small)}
.paper .links-row{margin-top:14px}
.paper .abstract{margin-top:32px;padding:20px 24px;background:var(--surface);border:1px solid var(--line);border-radius:var(--radius)}
.paper .abstract h2{font:600 var(--fs-label)/1.5 var(--sans);text-transform:uppercase;letter-spacing:.1em;color:var(--wine);margin-bottom:8px}
.paper section{margin-top:48px}
.paper h2{margin-bottom:14px}
.paper h3{margin:28px 0 8px}
.paper p+p{margin-top:12px}
.paper .points{padding-left:22px;margin:12px 0;color:var(--ink)}
.paper .points li+li{margin-top:6px}
.paper .caption{margin-top:22px;color:var(--ink)}
.paper .caption b{font-weight:600}
.paper .table-wrap{margin:6px 0 18px}
table.data .thsub{font-weight:400;color:var(--muted);white-space:nowrap}
table.data td{overflow-wrap:break-word}
.paper code{font-size:.88em;overflow-wrap:anywhere}
.paper .figure-card{margin:22px 0 18px}
.paper .figure-card figcaption{color:var(--ink)}
/* Figure 1: dots and whiskers */
.dw-axis,.dw-row{display:grid;grid-template-columns:96px minmax(0,1fr) 52px;gap:10px;align-items:center}
.dw-grp{margin-top:14px}.dw-grp:first-child{margin-top:0}
.glabel{font-size:.92rem;font-weight:600;margin-bottom:2px}
.dw-row{font-size:.88rem;height:24px}
.figure-card svg.dw-track{display:block;width:100%;height:22px;overflow:visible}
.dw-track .g{stroke:var(--line);stroke-width:1}
.dw-track .z{stroke:var(--ink);stroke-width:1.5}
.dw-track .w{stroke:var(--muted);stroke-width:2}
.dw-track .d{fill:var(--muted);stroke:var(--surface);stroke-width:2}
.dw-row.f1 .w{stroke:var(--wine)}.dw-row.f1 .d{fill:var(--wine)}.dw-row.f1 .rname{font-weight:600}
.val{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
.dw-axis{margin-top:8px;font-size:.75rem;color:var(--muted);height:16px}
.ticks{position:relative;height:16px}.ticks span{position:absolute;top:0;transform:translateX(-50%);font-variant-numeric:tabular-nums}
.dw-xlabel{font-size:.8rem;color:var(--muted);margin:6px 0 0 106px}
.bib{list-style:none;padding:0;margin:8px 0}
.bib li{padding-left:1.6em;text-indent:-1.6em;margin:0 0 8px;overflow-wrap:anywhere;font-size:var(--fs-small)}
@media (max-width:720px){
.paper{width:calc(100% - 32px);padding-block:40px 56px}
table.data .thsub{display:block}
.paper table.data{font-size:14px}
table.cost tbody th{min-width:9.5em}
table.data th,table.data td{padding-right:8px}
.paper .abstract{padding:16px}
.dw-axis,.dw-row{grid-template-columns:72px minmax(0,1fr) 42px;gap:8px}.dw-xlabel{margin-left:0}
}
@media (max-width:520px){.ticks span.minor{display:none}}
"""


def render(d):
    check_prose(d)
    number_tables(d)
    sections = [("introduction", "1 Introduction", introduction(d)), ("method", "2 Method", method(d)),
                ("results", "3 Results", results(d)), ("serving-cost", "4 Cost", cost(d)),
                ("limitations", "5 Limitations", limitations(d)), ("conclusion", "6 Conclusion", conclusion(d)),
                ("code", "Code and data", code_and_data(d)), ("references", "References", references_html(d))]
    body = f"""
<main id="content"><article class="paper">
<header>
  <p class="kicker">Research report</p>
  <h1>Fine-Tuning an Open-Weight Model for Legal Evidence Selection</h1>
  <p class="byline">Local AI Lab · Hypotheses fixed {RECORDED['preregistered']} · Data generated {esc(d['generated'])}</p>
  <div class="links-row"><a class="text-link" href="data/s8-results.json">Data <span aria-hidden="true">→</span></a><a class="text-link" href="../products/legal-rag.html">Legal RAG <span aria-hidden="true">→</span></a><a class="text-link" href="index.html#fine-tuning-evidence-selection">All studies <span aria-hidden="true">→</span></a></div>
</header>
<section class="abstract" aria-labelledby="abstract-h"><h2 id="abstract-h">Abstract</h2><p>{abstract(d)}</p></section>
""" + "".join(f'<section id="{i}" aria-labelledby="{i}-h"><h2 id="{i}-h">{t}</h2>{b}</section>\n'
              for i, t, b in sections) + f"""</article></main>
{footer('../')}"""
    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Fine-Tuning for Legal Evidence Selection · Local AI Lab</title>\n"
            "<meta name=\"description\" content=\"A pre-registered comparison of Gemma 4 31B, the same model with a LoRA "
            "adapter trained on its own answers, and Claude Sonnet 5.5 on legal evidence selection (776 LegalBench-RAG-mini "
            "questions, identical retrieval and instruction): character-level F1, paired bootstrap intervals and cost per "
            "question.\">\n"
            f"<link rel=\"stylesheet\" href=\"../lab.css\">{stylesheet('../')}\n<style>{CSS}</style>\n</head>\n"
            f"<body id=\"top\"><a class=\"skip\" href=\"#content\">Skip to content</a>{navigation('../', 'research')}{body}\n"
            "</body>\n</html>\n")
    return page


def verify(page):
    names = {n for n in (Path.home().name, getpass.getuser()) if len(n) >= 4}
    leaks = USER_PATH.findall(page) + [n for n in names if re.search(re.escape(n), page, re.I)]
    if leaks:
        raise SystemExit(f"refusing to write: user paths or names in the page: {sorted(set(leaks))[:5]}")
    if re.search(r"\bStudy S\d", page):
        raise SystemExit("the page names a study by its internal number")


def build(d, out):
    page = render(d)
    verify(page)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    if out == OUT:
        OLD.write_text(moved_page(OUT.name, "Fine-Tuning for Legal Evidence Selection"), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB; S2 check {d['s2_check']['status']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-refresh", action="store_true", help="build from the public data file only")
    ap.add_argument("--check", action="store_true",
                    help="check that the built page is what the public data file gives (prose checks, leaks)")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--s2", type=Path, default=S2_RESULTS)
    ap.add_argument("--corpus", type=Path, default=CORPUS, help="LegalBench-RAG archive (official.zip)")
    ap.add_argument("--cost", type=Path, default=COST_ANALYSIS, help="serving-cost analysis (not pre-registered)")
    ap.add_argument("--public", type=Path, default=PUBLIC, help="public data file to write and read")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.check:
        data = json.loads(args.public.read_text(encoding="utf-8"))
        page = render(data)
        verify(page)
        if page != args.out.read_text(encoding="utf-8"):
            raise SystemExit(f"{args.out.name} differs from the page built from {args.public.name}")
        print(f"{args.out.name}: prose checks pass; page matches the public data file; no leaks")
    else:
        data = json.loads(args.public.read_text(encoding="utf-8")) if args.no_refresh else refresh(args)
        build(data, args.out)
