"""Build the results page for Study S3: the legal harness benchmark (Agent Studio compared with mini-swe-agent
on LegalBench-RAG-mini).

    python3 site/legal_benchmark.py [--data PATH] [--out PATH]

Reads the compact file written by the benchmark's build_legal_demo.py (default:
products/agent-studio/benchmark/legal_benchmark.json) and writes docs/products/legal-benchmark.html in the shared
site style (docs/lab.css, docs/lab-nav.css). The page puts the summary first: masthead, three headline results with
their caveats, one figure, the two harnesses side by side, and the trajectory replays. The full method and results
follow in closed sections: setup, metrics and statistics, results per model with the BM25 baseline and the paired
differences, analysis, limitations, a per-question explorer, reproducibility and references.

Every sentence that states a result is computed from the data file, and the page works for any number of models.
Models marked pending in the data are shown as pending.
"""
from __future__ import annotations

import argparse
import getpass
import html
import json
import re
from pathlib import Path

from lab_navigation import footer, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
CODE_URL = "https://github.com/shivamkalakaar/local-ai-lab-agents/tree/main/products/agent-studio/benchmark"
SITE_REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"
DATA = ROOT / "products" / "agent-studio" / "benchmark" / "legal_benchmark.json"
OUT = ROOT / "docs" / "products" / "legal-benchmark.html"
PAPER = "https://arxiv.org/abs/2408.10343"
UPSTREAM = "https://github.com/zeroentropy-ai/legalbenchrag"
TITLE = "Effect of the Agent Harness on Legal Evidence Retrieval with Open-Weight Models"
# Every mention of a harness links to its page or repository.
LINKS = {"ours": "../research/agent-studio.html", "mini": "https://github.com/SWE-agent/mini-swe-agent"}
# Repeated shards. Gemma, 2026-12-08: the first job for shard 8 ran out of memory. Nemotron 3.5 Lightning, 2026-12-10:
# job 2116749 (shard 1) started at 11:13 before its call tag was set and was requeued at 11:17; its partial folder
# (no results) is not used.
SHARD_NOTES = {
    "google/gemma-4-31b-it": ("For Gemma 4 31B, the first attempt at shard 8 stopped when the job ran out of memory; we "
                              "repeated that shard with the same settings and more memory and used only the repeated attempt."),
    "nvidia/nemotron-3.5-lightning": ("For Nemotron 3.5 Lightning 30B-A3B, the first attempt at shard 1 started before the "
                                      "call tag of Agent Studio was set for this model. We stopped it after about four and a half "
                                      "minutes, set aside its partial output and repeated the shard with the final settings."),
}
# Models added in Study S6 (2026-12-10 and 11), under the same protocol as the first three.
S6_MODELS = {"nvidia/nemotron-3.5-lightning", "qwen/qwen4-35b-a3b", "qwen/qwen3.8-27b", "google/gemma-4-26b-a4b-it",
             "nvidia/nemotron-3.5-super-vl"}
# llama.cpp build per model. The S6 serving labels name the build; for the first three models it is the
# system_fingerprint that the job logs recorded.
BUILD_FROM_LOGS = {"google/gemma-4-31b-it": "b12949", "mistralai/mistral-small-2603": "b12949", "openai/gpt-oss-120b": "b12949"}
USER_PATH = re.compile(r"(?<![\w.-])/(?:Users|home/users|scratch/users)/[A-Za-z0-9._-]+")

# Each entry was checked against arXiv, the publisher, or the repository before it was added.
# key: (authors as cited in the text, year, full entry in HTML, link)
REFS = {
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
    "koreeda2021": ("Koreeda and Manning", "2021",
                    "Yuta Koreeda and Christopher D. Manning. 2021. ContractNLI: A Dataset for Document-level Natural Language "
                    "Inference for Contracts. In <i>Findings of the Association for Computational Linguistics: EMNLP 2021</i>. "
                    "arXiv:2110.01799.", "https://arxiv.org/abs/2110.01799"),
    "mistral2026": ("Mistral AI", "2026", "Mistral AI. 2026. Mistral-Small-4-119B-2603. Model card, Hugging Face.",
                    "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603"),
    "nvidia2026a": ("NVIDIA", "2026a", "NVIDIA. 2026a. NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16. Model card, Hugging Face.",
                    "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    "nvidia2026b": ("NVIDIA", "2026b", "NVIDIA. 2026b. NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16. Model card, Hugging Face.",
                    "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"),
    "openai2025": ("OpenAI", "2025", "OpenAI. 2025. gpt-oss-120b &amp; gpt-oss-20b Model Card. arXiv:2508.10925.",
                   "https://arxiv.org/abs/2508.10925"),
    "qwen2026a": ("Qwen Team", "2026a", "Qwen Team. 2026a. Qwen4-35B-A3B. Model card, Hugging Face.",
                  "https://huggingface.co/Qwen/Qwen4-35B-A3B"),
    "qwen2026b": ("Qwen Team", "2026b", "Qwen Team. 2026b. Qwen3.8-27B. Model card, Hugging Face.",
                  "https://huggingface.co/Qwen/Qwen3.8-27B"),
    "pipitone2024": ("Pipitone and Houir Alami", "2024",
                     "Nicholas Pipitone and Ghita Houir Alami. 2024. LegalBench-RAG: A Benchmark for Retrieval-Augmented "
                     "Generation in the Legal Domain. arXiv:2408.10343.", PAPER),
    "ravichander2019": ("Ravichander et al.", "2019",
                        "Abhilasha Ravichander, Alan W Black, Shomir Wilson, Thomas Norton, and Norman Sadeh. 2019. Question "
                        "Answering for Privacy Policies: Combining Computational and Legal Perspectives. In <i>EMNLP 2019</i>. "
                        "arXiv:1911.00841.", "https://arxiv.org/abs/1911.00841"),
    "robertson2009": ("Robertson and Zaragoza", "2009",
                      "Stephen Robertson and Hugo Zaragoza. 2009. The Probabilistic Relevance Framework: BM25 and Beyond. "
                      "<i>Foundations and Trends in Information Retrieval</i>, 3(4):333-389.",
                      "https://doi.org/10.1561/1500000019"),
    "minisweagent2026": ("SWE-agent team", "2026",
                         "SWE-agent team. 2026. mini-swe-agent, version 2.4.6. GitHub repository, MIT license.",
                         "https://github.com/SWE-agent/mini-swe-agent"),
    "wang2023": ("Wang et al.", "2023",
                 "Steven H. Wang, Antoine Scardigli, Leonard Tang, Wei Chen, Dimitry Levkin, Anya Chen, Spencer Ball, Thomas "
                 "Woodside, Oliver Zhang, and Dan Hendrycks. 2023. MAUD: An Expert-Annotated Legal NLP Dataset for Merger "
                 "Agreement Understanding. In <i>EMNLP 2023</i>. arXiv:2301.00876.", "https://arxiv.org/abs/2301.00876"),
    "yang2024": ("Yang et al.", "2024",
                 "John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir "
                 "Press. 2024. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. In <i>Advances in "
                 "Neural Information Processing Systems 37 (NeurIPS 2024)</i>. arXiv:2405.15793.",
                 "https://arxiv.org/abs/2405.15793"),
}
DATASET_REF = {"PrivacyQA": "ravichander2019", "ContractNLI": "koreeda2021", "MAUD": "wang2023", "CUAD": "hendrycks2021"}
MODEL_REF = {"google/gemma-4-31b-it": "gemma2026", "mistralai/mistral-small-2603": "mistral2026",
             "openai/gpt-oss-120b": "openai2025", "nvidia/nemotron-3.5-lightning": "nvidia2026a",
             "qwen/qwen4-35b-a3b": "qwen2026a", "qwen/qwen3.8-27b": "qwen2026b", "google/gemma-4-26b-a4b-it": "gemma2026",
             "nvidia/nemotron-3.5-super-vl": "nvidia2026b"}
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
DONE_STATUS = {"done", "Submitted"}
LIMIT_STATUS = {"max_turns", "LimitsExceeded"}
SHORT: dict = {}  # harness key -> short name, filled by build()


def esc(x) -> str:
    return html.escape(str(x))


def pc(x, digits=1) -> str:
    return "–" if x is None else f"{x * 100:.{digits}f}%"


def pp(x) -> str:
    """A difference in percentage points, with a true minus sign."""
    return "–" if x is None else f"{x * 100:+.1f}".replace("-", "−")


def num(x, digits=1) -> str:
    if x is None:
        return "–"
    x = float(x)
    return f"{int(x):,}" if x.is_integer() else f"{x:,.{digits}f}"


def plural(n, word, many=None) -> str:
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def nword(n) -> str:
    return NUM_WORDS.get(n, f"{n:,}")


def share(n, d) -> str:
    return f"{100 * n / d:.1f}%" if d else "–"


def meta_line(m) -> str:
    parts = [m.get("maker") or "", m.get("size") or ""]
    return " · ".join(p for p in parts if p and p not in m["label"])


def citep(*keys) -> str:
    """Parenthetical citation: (Author, Year)."""
    return "(" + "; ".join(f'<a href="#ref-{k}">{REFS[k][0]}, {REFS[k][1]}</a>' for k in keys) + ")"


def citet(key) -> str:
    """Narrative citation: Author (Year)."""
    return f'<a href="#ref-{key}">{REFS[key][0]} ({REFS[key][1]})</a>'


def words(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def hl(key) -> str:
    """A harness name as a link (a.name)."""
    text, url = SHORT.get(key, key), LINKS.get(key)
    return f'<a class="name" href="{esc(url)}">{esc(text)}</a>' if url else esc(text)


def hfull(h) -> str:
    """The full harness name (e.g. "mini-swe-agent v2.4.6"), with the short name as the link."""
    name, short = esc(h["name"]), esc(h["short"])
    return name.replace(short, hl(h["key"]), 1) if short in name else f'{hl(h["key"])} ({name})'


def ul(items, cls="points") -> str:
    items = [i for i in items if i]
    return f'<ul class="{cls}">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>" if items else ""


def sw(c) -> str:
    return f'<span class="sw {c}" aria-hidden="true"></span>'


def build_of(m):
    found = re.search(r"llama\.cpp (b\d+)", str(m.get("served_by") or ""))
    return found.group(1) if found else BUILD_FROM_LOGS.get(m.get("model"))


def builds_text(ms) -> str:
    """'build b12949 for A, B and C, and build b13146 for D and E' (one entry per build, in model order)."""
    groups = {}
    for m in ms:
        if build_of(m):
            groups.setdefault(build_of(m), []).append(m["label"])
    if len(groups) == 1:
        return f"build {next(iter(groups))}"
    return ", and ".join(f"build {b} for {esc(words(v))}" for b, v in groups.items())


# ------------------------------------------------------------------ statistics read from the data

def pair_stats(data) -> list:
    """Finished models where both harnesses were scored: (model, ours, mini, paired differences by metric)."""
    out = []
    for m in data["models"]:
        hs = m.get("harnesses") or {}
        if m["status"] == "pending" or "ours" not in hs or "mini" not in hs:
            continue
        o, i = hs["ours"], hs["mini"]
        if None in (o["precision"], o["recall"], i["precision"], i["recall"]):
            continue
        ds = {d["metric"]: d for d in m.get("diffs", []) if d["a"] == "ours" and d["b"] == "mini" and d["lo"] is not None}
        out.append((m, o, i, ds))
    return out


def cost_split(ps):
    """Models where ours used both fewer output tokens and less time than mini, and models where it used more of both."""
    def both_less(o, i):
        return (o["work"]["seconds"] is not None and i["work"]["seconds"] is not None
                and o["work"]["output_tokens"] < i["work"]["output_tokens"] and o["work"]["seconds"] < i["work"]["seconds"])
    def both_more(o, i):
        return (o["work"]["seconds"] is not None and i["work"]["seconds"] is not None
                and o["work"]["output_tokens"] > i["work"]["output_tokens"] and o["work"]["seconds"] > i["work"]["seconds"])
    return [m for m, o, i, _ in ps if both_less(o, i)], [m for m, o, i, _ in ps if both_more(o, i)]


def unplaced_shares(hs) -> dict:
    return {k: hs[k]["work"]["unplaced"] / hs[k]["work"]["quotes_total"] for k in ("ours", "mini")
            if k in hs and hs[k]["work"].get("quotes_total")}


def unplaced_cases(ps) -> list:
    """Configurations whose quotes often could not be found in the documents (30% or more, and at least twice the
    other harness's share with the same model), largest share first."""
    out = []
    for m, o, i, _ in ps:
        sh = unplaced_shares(m["harnesses"])
        for k, other in (("ours", "mini"), ("mini", "ours")):
            if k in sh and other in sh and sh[k] >= 0.3 and sh[k] >= 2 * sh[other]:
                out.append((sh[k], m, k, other, sh[other]))
    return sorted(out, key=lambda x: -x[0])


def source_mean(perq, harness, zero=frozenset()):
    """Precision and recall averaged per source, then over sources (as the scorer does), with some questions set to zero."""
    by = {}
    for q, v in perq.items():
        if not v.get(harness):
            continue
        p, r = (0.0, 0.0) if q in zero else (v[harness][0] or 0.0, v[harness][1] or 0.0)
        s = by.setdefault(q.split("/")[0], [[], []])
        s[0].append(p)
        s[1].append(r)
    return tuple(sum(sum(s[i]) / len(s[i]) for s in by.values()) / len(by) for i in (0, 1))


def step_limit_answers(data) -> bool:
    """Whether mini-swe-agent left a scored answer file on any question where it reached its step limit."""
    return any(v.get("mini") and v["mini"][4] == "LimitsExceeded" and v["mini"][3]
               for m in data["models"] if m["status"] != "pending" for v in (m.get("perq") or {}).values())


def bm25_near(data) -> list:
    """Configurations within 1 pp of the BM25 baseline (or below it): (model label, harness, metric, value)."""
    base = data.get("baseline")
    if not base:
        return []
    scored = [(m["label"], k, s) for m in data["models"] if m["status"] != "pending" for k, s in (m.get("harnesses") or {}).items()
              if k in ("ours", "mini") and s["precision"] is not None and s["recall"] is not None]
    return [(label, k, metric, s[metric]) for label, k, s in scored for metric in ("recall", "precision")
            if s[metric] - base[metric] < 0.01]


def early_quotes(ps) -> list:
    """Agent Studio questions with quotes written in the same message as a tool call, most first."""
    return sorted(((m, o["work"]["quote_before_result"], o["work"]["ran"], o["work"]) for m, o, _, _ in ps
                   if (o["work"].get("quote_before_result") or {}).get("sessions")), key=lambda x: -x[1]["sessions"])


# ------------------------------------------------------------------ summary

def lede(data) -> str:
    total, ps = data["questions_total"], pair_stats(data)
    s = (f"We compared two agent harnesses, the software that connects a language model to its tools, on the {total:,} "
         "questions of LegalBench-RAG-mini, with the model, documents and scorer held fixed.")
    n = len(ps)
    mini = sum(all(i[k] > o[k] for k in ("precision", "recall")) for _, o, i, _ in ps)
    ours = sum(all(o[k] > i[k] for k in ("precision", "recall")) for _, o, i, _ in ps)
    if n and mini == n:
        who = f"with all {nword(n)} self-hosted models" if n > 1 else f"with {esc(ps[0][0]['label'])}"
        s += f" {hl('mini')} obtained higher precision and recall than {hl('ours')}, our harness, {who}."
    elif n and ours == n:
        who = f"with all {nword(n)} self-hosted models" if n > 1 else f"with {esc(ps[0][0]['label'])}"
        s += f" {hl('ours')}, our harness, obtained higher precision and recall than {hl('mini')} {who}."
    elif n:
        s += (f" {hl('mini')} obtained higher precision and recall with {nword(mini)} of the {nword(n)} self-hosted models, "
              f"and {hl('ours')}, our harness, with {nword(ours)}.")
    pending = [m["label"] for m in data["models"] if m["status"] == "pending"]
    if pending:
        s += f" Results for {esc(words(pending))} are pending."
    return s


def tile(value, label, text, caveat) -> str:
    return (f'<article><p class="num">{value}<span>{label}</span></p><p>{text}</p>'
            f'<p class="caveat">{caveat}</p></article>')


def headline(data) -> str:
    """Three headline results, each with the caveat that bounds it. Computed from the data for any number of models."""
    ps, total = pair_stats(data), data["questions_total"]
    if not ps:
        return '<p class="results-note">Headline results will be added when both harnesses have been scored with one model.</p>'
    n, out = len(ps), []
    A, B = hl("ours"), hl("mini")

    # 1. on how many models each harness scored higher on both metrics, with the paired intervals
    mini = [m for m, o, i, _ in ps if all(i[k] > o[k] for k in ("precision", "recall"))]
    ours = [m for m, o, i, _ in ps if all(o[k] > i[k] for k in ("precision", "recall"))]
    if len(mini) == n:
        t = f"{B} obtained higher precision and recall than {A} with {'every model' if n > 1 else esc(ps[0][0]['label'])}."
    else:
        t = (f"{B} obtained higher precision and recall than {A} with {nword(len(mini))} of {nword(n)} models"
             + (f"; {A} was higher on both with {nword(len(ours))}." if ours else "."))
    cis = [d for *_, ds in ps for d in ds.values()]
    below, above = sum(d["hi"] < 0 for d in cis), sum(d["lo"] > 0 for d in cis)
    if cis and below == len(cis):
        c = f"All {nword(len(cis))} paired 95% CIs exclude zero. Each configuration ran once."
    else:
        c = (f"{nword(below).capitalize()} of {nword(len(cis))} paired 95% CIs exclude zero in favor of {B}"
             + (f" and {nword(above)} in favor of {A}" if above else "") + ". Each configuration ran once.")
    out.append(tile(f"{len(mini)} of {n}", "models", t, c))

    # 2. the recall difference: the model closest to (or furthest ahead for) Agent Studio, and the opposite end
    rec = [(m, ds["recall"]) for m, _, _, ds in ps if "recall" in ds]
    if rec:
        (bm, bd), (wm, wd) = max(rec, key=lambda x: x[1]["diff"]), min(rec, key=lambda x: x[1]["diff"])
        where = "the smallest gap" if bd["diff"] < 0 else f"the largest lead for {A}"
        t = (f"Recall of {A} minus {B} with {esc(bm['label'])}, {where} (95% CI {pp(bd['lo'])} to {pp(bd['hi'])}).")
        if len(rec) > 1:
            end = "The largest gap" if wd["diff"] < 0 else "The smallest difference"
            c = f"{end}: {pp(wd['diff'])} pp with {esc(wm['label'])} (95% CI {pp(wd['lo'])} to {pp(wd['hi'])})."
        else:
            c = "One model; the interval covers the choice of questions and documents, not repeated runs."
        out.append(tile(f"{pp(bd['diff'])} pp", f"recall difference, {esc(bm['label'])}", t, c))

    # 3. unplaced quotes, the clearest failure mode; otherwise the cost per question
    cases = unplaced_cases(ps)
    if cases:
        s, m, k, other, so = cases[0]
        w, wo = m["harnesses"][k]["work"], m["harnesses"][other]["work"]
        t = (f"With {esc(m['label'])}, {w['unplaced']:,} of the {w['quotes_total']:,} quotes from {hl(k)} could not be "
             f"located in the documents, against {wo['unplaced']:,} of {wo['quotes_total']:,} ({so:.0%}) for {hl(other)}.")
        rest = [(x, unplaced_shares(x["harnesses"]).get(k)) for x, *_ in ps if x is not m]
        rest = [(x, v) for x, v in rest if v is not None]
        if rest and len(rest) <= 3:
            c = f"{hl(k)} with the other models: " + words(f"{v * 100:.1f}% ({esc(x['label'])})" for x, v in rest) + "."
        elif rest:
            top = max(rest, key=lambda r: r[1])
            c = f"{hl(k)} with the other {nword(len(rest))} models: at most {top[1] * 100:.1f}% ({esc(top[0]['label'])})."
        else:
            c = "Measured with one model."
        out.append(tile(f"{s:.0%}", f"unplaced quotes, {esc(m['label'])}", t, c))
    else:
        cheaper = [m for m, o, i, _ in ps if o["work"]["output_tokens"] < i["work"]["output_tokens"]]
        t = f"{A} used fewer output tokens per question than {B} with {nword(len(cheaper))} of {nword(n)} models."
        c = 'Output tokens per question are in <a href="#behavior">Behavior and cost</a>; wall-clock times depend on server load.'
        out.append(tile(f"{len(cheaper)} of {n}", "models, fewer output tokens", t, c))
    return '<div class="results-grid">' + "".join(out) + "</div>"


def figure_points(data) -> str:
    """Two or three one-sentence observations under Figure 1, each included only when its condition holds."""
    ps, base, total = pair_stats(data), data.get("baseline"), data["questions_total"]
    if not ps:
        return ""
    A, B = hl("ours"), hl("mini")
    items = []
    near = bm25_near(data)
    if base and not near:
        items.append(f"Both harnesses exceeded the BM25 baseline (recall {pc(base['recall'])}, precision "
                     f"{pc(base['precision'])}) by at least 1 pp on both metrics with every model.")
    elif base:
        how = words(f"{hl(k)} with {esc(label)}, which {'matched' if v > base[metric] - 0.01 else 'fell below'} it on "
                    f"{metric} ({pc(v)} vs. {pc(base[metric])})" for label, k, metric, v in near)
        items.append(f"Every configuration exceeded the BM25 baseline (recall {pc(base['recall'])}, precision "
                     f"{pc(base['precision'])}) by at least 1 pp, except {how}.")
    qbs = early_quotes(ps)
    if qbs and qbs[0][1]["sessions"] >= 0.1 * qbs[0][2]:
        m, q, ran, w = qbs[0]
        tail = (", consistent with its share of unplaced quotes" if w.get("quotes_total") and w["unplaced"] / w["quotes_total"] >= 0.3
                else "")
        items.append(f"With {esc(m['label'])}, {A} wrote quotes before seeing the result of a tool call in "
                     f"{q['sessions']:,} of {ran:,} questions{tail}.")
    tok = all(o["work"]["output_tokens"] < i["work"]["output_tokens"] for _, o, i, _ in ps)
    sec = all(o["work"]["seconds"] is not None and i["work"]["seconds"] is not None
              and o["work"]["seconds"] < i["work"]["seconds"] for _, o, i, _ in ps)
    if tok or sec:
        what = "fewer output tokens and less wall-clock time" if tok and sec else ("fewer output tokens" if tok else "less wall-clock time")
        scope = "every model" if len(ps) > 1 else esc(ps[0][0]["label"])
        items.append(f"{A} used {what} per question with {scope}, so the higher scores of {B} came at a higher cost per question.")
    else:
        less, more = cost_split(ps)
        if less:
            items.append(f"{A} used fewer output tokens and less wall-clock time per question with {nword(len(less))} of the "
                         f"{nword(len(ps))} models" + (f", and more of both with {esc(words(m['label'] for m in more))}" if more else "")
                         + ".")
    return ul(items)


def compare_cards(data) -> str:
    ms = [m for m in data["models"] if m["status"] != "pending"]
    lim = (ms[0].get("limits") or {}) if ms else {}
    step = (lim.get("step_limit") or {}).get("default", 20)
    ours = ul([
        "Developed by us for Assignment 1 of Stanford CS329Z (Engineering AI Agents), with its own control loop and tool-call format.",
        "Three tools: BM25 keyword search over the documents, a document reader by line number, and a sandboxed terminal.",
        "Repairs malformed tool calls and checks the answer before returning it.",
        "Returns its quotes in its final message.",
    ])
    mini = ul([
        "Version 2.4.6 of a minimal agent from the SWE-agent project, run with its unmodified default configuration.",
        "One tool, a bash shell, used to search the documents with commands such as <code>grep</code> and <code>sed</code>.",
        "Keeps the full conversation history and sends a format reminder after a reply with no valid tool call.",
        "Writes its quotes to <code>answer.txt</code>, then submits.",
    ])
    return (f'<div class="compare"><article><p class="kicker">Our harness</p><h3>{hl("ours")}</h3>{ours}</article>'
            f'<article class="alt"><p class="kicker">Comparison harness</p><h3>{hl("mini")}</h3>{mini}</article></div>'
            f'<p class="fixed">Held fixed for both: the model and its weights, the decoding settings, the question text, '
            f'the {data["documents"]} documents, a {data["budget"]:,}-character answer budget, {step} model calls per question '
            f'and the scorer. <a class="text-link" href="#conditions">All controlled conditions <span aria-hidden="true">→</span></a></p>')


# ------------------------------------------------------------------ figure

def nice_max(v) -> float:
    for top in (0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        if v <= top:
            return top
    return 1.0


def chart(data, metric, cls, scale) -> str:
    """Horizontal bars in HTML (they reflow on phones): one group per model, one labeled row per harness, BM25 as a
    dashed line. No hover effects: every name in the chart is a link."""
    base = data.get("baseline")
    ticks = [scale * i / 4 for i in range(5)]
    grid = ",".join(f"linear-gradient(var(--line),var(--line)) {100 * t / scale:.2f}% 0/1px 100% no-repeat" for t in ticks)
    axis = ('<div class="axis" aria-hidden="true"><span></span><div class="ticks">'
            + "".join(f'<span style="left:{100 * t / scale:.2f}%">{t * 100:.0f}%</span>' for t in ticks) + "</div><span></span></div>")
    ref = f'<span class="bref" style="left:{100 * base[metric] / scale:.2f}%"></span>' if base else ""
    groups = []
    for m in data["models"]:
        meta = meta_line(m)
        label = f'<p class="glabel"><b>{esc(m["label"])}</b>{f"<span>{esc(meta)}</span>" if meta else ""}</p>'
        if m["status"] == "pending":
            groups.append(f'<div class="grp">{label}<p class="note">Run pending</p></div>')
            continue
        rows = []
        for h in data["harnesses"]:
            s = m["harnesses"].get(h["key"])
            if not s:
                continue
            v = s.get(metric)
            name = f'<span class="rname">{hl(h["key"])}</span>'
            if v is None:
                rows.append(f'<div class="brow {cls[h["key"]]}">{name}<span class="track"></span><span class="val">–</span></div>')
                continue
            rows.append(f'<div class="brow {cls[h["key"]]}">{name}<span class="track" style="background:{grid}">'
                        f'<span class="bar" style="width:{max(0.6, 100 * v / scale):.2f}%"></span>{ref}</span>'
                        f'<span class="val">{pc(v)}</span></div>')
        groups.append(f'<div class="grp">{label}{"".join(rows)}</div>')
    return f'<div class="bars" role="group" aria-label="{metric.title()} by model and harness">{axis}{"".join(groups)}</div>'


# ------------------------------------------------------------------ report: tables

def table(head, rows, cls="data") -> str:
    return f'<div class="table-wrap"><table class="{cls}"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def caption(n, text, ident=None) -> str:
    return f'<p class="caption" id="{ident or f"table-{n}"}"><b>Table {n}.</b> {text}</p>'


def source_cells(by_source, sources) -> str:
    return "".join(f'<td class="n">{pc(((by_source or {}).get(s["key"]) or {}).get("precision"))} / '
                   f'{pc(((by_source or {}).get(s["key"]) or {}).get("recall"))}</td>' for s in sources)


def results_table(data, m, cls) -> str:
    sources, total = data["sources"], data["questions_total"]
    if m["status"] == "pending":  # a plain note: a table with no rows would scroll sideways on phones
        return '<p class="note">Run in progress. Results will be added when it completes.</p>'
    head = ("<tr><th>Harness</th><th class='n'>Precision</th><th class='n'>Recall</th><th class='n'>Answered</th>"
            + "".join(f"<th class='n wrap'>{esc(s['name'])}<br><span class='thsub'>P / R</span></th>" for s in sources) + "</tr>")
    rows = []
    for h in data["harnesses"]:
        s = m["harnesses"].get(h["key"])
        if not s:
            continue
        rows.append(f'<tr><th scope="row">{sw(cls[h["key"]])}{hfull(h)}</th>'
                    f'<td class="n"><b>{pc(s["precision"])}</b></td><td class="n"><b>{pc(s["recall"])}</b></td>'
                    f'<td class="n">{s["answered"]:,} of {total:,}</td>{source_cells(s["by_source"], sources)}</tr>')
    b = data.get("baseline")
    if b:
        rows.append(f'<tr class="base"><th scope="row">{sw("bm25")}BM25 baseline (no language model)</th><td class="n">{pc(b["precision"])}</td>'
                    f'<td class="n">{pc(b["recall"])}</td><td class="n">{(b.get("answered") or total):,} of {total:,}</td>'
                    f'{source_cells(b["by_source"], sources)}</tr>')
    return table(head, rows)


def model_note(data, m) -> str:
    total = data["questions_total"]
    notes = []
    if m["status"] == "partial":
        notes.append(f"Partial run: {m['ran']:,} of {total:,} questions completed; questions not yet run are scored as zero.")
    if m["status"] != "pending" and not m.get("scored"):
        notes.append("Not yet scored (legal_score.py has not been run on its output folders).")
    if m.get("scores_stale"):
        notes.append("The scores do not yet cover every output folder of this model.")
    if m["status"] != "pending":
        notes.append(f"Serving configuration: {esc(m.get('served_by'))}. Run {m.get('run', 1)}, merged from "
                     f"{plural(len(m.get('folders', [])), 'output folder')}.")
    return f'<p class="note wrapany">{" ".join(notes)}</p>' if notes else ""


def diff_items(m) -> str:
    what = {"recall": ("recovered more of the reference text", "Recall"),
            "precision": ("placed a larger share of its quoted text inside the reference spans", "Precision")}
    items = []
    for d in sorted(m.get("diffs", []), key=lambda x: (x["a"], x["b"], x["metric"] != "recall")):
        if d["diff"] is None or d["lo"] is None:
            continue
        a, b = hl(d["a"]), hl(d["b"])
        head = f"<b>{what[d['metric']][1]}:</b> {a} minus {b}, {pp(d['diff'])} pp (95% CI {pp(d['lo'])} to {pp(d['hi'])})"
        if d["lo"] > 0:
            tail = f"; the interval lies above zero, so {a} {what[d['metric']][0]} on this question set."
        elif d["hi"] < 0:
            tail = f"; the interval lies below zero, so {b} {what[d['metric']][0]} on this question set."
        else:
            tail = "; the interval contains zero, so this run does not establish a difference."
        items.append(head + tail)
    return ul(items)


def work_table(data, cls) -> str:
    rows = []
    for m in data["models"]:
        hs = [h for h in data["harnesses"] if h["key"] in (m.get("harnesses") or {})]
        for i, h in enumerate(hs):
            w = m["harnesses"][h["key"]]["work"]
            a = (m.get("audit") or {}).get(h["key"])
            same = f'{a["forced_ok"]:,} of {a["requests"]:,}' if a else "–"
            first = f'<th scope="rowgroup" rowspan="{len(hs)}">{esc(m["label"])}</th>' if i == 0 else ""
            rows.append(
                f'<tr>{first}<td class="hn">{sw(cls[h["key"]])}{hl(h["key"])}</td><td class="n">{w["ran"]:,}</td>'
                f'<td class="n">{w["answered"]:,}</td><td class="n">{num(w["quotes"])}</td>'
                f'<td class="n">{w["unplaced"]:,} of {w["quotes_total"]:,}</td><td class="n">{w["over_budget"]:,}</td>'
                f'<td class="n">{num(w["calls"])}</td><td class="n">{w["output_tokens"]:,}</td>'
                f'<td class="n">{num(w["seconds"])}</td><td class="n">{w["format_errors"]:,}</td><td class="n">{same}</td></tr>')
    if not rows:
        return ""
    head = (f"<tr><th>Model</th><th>Harness</th><th class='n wrap'>Questions run</th><th class='n'>Answered</th>"
            f"<th class='n wrap'>Quotes per question</th><th class='n wrap'>Unplaced quotes</th>"
            f"<th class='n wrap'>Over {data['budget']:,} characters</th><th class='n wrap'>Model calls per question</th>"
            "<th class='n wrap'>Output tokens per question</th><th class='n wrap'>Seconds per question</th>"
            "<th class='n wrap'>Format errors</th><th class='n wrap'>Requests with enforced settings</th></tr>")
    return table(head, rows, "data wide")


def reasoning_setting(m) -> str:
    f = m.get("forced") or {}
    return ", ".join(json.dumps(f[k]) for k in ("chat_template_kwargs", "reasoning_effort", "reasoning") if f.get(k) is not None)


def quantization(served) -> str:
    s = str(served or "")
    for tag, bits in (("Q8_0", "8-bit"), ("MXFP4", "4-bit"), ("Q4_K_M", "4-bit"), ("Q4_0", "4-bit")):
        if tag in s:
            return f"{bits} ({tag})"
    return "–"


def models_table(data) -> str:
    ms = [m for m in data["models"] if m["status"] != "pending"]
    if not ms:
        return ""
    rows = [f'<tr><th scope="row">{esc(m["label"])}</th><td>{esc(m.get("maker") or "–")}</td><td>{esc(m.get("size") or "–")}</td>'
            f'<td>{esc(quantization(m.get("served_by")))}</td><td><code>{esc(reasoning_setting(m) or "–")}</code></td>'
            f'<td class="wrapany">{esc(m.get("served_by") or "–")}</td></tr>' for m in ms]
    head = ("<tr><th>Model</th><th>Developer</th><th>Parameters</th><th>Quantization</th><th>Reasoning setting</th>"
            "<th>Serving configuration</th></tr>")
    return table(head, rows)


def held_equal(data) -> str:
    ms = [m for m in data["models"] if m["status"] != "pending"]
    m = ms[0] if ms else {}
    f, lim = m.get("forced") or {}, m.get("limits") or {}
    sampling = []
    if "temperature" in f:
        sampling.append(f"temperature {f['temperature']}")
    if "max_tokens" in f:
        sampling.append(f"at most {f['max_tokens']:,} output tokens")
    settings = {reasoning_setting(x) for x in ms}
    if len(settings) == 1 and next(iter(settings)):
        sampling.append(f"reasoning setting {next(iter(settings))}")
    elif len(settings) > 1:
        sampling.append("reasoning setting per model (Table 1)")
    step = lim.get("step_limit") or {}
    limits = ", ".join(x for x in (
        f"{step.get('default', 20)} model calls per question",
        f"{lim['cmd_timeout']} s per shell command" if lim.get("cmd_timeout") else "",
        f"{lim['request_timeout']} s per model call" if lim.get("request_timeout") else "",
        f"{lim['task_timeout'] // 60} min per question" if lim.get("task_timeout") else "") if x)
    match = [x.get("corpus_match") for x in ms if x.get("corpus_match") is not None]
    docs = (f"{min(match)} of {data['documents']} files match the release, byte for byte" if match
            else f"{data['documents']} files")
    served = "<br>".join(esc(x) for x in sorted({str(x.get("served_by")) for x in ms})) or "–"
    rows = [
        ("Model and weights", "One llama.cpp server per model on a cluster GPU node; both harnesses send every request to it.", served),
        ("Decoding", "A metering proxy rewrites every request before it reaches the server.", esc(", ".join(sampling) or "–")),
        ("Question text", f"The authors' question inside identical instructions; only the last line differs: {hl('ours')} "
                          f"returns the quotes as its final message, and {hl('mini')} writes them to <code>answer.txt</code>.", "Same wording"),
        ("Documents", "The same documents in a read-only <code>corpus/</code> directory, checked against the release at the start of each job.", esc(docs)),
        ("Answer format", "Each quote with its source file, as <code>FILE:</code> and <code>QUOTE:</code> lines.",
         f"At most {data['budget']:,} characters in total, the budget of the BM25 baseline"),
        ("Limits", "Set identically in the configuration of both harnesses.", esc(limits)),
        ("Isolation", "Each harness runs as a separate process in the same container.",
         "The reference spans are never on the machine that runs the harnesses"),
        ("Scoring", "The same quote-matching rules for both harnesses, followed by the authors' scorer.", "Each source weighted one quarter"),
    ]
    body = [f'<tr><th scope="row">{a}</th><td>{b}</td><td class="wrapany">{c}</td></tr>' for a, b, c in rows]
    return table("<tr><th>Condition</th><th>How it was enforced</th><th>Value</th></tr>", body)


def termination_table(data, cls) -> str:
    rows = []
    for m in data["models"]:
        if m["status"] == "pending":
            continue
        hs = [h for h in data["harnesses"] if h["key"] in m["harnesses"]]
        for i, h in enumerate(hs):
            st = m["harnesses"][h["key"]]["work"].get("status") or {}
            fin = sum(v for k, v in st.items() if k in DONE_STATUS)
            lim = sum(v for k, v in st.items() if k in LIMIT_STATUS)
            other = ", ".join(f"{v:,} <code>{esc(k)}</code>" for k, v in st.items() if k not in DONE_STATUS | LIMIT_STATUS) or "–"
            first = f'<th scope="rowgroup" rowspan="{len(hs)}">{esc(m["label"])}</th>' if i == 0 else ""
            rows.append(f'<tr>{first}<td class="hn">{sw(cls[h["key"]])}{hl(h["key"])}</td>'
                        f'<td class="n">{fin:,}</td><td class="n">{lim:,}</td><td>{other}</td></tr>')
    if not rows:
        return ""
    head = ("<tr><th>Model</th><th>Harness</th><th class='n'>Answer submitted</th><th class='n'>Step limit reached</th>"
            "<th>Other outcome</th></tr>")
    return table(head, rows)


# ------------------------------------------------------------------ report: analysis and limitations

def analysis(data, cls, table_no, work_no, first_table, last_table) -> str:
    """Computed from the data: coverage and unplaced quotes, quotes written before tool results, how questions ended,
    results by source, and cost. A bullet whose condition does not hold is left out."""
    A, B = hl("ours"), hl("mini")
    ps = pair_stats(data)
    if not ps:
        return '<p class="note">The analysis will be added when both harnesses have been scored with at least one model.</p>'
    total = data["questions_total"]
    many = len(ps) > 1
    scope_all = "every model" if many else esc(ps[0][0]["label"])
    out = []

    # coverage and unplaced quotes
    items = []
    ans = words(f"{o['work']['answered']:,} vs. {i['work']['answered']:,} with {esc(m['label'])}" for m, o, i, _ in ps)
    if all(o["work"]["answered"] < i["work"]["answered"] for _, o, i, _ in ps):
        items.append(f"{A} answered fewer questions than {B} with {scope_all} ({ans}; Table {work_no}).")
    else:
        items.append(f"Answered questions ({A} vs. {B}): {ans} (Table {work_no}).")
    rows = [(m, o["work"], i["work"]) for m, o, i, _ in ps if o["work"].get("quotes_total") and i["work"].get("quotes_total")]
    if rows:
        items.append(f"Share of unplaced quotes ({A} vs. {B}): "
                     + words(f"{share(wo['unplaced'], wo['quotes_total'])} vs. {share(wi['unplaced'], wi['quotes_total'])} "
                             f"with {esc(m['label'])}" for m, wo, wi in rows) + ".")
        for m, wo, wi in rows:
            so, si = wo["unplaced"] / wo["quotes_total"], wi["unplaced"] / wi["quotes_total"]
            o_rec, i_rec = m["harnesses"]["ours"]["recall"], m["harnesses"]["mini"]["recall"]
            if so >= 0.3:
                items.append(f"With {esc(m['label'])}, only {wo['quotes_total'] - wo['unplaced']:,} of the {wo['quotes_total']:,} "
                             f"quotes from {A} could be placed; an unplaced quote adds nothing to either metric.")
            elif si > so and i_rec > o_rec:
                items.append(f"With {esc(m['label'])}, {B} had the larger share of unplaced quotes and still the higher recall, "
                             "so unplaced quotes do not explain the difference for that model.")
    out.append(f'<h3 id="coverage">Answered questions and unplaced quotes</h3>{ul(items)}')

    # quotes written in the same message as a tool call (measured for Agent Studio only)
    qbs = early_quotes(ps)
    if qbs:
        top, tq, _, tw = qbs[0]
        items = ["A model message can contain both quotes and a tool call; quotes in such a message are written before the "
                 "model has seen the result of that call.",
                 f"{A} produced such messages in "
                 + words((f"{q['sessions']:,} of {n:,} questions" if j == 0 else f"{q['sessions']:,}") + f" with {esc(m['label'])}"
                         for j, (m, q, n, _) in enumerate(qbs)) + ".",
                 f"With {esc(top['label'])}, the final answer in {tq['final_reused']:,} of these {tq['sessions']:,} questions "
                 "consisted only of quotes written in this way."]
        if tw.get("quotes_total") and tw["unplaced"] / tw["quotes_total"] >= 0.3:
            items.append(f"Such quotes cannot draw on the pending tool result, which is consistent with the high share of "
                         f"unplaced quotes for that configuration (Table {work_no}); the data do not show which quotes were affected.")
        items.append(f"The released data contain this measure for {A} only.")
        out.append(f'<h3 id="early-quotes">Quotes written before tool results</h3>{ul(items)}')

    # how each question ended
    step = (next((m.get("limits") or {} for m, *_ in ps), {}).get("step_limit") or {}).get("default", 20)
    lims = []
    for m, o, i, _ in ps:
        lo = sum(v for k, v in (o["work"].get("status") or {}).items() if k in LIMIT_STATUS)
        li = sum(v for k, v in (i["work"].get("status") or {}).items() if k in LIMIT_STATUS)
        lims.append((lo + li, lo, li, m))
    items = [f"A question ends at the step limit when the harness reaches {step} model calls without submitting an "
             f"answer (Table {table_no})."]
    big = max(lims, key=lambda x: x[0])
    if big[0]:
        items.append(f"The step limit was reached most often with {esc(big[3]['label'])}: on {big[1]:,} of {total:,} questions "
                     f"for {A} and {big[2]:,} for {B}.")
    if step_limit_answers(data):
        items.append(f"{B} writes its answer file before it submits, so a question that ends at the step limit can still "
                     'have a scored answer; <a href="#limitations">Limitations</a> gives the scores with these answers set to zero.')
    fe = [(m, o["work"]["format_errors"], i["work"]["format_errors"]) for m, o, i, _ in ps
          if i["work"]["format_errors"] > o["work"]["format_errors"] and all(i[k] > o[k] for k in ("precision", "recall"))]
    if fe:
        items.append(f"With {esc(words(m['label'] for m, _, _ in fe))}, {B} recorded more format errors than {A} ("
                     + words(f"{ni:,} vs. {no:,}" for _, no, ni in fe)
                     + f"; Table {work_no}) and still obtained higher precision and recall, so format errors alone do not "
                     "account for the difference.")
    out.append(f'<h3 id="termination">How questions ended</h3>{ul(items)}'
               + caption(table_no, '"Answer submitted": the harness returned an answer within its limits. "Other outcome": '
                                   "the remaining questions under the status the harness reported.")
               + termination_table(data, cls))

    # results by source
    names = {s["key"]: s["name"] for s in data["sources"]}
    ahead = {"precision": [], "recall": []}
    for m, o, i, _ in ps:
        for key in names:
            vo, vi = (o["by_source"] or {}).get(key) or {}, (i["by_source"] or {}).get(key) or {}
            for metric in ahead:
                if vo.get(metric) is not None and vi.get(metric) is not None and vo[metric] > vi[metric]:
                    ahead[metric].append((m, key, vo[metric], vi[metric]))
    scope = "in every source with every model" if many else f"in every source with {esc(ps[0][0]['label'])}"
    tables = f"Tables {first_table} to {last_table}" if last_table > first_table else f"Table {first_table}"
    items = []
    if not ahead["precision"] and not ahead["recall"]:
        items.append(f"{B} obtained higher precision and recall than {A} {scope} ({tables}).")
    else:
        for metric in ("recall", "precision"):
            if not ahead[metric]:
                items.append(f"{B} obtained higher {metric} than {A} {scope} ({tables}).")
            else:
                cases = ahead[metric]
                items.append(f"{A} had higher {metric} in {nword(len(cases))} source and model combination"
                             f"{'s' if len(cases) != 1 else ''}: "
                             + words(f"{esc(names[k].lower())} with {esc(m['label'])} ({pc(vo)} vs. {pc(vi)})" for m, k, vo, vi in cases)
                             + ".")
    items.append("We did not compute confidence intervals per source; these comparisons are descriptive.")
    out.append(f'<h3 id="by-source">Results by source</h3>{ul(items)}')

    # cost per question
    tok = all(o["work"]["output_tokens"] < i["work"]["output_tokens"] for _, o, i, _ in ps)
    sec = all(o["work"]["seconds"] is not None and i["work"]["seconds"] is not None
              and o["work"]["seconds"] < i["work"]["seconds"] for _, o, i, _ in ps)
    if tok or sec:
        what = "fewer output tokens and less wall-clock time" if tok and sec else ("fewer output tokens" if tok else "less wall-clock time")
        items = [f"{A} used {what} per question than {B} with {scope_all} (Table {work_no}); the higher scores of {B} "
                 "came with a higher cost per question."]
        calls = {o["work"]["calls"] < i["work"]["calls"] for _, o, i, _ in ps}
        if many and len(calls) > 1:
            items.append("The number of model calls per question showed no consistent direction across models.")
        if sec:
            items.append("Wall-clock times depend on server load and are indicative only.")
        out.append(f'<h3 id="cost">Cost per question</h3>{ul(items)}')
    else:
        less, more = cost_split(ps)
        if less:
            items = [f"{A} used fewer output tokens and less wall-clock time per question than {B} with {nword(len(less))} of "
                     f"the {nword(len(ps))} models ({esc(words(m['label'] for m in less))}; Table {work_no})"
                     + (f", and more of both with {esc(words(m['label'] for m in more))}" if more else "") + ".",
                     "Wall-clock times depend on server load and are indicative only."]
            out.append(f'<h3 id="cost">Cost per question</h3>{ul(items)}')
    return "".join(out)


def run_notes(data) -> list:
    """Limitations read from each finished model's proxy log: model requests that got no reply in time."""
    items = []
    for m in data["models"]:
        a = m.get("audit") or {}
        if m["status"] == "pending" or not a:
            continue
        reqs = sum(x["requests"] for x in a.values())
        errs = {h: x.get("http_errors", 0) for h, x in a.items()}
        total = sum(errs.values())
        if not total:
            continue
        kinds = {}
        for x in a.values():
            for k, v in (x.get("error_kinds") or {}).items():
                kinds[k] = kinds.get(k, 0) + v
        by = words(f"{n:,} from {hl(h)}" for h, n in sorted(errs.items(), key=lambda kv: -kv[1]) if n)
        s = f"With {esc(m['label'])}, {total:,} of {reqs:,} model requests received no usable response ({by})"
        if kinds and set(kinds) <= {"timeout", "late"}:
            s += "; each exceeded the 600-second response timeout of the harnesses"
            if kinds.get("timeout"):
                s += f"; in {kinds['timeout']:,}, the proxy also ended the request at its 900-second limit (HTTP 502)"
            if kinds.get("late"):
                s += f"; in {'the other ' if kinds.get('timeout') else ''}{kinds['late']:,}, the response arrived after the harness had stopped waiting"
        elif len(kinds) == 1:
            k = next(iter(kinds))
            s += f"; the proxy recorded {'it' if total == 1 else 'all of them'} as {esc(k.upper())} errors"
        elif kinds:
            s += "; error types recorded by the proxy: " + ", ".join(f"{esc(k.upper())} ({v:,})" for k, v in kinds.items())
        items.append(s + ".")
    return items


def model_notes(data) -> list:
    """Limitations that belong to one model's run: a changed chat template, and answers mini-swe-agent left before its step limit."""
    A, B = hl("ours"), hl("mini")
    items, parts = [], []
    for m in data["models"]:
        if m["status"] == "pending":
            continue
        if "no-role-check" in str(m.get("served_by") or ""):
            items.append(f"{esc(m['label'])} was served with one change to its chat template, the template that converts a "
                         "conversation into the model's input: we removed only its check on the order of messages, because that "
                         f"check made the server reject a user message that directly follows tool calls, which {B} sends after a "
                         "format error.")
            items.append(f"The rest of the {esc(m['label'])} template is the one distributed with the model file; both harnesses "
                         "used the same template.")
        if m.get("model") == "nvidia/nemotron-3.5-lightning":  # smoke 2115647: the server turned <tool_call> into other text
            items.append(f"With {esc(m['label'])}, {A} wrapped its tool calls in <code>&lt;call&gt;</code> tags instead of "
                         "<code>&lt;tool_call&gt;</code>, because in a test before the runs the server replaced the opening "
                         "<code>&lt;tool_call&gt;</code> tag in this model's output with other text. The setting applies only "
                         f"to {A}, which writes tool calls as text.")
        perq, hs = m.get("perq") or {}, m.get("harnesses") or {}
        # perq rows: [precision, recall, quotes, placed spans, status]
        hit = {q for q, v in perq.items() if v.get("mini") and v["mini"][4] == "LimitsExceeded" and v["mini"][3]}
        if hit and "ours" in hs:
            p, r = source_mean(perq, "mini", hit)
            still = (f", still above {A}" if p > hs["ours"]["precision"] and r > hs["ours"]["recall"] else "")
            parts.append(f"With {esc(m['label'])}, this applies to {plural(len(hit), 'question')}; scoring "
                         f"{'it' if len(hit) == 1 else 'them'} as zero gives {B} precision {pc(p)} and recall {pc(r)}{still}.")
    if parts:
        ours_hit = sum(1 for m in data["models"] if m["status"] != "pending"
                       for v in (m.get("perq") or {}).values() if v.get("ours") and v["ours"][4] != "done" and v["ours"][3])
        ours_s = ("none of these messages contained a quote that could be placed" if not ours_hit
                  else f"{ours_hit:,} of these messages contained a quote that could be placed, and we scored it")
        items.append(f"{B} writes its answer to a file before it submits; when it reached its step limit after writing the file, "
                     "we still scored the file.")
        items += parts
        items.append(f"{A} returns its answer in its final message; when it reaches the step limit, that message reports how far "
                     f"it got, and {ours_s}.")
    return items


def limitations(data) -> str:
    A, B = hl("ours"), hl("mini")
    done = [m for m in data["models"] if m["status"] != "pending"]
    pending = [m["label"] for m in data["models"] if m["status"] == "pending"]
    settings = {reasoning_setting(m) for m in done}
    items = [
        "Each configuration was run once (the course-question benchmark used three runs); even at temperature 0, outputs vary "
        'somewhat between runs because the server batches requests, and the confidence intervals (<a href="#stats">Statistical '
        "analysis</a>) do not include this variation.",
        f"{B} was used as released; its default prompt was written for software-engineering tasks, and a prompt designed for "
        "evidence retrieval might score higher.",
        f"For {A} we chose the tools and removed the course's cap on document-tool output, so other choices could change its "
        f"scores; we also developed {A} ourselves, while {B} was run without adaptation.",
        "The models were quantized to fit the available GPUs (8-bit or 4-bit weights, Table 1), so scores may differ from those "
        "of hosted versions of the same models at higher precision.",
        ("Reasoning settings differ across models (Table 1); within a model both harnesses used the same setting, so the "
         "comparison between harnesses is not affected, but comparisons across models partly reflect this choice."
         if len(settings) > 1 else ""),
        "All runs used one serving setup, llama.cpp on a single node type with two L40S GPUs; other inference engines or "
        "hardware may change both the outputs and the timing of requests.",
        (f"The models ran on two llama.cpp builds ({builds_text(done)}), so differences between models partly reflect the "
         "build. For any one model, both harnesses used the same build." if len({build_of(m) for m in done}) > 1 else ""),
        "Tool calling depends on each model's chat template and on how the server parses tool calls from the model output; "
        f"both harnesses share this dependency, but it may affect them differently, since {B} sends a format reminder after a "
        f"malformed reply and {A} repairs malformed tool calls.",
        "The scorer counts characters: a correct quote that extends beyond the reference span lowers precision, and a quote "
        "that the matcher cannot place scores zero even when it points to the right passage.",
        f"The {data['budget']:,}-character budget follows the BM25 baseline; a larger budget would likely raise recall and lower "
        "precision for every method.",
        f'The trajectory replays (<a href="#replays">Replays</a>) cover {len(data["sample"])} of the {data["questions_total"]:,} '
        "questions and are included for illustration.",
        *run_notes(data),
        *model_notes(data),
        (f"Results for {esc(words(pending))} will be added when {'their runs finish' if len(pending) > 1 else 'its run finishes'}."
         if pending else ""),
    ]
    return ul(items)


def references_html() -> str:
    items = sorted(REFS.items(), key=lambda kv: kv[1][0].lower())
    return ('<ul class="bib">' + "".join(
        f'<li id="ref-{k}">{entry} <a href="{url}">{esc(url.split("//", 1)[1])}</a></li>' for k, (_, _, entry, url) in items)
        + "</ul>")


def more(ident, title, body, lead="") -> str:
    lead = f'<p class="lead">{lead}</p>' if lead else ""
    return f'<details class="more" id="{ident}"><summary>{title}</summary><div class="body">{lead}{body}</div></details>'


# ------------------------------------------------------------------ page

CSS = """
.paper-title{font:italic 400 17px/1.45 var(--serif);color:var(--muted);margin-top:14px;max-width:62ch}
.mast .lede{color:var(--ink)}
.banner{margin-top:18px;padding:12px 16px;background:var(--tint);border-left:3px solid var(--wine);max-width:82ch}
.results-intro{color:var(--muted);max-width:82ch;margin-top:10px}
.results-grid .caveat{font-size:.9rem;border-top:1px solid var(--line);padding-top:8px;align-self:stretch}
.section-intro{color:var(--muted);max-width:82ch;margin-top:10px}
.fixed{color:var(--muted);max-width:90ch;margin-top:18px}
.fixed .text-link{white-space:nowrap}
/* figure: labeled horizontal bars */
.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px clamp(24px,4vw,48px)}
.panel h3{font-size:1.25rem;margin-bottom:6px}
.axis,.brow{display:grid;grid-template-columns:116px minmax(0,1fr) 50px;gap:8px;align-items:center}
.axis{font-size:.72rem;color:var(--muted);height:16px}
.ticks{position:relative;height:16px}.ticks span{position:absolute;top:0;transform:translateX(-50%)}
.ticks span:first-child{transform:none}.ticks span:last-child{transform:translateX(-100%)}
.grp{margin-top:12px}
.glabel{font-size:.9rem;margin-bottom:3px}.glabel b{font-weight:650}.glabel span{color:var(--muted);font-size:.8rem;margin-left:8px}
.brow{font-size:.86rem;margin-top:3px}
.rname{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.track{position:relative;height:16px}
.bar{display:block;height:100%}
.brow.h0 .bar,.sw.h0,.legend i.h0{background:var(--wine)}
.brow.h1 .bar,.sw.h1,.legend i.h1{background:var(--muted)}
.brow.h2 .bar,.sw.h2,.legend i.h2{background:color-mix(in srgb,var(--muted) 45%,var(--paper))}
.brow.h3 .bar,.sw.h3,.legend i.h3{background:color-mix(in srgb,var(--wine) 45%,var(--paper))}
.bref{position:absolute;top:-3px;bottom:-3px;border-left:2px dashed var(--ink)}
.val{text-align:right;font-weight:650;font-variant-numeric:tabular-nums}
.legend i.dash{background:none;border-left:2px dashed var(--ink);border-radius:0;width:2px}
.sw{display:inline-block;width:10px;height:10px;margin-right:7px;vertical-align:0}
.sw.bm25{background:none;border-left:2px dashed var(--ink);width:6px}
/* report */
details.more>.body{max-width:none}
details.more>.body>p,details.more>.body>.points,details.more>.body>h3,details.more>.body>.lead{max-width:82ch}
details.more .body h3{font-size:1.2rem;margin:24px 0 6px}
details.more .body>h3:first-child,details.more .body>.lead+h3{margin-top:4px}
details.more .body .lead{color:var(--muted);margin-bottom:6px}
details.more .body .caption{margin-top:18px}
table.data .thsub{font-weight:400;color:var(--muted)}
table.data thead th.wrap{white-space:normal;min-width:7ch}
table.data tbody th{white-space:nowrap}
table.data tr.base th,table.data tr.base td{color:var(--muted)}
table.data td.hn{white-space:nowrap}
table.data.wide{min-width:900px}
.note{color:var(--muted);font-size:.9rem}
.wrapany{overflow-wrap:anywhere}
code{font:.88em var(--mono);overflow-wrap:anywhere}
pre.code{white-space:pre}
.bib{list-style:none;padding:0;margin:8px 0}
.bib li{padding-left:1.6em;text-indent:-1.6em;margin:0 0 8px;overflow-wrap:anywhere}
sub{font-size:.75em}
/* controls shared by the replays and the per-question table */
.rv-controls{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin:18px 0 12px}
.rv-controls select{font:inherit;font-size:.9rem;padding:7px 10px;border:1px solid var(--line);border-radius:var(--radius);background:var(--surface);color:var(--ink);max-width:100%}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{font:inherit;font-size:.85rem;padding:5px 12px;border:1px solid var(--line);border-radius:999px;background:var(--surface);color:var(--ink);cursor:pointer}
.chip:hover{border-color:var(--wine);color:var(--wine)}
.chip[aria-pressed="true"]{background:var(--wine);border-color:var(--wine);color:var(--button-text)}
.chip:focus-visible,.rv-list button:focus-visible,.ex tr.q:focus-visible,.ex-more:focus-visible{outline:2px solid var(--wine);outline-offset:2px}
/* per-question table */
table.ex{min-width:860px}
table.ex th,table.ex td{padding:7px 9px}
table.ex th.grp{text-align:center}
table.ex tbody tr.q{cursor:pointer}
table.ex tbody tr.q:hover,table.ex tbody tr.q[aria-expanded="true"]{background:var(--tint)}
table.ex .doc{max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
table.ex .qid{font:500 .78rem var(--mono);white-space:nowrap}
table.ex tr.detail td{background:var(--paper);padding:12px 14px}
.detail-inner{position:sticky;left:14px}
.detail-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:8px}
.detail-grid h4,.rrefs h4{margin:10px 0 4px;font:650 .72rem/1.5 var(--sans);text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.ex-more{font:inherit;font-size:.9rem;padding:7px 14px;border:1px solid var(--line);border-radius:var(--radius);background:var(--surface);color:var(--wine);cursor:pointer;margin:4px 0}
.ex-more:hover{border-color:var(--wine)}
/* replay viewer */
.rv{display:grid;grid-template-columns:280px minmax(0,1fr);gap:16px;align-items:start}
.rv-list{background:var(--surface);border:1px solid var(--line);max-height:760px;overflow:auto}
.rv-list button{display:flex;gap:8px;align-items:flex-start;width:100%;text-align:left;font:inherit;font-size:.86rem;line-height:1.35;padding:9px 12px;border:0;border-bottom:1px solid var(--line);background:none;color:var(--ink);cursor:pointer}
.rv-list button:hover{background:var(--tint)}
.rv-list button[aria-current="true"]{background:var(--tint);box-shadow:inset 3px 0 0 var(--wine)}
.rv-list .qtext{min-width:0}
.rv-list .qid{display:block;font:500 .72rem/1.5 var(--mono);color:var(--muted)}
.marks{margin-left:auto;display:flex;flex-direction:column;gap:3px;font:600 .72rem var(--mono);white-space:nowrap}
.mk{display:inline-block;min-width:46px;text-align:right;padding:0 4px;border-left:4px solid var(--line)}
.mk.h0{border-color:var(--wine)}.mk.h1{border-color:var(--muted)}
.mk.h2{border-color:color-mix(in srgb,var(--muted) 45%,var(--paper))}.mk.h3{border-color:color-mix(in srgb,var(--wine) 45%,var(--paper))}
.rv-main{min-width:0}
.rv-q{background:var(--surface);border:1px solid var(--line);padding:14px 16px;margin-bottom:12px}
.rv-q .kicker{margin-bottom:4px}
.rv-q p{margin:4px 0}
.rv-cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.lane{background:var(--surface);border:1px solid var(--line);border-top:3px solid var(--wine);min-width:0}
.lane.h1{border-top-color:var(--muted)}
.lane.h2{border-top-color:color-mix(in srgb,var(--muted) 45%,var(--paper))}
.lane>header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:4px 10px;padding:10px 14px;border-bottom:1px solid var(--line);font:400 1.15rem/1.3 var(--serif)}
.lane .stat{font:.78rem var(--mono);color:var(--muted)}
.rsteps{list-style:none;margin:0;padding:8px 10px;display:flex;flex-direction:column;gap:6px;max-height:560px;overflow:auto;border-bottom:1px solid var(--line)}
.rstep{padding:7px 10px;font-size:.82rem;line-height:1.45;border:1px solid var(--line);overflow-wrap:anywhere}
.rstep .lbl{display:block;font:650 .7rem/1.5 var(--sans);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:2px}
.rstep pre{margin:0;padding:0;background:none;color:inherit;font:.78rem/1.5 var(--mono);white-space:pre-wrap;word-break:break-word}
.rstep.call{background:var(--tint);border-color:transparent}
.rstep.harness{border-style:dashed}.rstep.user{border-left:3px solid var(--wine)}.rstep.think{white-space:pre-wrap}
.final{margin:10px;padding:10px 12px;border:1px solid var(--line);font-size:.86rem}
.final .scores{font-weight:650;font-variant-numeric:tabular-nums}
.final details{margin-top:6px;font-size:.84rem}
.final summary{cursor:pointer;color:var(--wine)}
.spanlist{list-style:none;margin:0;padding:0;font-size:.82rem}
.spanlist li{margin:0 0 6px}
blockquote{margin:4px 0 0;padding:6px 10px;border-left:3px solid var(--line);background:var(--tint);font-size:.82rem;line-height:1.5;overflow-wrap:anywhere}
.wh{font:italic .75rem var(--sans);color:var(--muted);border:1px dashed var(--line);padding:0 4px;white-space:nowrap}
@media (max-width:900px){.detail-inner{max-width:calc(100vw - 64px)}}
@media (max-width:820px){.rv{grid-template-columns:1fr}.rv-list{max-height:280px}}
@media (max-width:720px){.panels{grid-template-columns:1fr}table.ex{min-width:600px}table.ex .src{display:none}table.ex .doc{max-width:120px}}
@media (max-width:520px){.ticks span:nth-child(2n){display:none}}
@media (max-width:420px){.axis,.brow{grid-template-columns:104px minmax(0,1fr) 46px;gap:6px}}
"""

JS = r"""
const D = JSON.parse(document.getElementById('bench-data').textContent);
const HS = D.harnesses, HK = HS.map(h => h.key);
const SHORT = Object.fromEntries(HS.map(h => [h.key, h.short]));
const CLS = Object.fromEntries(HS.map((h, i) => [h.key, 'h' + Math.min(i, 3)]));
const SRC = Object.fromEntries(D.sources.map(s => [s.key, s]));
const SIDX = Object.fromEntries(D.sources.map((s, i) => [s.key, i]));
const MODELS = D.models.filter(m => m.status !== 'pending');
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const hl = h => LINKS[h] ? '<a class="name" href="'+esc(LINKS[h])+'">'+esc(SHORT[h])+'</a>' : esc(SHORT[h]);
const sw = h => '<span class="sw '+CLS[h]+'" aria-hidden="true"></span>';
const wh = s => esc(s).replace(/\[(?:text withheld|withheld|(?:document text|output) withheld[^\]]*)\]/g, m => '<span class="wh">'+m+'</span>');
const pc = x => x == null ? '–' : (x * 100).toFixed(1) + '%';
const n0 = x => Number(x || 0).toLocaleString('en-US');
const fname = i => i >= 0 ? D.files[i] : '(unknown file)';
const shortf = f => f.split('/').pop().replace(/\.txt$/, '');
const qord = q => { const [s, i] = q.split('/'); return [SIDX[s] ?? 9, +i]; };
const byOrder = (a, b) => { const x = qord(a), y = qord(b); return x[0] - y[0] || x[1] - y[1]; };

// links to a section of the closed report open the sections that contain it
function reveal(id){ const el = document.getElementById(id); if (!el) return false;
  for (let p = el; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
  el.scrollIntoView(); return true; }
document.addEventListener('click', e => { const a = e.target.closest('a[href^="#"]'); if (!a) return;
  const id = decodeURIComponent(a.getAttribute('href').slice(1)); if (!id || id.includes('=')) return;
  if (reveal(id)) { e.preventDefault(); history.pushState(null, '', '#' + id); } });

function chips(box, onPick){ box.innerHTML = '<button class="chip" type="button" data-s="all" aria-pressed="true">All</button>' +
  D.sources.map(s => '<button class="chip" type="button" data-s="'+s.key+'" aria-pressed="false">'+esc(s.name)+'</button>').join('');
  box.querySelectorAll('.chip').forEach(c => c.onclick = () => { box.querySelectorAll('.chip').forEach(x => x.setAttribute('aria-pressed', x === c)); onPick(c.dataset.s); }); }
function modelSelect(sel, list, onPick){ list.forEach(m => { const o = document.createElement('option'); o.value = m.model; o.textContent = m.label; sel.appendChild(o); });
  sel.onchange = () => onPick(sel.value); }
function spanItem(sp, withText){ const f = fname(sp[0]); const allowed = SRC[f.split('/')[0]]?.text_shown;
  let s = '<li><code>'+esc(f)+'</code> · characters '+n0(sp[1])+'–'+n0(sp[2])+' ('+n0(sp[2] - sp[1])+')';
  if (withText) s += sp[3] ? '<blockquote>'+esc(sp[3])+'</blockquote>' : (allowed ? '' : ' <span class="wh">text not shown (license)</span>');
  return s + '</li>'; }
function refList(q){ const x = D.questions[q];
  return '<ul class="spanlist">' + x.g.map((g, i) => spanItem([g[0], g[1], g[2], x.gt[i]], true)).join('') + '</ul>'; }

// ---------------- per-question table
const ex = {model: MODELS[0] && MODELS[0].model, source: 'all', sort: 'order', limit: 50, open: new Set()};
function exModel(){ return MODELS.find(m => m.model === ex.model); }
function exVal(m, q, h, i){ const v = m.perq[q] && m.perq[q][h]; return v && v[i] != null ? v[i] : -1; }
function exSorted(m){
  let qs = Object.keys(m.perq).filter(q => ex.source === 'all' || D.questions[q].s === ex.source).sort(byOrder);
  const [a, b] = HK; let key = null;
  if (ex.sort === 'gap+') key = q => -(exVal(m, q, a, 1) - exVal(m, q, b, 1));
  else if (ex.sort === 'gap-') key = q => exVal(m, q, a, 1) - exVal(m, q, b, 1);
  else if (ex.sort.startsWith('r:')) key = q => -exVal(m, q, ex.sort.slice(2), 1);
  else if (ex.sort.startsWith('p:')) key = q => -exVal(m, q, ex.sort.slice(2), 0);
  if (key) qs = qs.map((q, i) => [key(q), i, q]).sort((x, y) => x[0] - y[0] || x[1] - y[1]).map(x => x[2]);
  return qs; }
function exRender(){
  const m = exModel(), box = $('#ex-table');
  if (!m) { box.innerHTML = '<p class="note">No results available.</p>'; $('#ex-count').textContent = ''; return; }
  const hs = HK.filter(h => Object.values(m.perq).some(v => v[h]));
  const qs = exSorted(m); $('#ex-count').textContent = qs.length.toLocaleString('en-US') + ' question' + (qs.length === 1 ? '' : 's');
  const gap = hs.length >= 2;
  let t = '<div class="table-wrap"><table class="data ex"><thead><tr><th rowspan="2">Question</th><th rowspan="2" class="src">Source</th><th rowspan="2">Document</th>' +
    hs.map(h => '<th colspan="3" class="grp">'+sw(h)+hl(h)+'</th>').join('') +
    (gap ? '<th rowspan="2" class="n">Recall gap (pp)</th>' : '') + '</tr><tr>' + hs.map(() => '<th class="n">Recall</th><th class="n">Precision</th><th class="n">Quotes</th>').join('') + '</tr></thead><tbody>';
  const cols = 3 + hs.length * 3 + (gap ? 1 : 0);
  qs.slice(0, ex.limit).forEach(q => { const x = D.questions[q]; const f = fname(x.g[0][0]); const open = ex.open.has(q);
    t += '<tr class="q" data-q="'+esc(q)+'" aria-expanded="'+open+'" tabindex="0"><td class="qid">'+esc(q)+'</td><td class="src">'+esc(SRC[x.s].name)+'</td><td class="doc" title="'+esc(f)+'">'+esc(shortf(f))+'</td>';
    hs.forEach(h => { const v = m.perq[q][h];
      if (!v) { t += '<td class="n" colspan="3">not run</td>'; return; }
      const odd = v[4] && !/^(done|Submitted)$/.test(v[4]) ? ' <span class="note">'+esc(v[4])+'</span>' : '';
      t += '<td class="n">'+pc(v[1])+'</td><td class="n">'+pc(v[0])+'</td><td class="n">'+v[2]+odd+'</td>'; });
    if (gap) { const a = m.perq[q][hs[0]], b = m.perq[q][hs[1]];
      t += '<td class="n">'+(a && b && a[1] != null && b[1] != null ? ((a[1] - b[1]) * 100 >= 0 ? '+' : '−') + Math.abs((a[1] - b[1]) * 100).toFixed(1) : '–')+'</td>'; }
    t += '</tr>';
    if (open) {
      t += '<tr class="detail"><td colspan="'+cols+'"><div class="detail-inner"><b>'+esc(x.q)+'</b><div class="detail-grid"><div class="rrefs"><h4>Reference spans</h4>'+refList(q)+'</div>' +
        hs.map(h => { const v = m.perq[q][h]; const sp = v ? v[3] : [];
          return '<div><h4>'+sw(h)+hl(h)+'</h4>'+(sp.length ? '<ul class="spanlist">'+sp.map(s => spanItem(s, false)).join('')+'</ul>' : '<p class="note">No quote could be placed in the documents.</p>')+'</div>'; }).join('') +
        '</div>' + (D.sample.includes(q) ? '<p class="note"><a href="#m='+encodeURIComponent(ex.model)+'&q='+encodeURIComponent(q)+'">Open the trajectory replay for this question</a></p>' : '') + '</div></td></tr>';
    } });
  t += '</tbody></table></div>';
  if (qs.length > ex.limit) t += '<button class="ex-more" type="button" id="ex-more">Show '+Math.min(100, qs.length - ex.limit)+' more of '+(qs.length - ex.limit).toLocaleString('en-US')+'</button>';
  box.innerHTML = t;
  box.querySelectorAll('tr.q').forEach(r => { const go = () => { const q = r.dataset.q; ex.open.has(q) ? ex.open.delete(q) : ex.open.add(q); exRender(); };
    r.onclick = go; r.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }; });
  const more = $('#ex-more'); if (more) more.onclick = () => { ex.limit += 100; exRender(); };
}
function exInit(){
  const sel = $('#ex-model'); modelSelect(sel, MODELS, v => { ex.model = v; ex.open.clear(); exRender(); });
  chips($('#ex-chips'), s => { ex.source = s; ex.limit = 50; exRender(); });
  const sort = $('#ex-sort'); const opts = [['order', 'Benchmark order']];
  if (HK.length >= 2) opts.push(['gap+', 'Largest recall gap, '+SHORT[HK[0]]+' ahead'], ['gap-', 'Largest recall gap, '+SHORT[HK[1]]+' ahead']);
  HK.forEach(h => opts.push(['r:'+h, SHORT[h]+' recall, high to low'], ['p:'+h, SHORT[h]+' precision, high to low']));
  opts.forEach(([v, l]) => { const o = document.createElement('option'); o.value = v; o.textContent = l; sort.appendChild(o); });
  sort.onchange = () => { ex.sort = sort.value; exRender(); };
  exRender();
}

// ---------------- replays
const RM = MODELS.filter(m => D.replays[m.model] && Object.keys(D.replays[m.model]).length);
const rv = {model: RM[0] && RM[0].model, source: 'all', key: null};
function readHash(){ const h = new URLSearchParams(location.hash.slice(1)); if (h.get('m') && D.replays[h.get('m')]) rv.model = h.get('m');
  if (h.get('q')) rv.key = h.get('q'); return h.has('q'); }
function writeHash(){ if (rv.key) history.replaceState(null, '', '#m=' + encodeURIComponent(rv.model) + '&q=' + encodeURIComponent(rv.key)); }
function rvList(){
  const list = $('#rv-list'), rep = D.replays[rv.model] || {};
  const keys = D.sample.filter(q => rep[q] && (rv.source === 'all' || D.questions[q].s === rv.source));
  $('#rv-count').textContent = keys.length + ' question' + (keys.length === 1 ? '' : 's');
  if (!keys.includes(rv.key)) rv.key = keys[0] || null;
  list.innerHTML = '';
  keys.forEach(k => { const q = D.questions[k], b = document.createElement('button'); b.type = 'button';
    const marks = HK.filter(h => rep[k][h]).map(h => '<span class="mk '+CLS[h]+'" title="'+esc(SHORT[h])+': recall '+pc(rep[k][h].r)+'">R '+(rep[k][h].r == null ? '–' : Math.round(rep[k][h].r * 100) + '%')+'</span>').join('');
    b.innerHTML = '<span class="qtext"><span class="qid">'+esc(k)+'</span>'+esc(q.q.slice(0, 96))+(q.q.length > 96 ? '…' : '')+'</span><span class="marks">'+marks+'</span>';
    b.setAttribute('aria-current', k === rv.key); b.onclick = () => { rv.key = k; writeHash(); rvList(); }; list.appendChild(b); });
  rvMain();
}
function stepHtml(s){ const lbl = ({think: 'Model', call: 'Tool call', result: 'Result', harness: 'Harness', user: 'User'}[s.k] || s.k) + (s.l ? ' · ' + s.l : '');
  const body = (s.k === 'call' || s.k === 'result') ? '<pre>'+wh(s.t)+'</pre>' : wh(s.t);
  return '<li class="rstep '+esc(s.k)+'"><span class="lbl">'+esc(lbl)+'</span>'+body+'</li>'; }
function laneHtml(h, x){
  if (!x) return '<section class="lane '+CLS[h]+'"><header><span>'+hl(h)+'</span></header><p class="note" style="padding:0 14px">Not run for this model.</p></section>';
  const calls = x.steps.filter(s => s.k === 'call').length;
  const secs = x.secs != null ? ' · ' + Math.round(x.secs) + ' s' : '';
  const placed = x.spans.length ? '<ul class="spanlist">' + x.spans.map(s => spanItem(s, true)).join('') + '</ul>' : '<p class="note">No quote could be placed in the documents.</p>';
  const unpl = x.unplaced.length ? '<details><summary>Unplaced quotes ('+x.unplaced.length+')</summary><ul class="spanlist">' +
    x.unplaced.map(u => '<li><code>'+esc(u.file || 'no file named')+'</code><blockquote>'+wh(u.t)+'</blockquote></li>').join('') + '</ul></details>' : '';
  return '<section class="lane '+CLS[h]+'"><header><span>'+hl(h)+'</span><span class="stat">'+calls+' tool call'+(calls === 1 ? '' : 's')+secs+'</span></header>' +
    '<ol class="rsteps">'+(x.steps.map(stepHtml).join('') || '<li class="note">The harness stopped before the model replied.</li>')+'</ol>' +
    '<div class="final"><div class="scores">Recall '+pc(x.r)+' · Precision '+pc(x.p)+'</div>' +
    '<div class="note">'+x.quotes+' quote'+(x.quotes === 1 ? '' : 's')+' given, '+x.unplaced.length+' unplaced · status '+esc(x.status)+(x.over ? ' · truncated to the '+n0(D.budget)+'-character budget' : '')+'</div>' +
    '<div class="note">'+n0(x.chars)+' characters placed, '+n0(x.overlap)+' of them inside the reference spans</div>' + placed + unpl + '</div></section>'; }
function rvMain(){
  const main = $('#rv-main');
  if (!rv.key) { main.innerHTML = '<p class="note">No replays for this selection.</p>'; return; }
  const q = D.questions[rv.key], r = D.replays[rv.model][rv.key];
  main.innerHTML = '<div class="rv-q"><p class="kicker">'+esc(SRC[q.s].name)+' · '+esc(rv.key)+'</p><p><b>'+esc(q.q)+'</b></p>' +
    '<div class="rrefs"><h4>Reference spans</h4>'+refList(rv.key)+'</div></div>' +
    '<div class="rv-cols">' + HK.filter(h => HS.length <= 2 || r[h]).map(h => laneHtml(h, r[h])).join('') + '</div>'; }
function rvInit(){
  if (!RM.length) { $('#rv-main').innerHTML = '<p class="note">No replays available.</p>'; return; }
  const sel = $('#rv-model'); modelSelect(sel, RM, v => { rv.model = v; rvList(); writeHash(); });
  chips($('#rv-chips'), s => { rv.source = s; rvList(); });
  const linked = readHash(); sel.value = rv.model; rvList();
  if (linked) document.getElementById('replays').scrollIntoView();
  addEventListener('hashchange', () => { if (readHash()) { sel.value = rv.model; rvList(); document.getElementById('replays').scrollIntoView(); } });
}
exInit(); rvInit();
if (location.hash && !location.hash.includes('=')) reveal(decodeURIComponent(location.hash.slice(1)));
"""


def build(data_path: Path, out: Path) -> None:
    data = json.loads(data_path.read_text(encoding="utf-8"))
    models, sources, total = data["models"], data["sources"], data["questions_total"]
    SHORT.clear()
    SHORT.update({h["key"]: h["short"] for h in data["harnesses"]})
    done = [m for m in models if m["status"] != "pending"]
    pending = [m for m in models if m["status"] == "pending"]
    cls = {h["key"]: f"h{min(i, 3)}" for i, h in enumerate(data["harnesses"])}
    A, B = hl("ours"), hl("mini")
    values = [v for m in done for s in m["harnesses"].values() for v in (s["precision"], s["recall"]) if v is not None]
    base = data.get("baseline")
    scale = nice_max(max(values + ([base["precision"], base["recall"]] if base else []) + [0.01]) * 1.08)
    text_names = " and ".join(s["dataset"] for s in sources if s["text_shown"])
    hidden_names = " and ".join(s["dataset"] for s in sources if not s["text_shown"])
    sample_n = len(data["sample"])
    rule = data.get("sample_rule") or {}

    banner = ""
    if data.get("test_data"):
        banner = ('<p class="banner"><b>Test data.</b> The numbers below come from a scripted stand-in model that gives the '
                  'same answer to every question, on a small subset of the questions; they test the page and the scoring and '
                  'say nothing about either harness.</p>')
    legend = ("".join(f'<span><i class="{cls[h["key"]]}"></i>{hfull(h)}</span>' for h in data["harnesses"])
              + ('<span><i class="dash"></i>BM25 baseline (no language model)</span>' if base else ""))

    # Table numbers: 1 models, 2 controlled conditions, then one per model, then behavior, then outcomes.
    first_table = 3
    per_model, n = [], first_table
    for m in models:
        if m["status"] == "pending":
            per_model.append(f'<h3>{esc(m["label"])}</h3>{results_table(data, m, cls)}')
            continue
        per_model.append(
            f'<h3 id="results-{n}">{esc(m["label"])}</h3>'
            + caption(n, f"Results with {esc(m['label'])}: precision and recall on all {total:,} questions and per source "
                         "(P / R), with the number of answered questions; the BM25 row is the same for every model.")
            + results_table(data, m, cls) + model_note(data, m) + diff_items(m))
        n += 1
    last_table = n - 1
    work_no, end_no = n, n + 1
    tables_ref = (f"Tables {first_table} to {last_table}" if last_table > first_table
                  else f"Table {first_table}" if last_table == first_table else "")

    src_items = [f"{esc(s['name'])}: {s['questions']} questions over {plural(s['documents'], 'document')}, from {esc(s['dataset'])}"
                 f"{' ' + citep(DATASET_REF[s['dataset']]) if s['dataset'] in DATASET_REF else ''}." for s in sources]
    model_list = words(f"{esc(m['label'])}{' ' + citep(MODEL_REF[m['model']]) if m.get('model') in MODEL_REF else ''}"
                       for m in done) if done else ""
    f0 = (done[0].get("forced") or {}) if done else {}
    decoding = ", ".join(x for x in (f"temperature {f0['temperature']}" if "temperature" in f0 else "",
                                     f"at most {f0['max_tokens']:,} output tokens" if "max_tokens" in f0 else "") if x)
    shards = {len(m.get("shards") or []) for m in done}
    run_items = [f"Each answer was limited to {data['budget']:,} characters of quoted text, the budget of the BM25 baseline "
                 '(<a href="#bm25">BM25 baseline</a>).',
                 f"We ran every configuration once over all {total:,} questions."]
    if len(shards) == 1 and min(shards) > 1:
        run_items.append(f"A run was split into {nword(next(iter(shards)))} shards, submitted as separate cluster jobs.")
    run_items += [SHARD_NOTES[m["model"]] for m in done if m.get("model") in SHARD_NOTES]
    reps = f"{esc(done[0]['label'])}" if len(done) == 1 else "each model"
    added = [m for m in done if m.get("model") in S6_MODELS]
    commit = (f" (commit <code>{esc(str(data.get('upstream_commit'))[:7])}</code>)" if data.get("upstream_commit") else "")
    near_note = (" In the summary, a difference of less than 1 pp from the baseline counts as a match." if bm25_near(data) else "")

    setup = (
        '<h3 id="question">Research question</h3>'
        + ul(["A language-model agent consists of a model and a harness: the prompt, the tools, the loop that executes tool "
              "calls, and the checks applied to the answer.",
              "Comparisons between agent systems often change the model and the harness together, so a difference in scores "
              "cannot be attributed to either one.",
              "We fixed the model, its decoding parameters, the documents and the scorer, and varied only the harness.",
              "Research question: under these conditions, does the harness change how much of the relevant text an agent retrieves?",
              'A <a href="harness-benchmark.html">previous evaluation</a> of the same two harnesses used 62 questions from a '
              "course assignment; here the questions, reference spans and scorer come from the benchmark authors, so the "
              "results can be checked independently."])
        + '<h3 id="benchmark">Benchmark</h3>'
        + f"<p>LegalBench-RAG {citep('pipitone2024')} builds retrieval questions from four legal datasets; each question names "
          "one document and comes with one or more reference spans, given as character offsets into that document. We used "
          f"LegalBench-RAG-mini, the published selection of {total:,} questions, in the authors' original order:</p>"
        + ul(src_items)
        + '<h3 id="systems">Systems</h3>'
        + ul(["Both systems received the authors' question inside identical instructions and returned their quotes in the "
              "same format; everything else that a harness controls was left as each system defines it.",
              f"{A}: we removed the components specific to the course scenario, such as the email tools and memory.",
              f"{A}: the course caps document-tool output at 5,600 tokens per conversation, which suits its 24 short documents; "
              "one merger agreement in this benchmark contains about 810,000 characters, so we removed the cap.",
              f"{B} {citep('minisweagent2026')} comes from the SWE-agent project {citep('yang2024')}; its default configuration "
              "was written for software-engineering tasks."])
        + '<h3 id="models">Models and serving</h3>'
        + ul([f"We evaluated {nword(len(done))} open-weight model{'s' if len(done) != 1 else ''}: {model_list}." if done else "",
              (f'The last {nword(len(added))} were added in a <a href="../research/#recent-open-weight-models">later '
               'study</a> under the same protocol.' if added and len(added) < len(done) else ""),
              f"Each model was served by its own llama.cpp server {citep('ggml2023')} on one node of the Stanford FarmShare "
              f"cluster with two NVIDIA L40S GPUs, {builds_text(done)}."
              + (" Each model was served by one build for both harnesses. The later build was used because llama.cpp "
                 "added support for Qwen4 after build b12949." if len({build_of(m) for m in done}) > 1
                 and any(m.get("model") == "qwen/qwen4-35b-a3b" for m in done) else ""),
              "To fit in GPU memory, the weights were quantized to 8 or 4 bits (Table 1).",
              f"Both harnesses sent every request through a metering proxy, which logged each call and overwrote the decoding "
              f"parameters: {decoding}, plus the reasoning setting of the model."])
        + caption(1, "Models and serving configuration. The reasoning setting is passed to the model's chat template and is "
                     "the same for both harnesses.")
        + models_table(data)
        + '<h3 id="conditions">Controlled conditions and runs</h3>'
        + ul(run_items)
        + caption(2, "Conditions held constant across harnesses, how each was enforced, and the recorded value.")
        + held_equal(data))

    metrics = (
        '<h3 id="prf">Character-level precision and recall</h3>'
        + ul(["For a question <i>q</i>, <i>G<sub>q</sub></i> is the set of characters covered by its reference spans and "
              "<i>A<sub>q</sub></i> the set covered by the spans placed from the answer, each character identified by its "
              "document and offset.",
              f"Following {citet('pipitone2024')}, recall is |<i>A<sub>q</sub></i> ∩ <i>G<sub>q</sub></i>| / |<i>G<sub>q</sub></i>| "
              "and precision is |<i>A<sub>q</sub></i> ∩ <i>G<sub>q</sub></i>| / |<i>A<sub>q</sub></i>|.",
              "A question without a placed quote scores zero on both.",
              "We averaged each metric over the questions of a source, then over the four sources with equal weight, as the "
              "original paper does.",
              "A question counts as <i>answered</i> when at least one of its quotes is placed."])
        + '<h3 id="placement">Quote placement</h3>'
        + ul(["One set of matching rules, shared by both harnesses, maps every quote (paired with a file name) to a character span.",
              "The matcher accepts small differences in whitespace, punctuation and letter case, and splits a quote that "
              "contains an ellipsis into its parts.",
              "If the named file does not contain the quote, we searched the other files and kept the quote only when exactly "
              "one file contains it.",
              f"Spans beyond the {data['budget']:,}-character budget are truncated, and the authors' unmodified scoring code{commit} "
              "then computes precision and recall.",
              "Applied to the BM25 passages, this pipeline reproduces the published baseline exactly.",
              "A quote that cannot be mapped to a span is called <i>unplaced</i> and scores zero."])
        + '<h3 id="bm25">BM25 baseline</h3>'
        + f"<p>As a reference point without a language model, we report the baseline published with the benchmark, which "
          f"uses BM25 {citep('robertson2009')}: it ranks passages of the documents, with file names included, and returns the "
          f"four highest-scoring 512-character passages, the same {data['budget']:,}-character budget that the harnesses "
          f"receive.{near_note}</p>"
        + '<h3 id="stats">Statistical analysis</h3>'
        + ul([f"Both harnesses answered the same questions, so we compared them with paired differences: per question, the "
              f"difference in precision and in recall ({A} minus {B}), aggregated with the same source weights as the metrics.",
              "Differences are given in percentage points (pp).",
              f"We estimated 95% confidence intervals (CI) with a stratified cluster bootstrap {citep('efron1993')}: within "
              "each source, documents are resampled with replacement together with all of their questions, and the weighted "
              "mean difference is recomputed.",
              "We drew 3,000 resamples with a fixed seed (174) and report the percentile interval, the 2.5th and 97.5th "
              "percentiles of the resampled means.",
              "Resampling documents rather than single questions accounts for the correlation between questions about the "
              "same document.",
              "The intervals describe uncertainty from the choice of questions and documents; they do not include variation "
              'between repeated runs (<a href="#limitations">Limitations</a>).']))

    results = (
        ul(['<a href="#figure-1">Figure 1</a> shows recall and precision for every model and harness.',
            f"{tables_ref} report precision and recall on all questions and per source, with the number of answered "
            "questions; each table is followed by the paired differences between the harnesses." if tables_ref else "",
            f"Table {work_no} describes how the harnesses behaved on each question."])
        + "".join(per_model)
        + f'<h3 id="behavior">Behavior and cost</h3>'
        + caption(work_no, f"Behavior and cost per question for each model and harness. Answered: questions with at least one "
                           "placed quote. Unplaced quotes could not be located in any document, even with the tolerances of "
                           f"the matcher, and score zero. Over {data['budget']:,} characters: answers truncated to the budget. "
                           "Format errors are totals per run. The last column, from the proxy log, counts the requests that "
                           "reached the model with the enforced decoding settings.")
        + work_table(data, cls))

    explorer = (
        ul(["The table lists every question that the selected model has run, with the recall and precision of each harness "
            "and the number of quotes it gave.",
            "Selecting a row shows the reference spans next to the spans that each harness placed.",
            f'Document text is shown only for {esc(text_names)} (<a href="#licenses">Data sources and licenses</a>).'])
        + '<div class="rv-controls"><select id="ex-model" aria-label="Model"></select>'
          '<div class="chips" id="ex-chips" role="group" aria-label="Source"></div>'
          '<select id="ex-sort" aria-label="Sort order"></select><span class="note" id="ex-count"></span></div>'
          '<div id="ex-table"></div>')

    reproduce = (
        ul([f'The benchmark code, the run configuration and the data behind this page are in <a href="{CODE_URL}">'
            "products/agent-studio/benchmark</a>.",
            "The commands below run one model (Gemma 4 31B) in eight shards, score the outputs and rebuild this page.",
            "Scoring needs the reference spans, so it runs on a different machine from the harnesses."])
        + '<pre class="code">sbatch farmshare/benchmark_job.sbatch gemma 1 --suite legal --legal-dir LEGAL_DIR --shard 1/8   # and 2/8 to 8/8\n'
          'python legal_score.py RUN_DIR_1 ... RUN_DIR_8 --out legal_scores.json       # where the reference ranges are\n'
          'python build_legal_demo.py RUN_DIR_1 ... RUN_DIR_8 --scores legal_scores.json\n'
          'python3 site/legal_benchmark.py</pre>'
        + ul(["The released results file records, for every run, the model, the weights file, the decoding settings and the "
              "limits shown in Tables 1 and 2.",
              "Each job also writes the llama.cpp build to its log"
              + (f" ({builds_text(done)}); for the models added in the later study, the build is also part of the serving "
                 "configuration in the results file." if added else "; the build is not part of the results file.")])
        + '<h3 id="licenses">Data sources and licenses</h3>'
        + ul([f'LegalBench-RAG is described in {citet("pipitone2024")}, and its <a href="{UPSTREAM}">code</a> is public; it is '
              f"built from PrivacyQA {citep('ravichander2019')}, ContractNLI {citep('koreeda2021')}, MAUD {citep('wang2023')} "
              f"and CUAD {citep('hendrycks2021')}.",
              f"We display document text only for {esc(text_names)}, which are released under CC BY 4.0.",
              f"For {esc(hidden_names)} we display only file names and character offsets next to the scores, and the replays "
              "replace their text with a dashed marker.",
              f"{B} is released by the SWE-agent team under the MIT license.",
              f"Data generated {esc(data.get('generated', ''))}."]))

    n_done = len(done)
    body = f"""
<main id="content">
<header class="mast">
  <p class="kicker">Evaluation report</p>
  <h1>Harness effect on legal evidence retrieval</h1>
  <p class="paper-title">{TITLE}</p>
  <p class="lede">{lede(data)}</p>
  {banner}
  <div class="links-row"><a class="action" href="#replays">View the replays <span aria-hidden="true">→</span></a><a class="text-link" href="#report">Method and full report <span aria-hidden="true">→</span></a><a class="text-link" href="{CODE_URL}">Benchmark code <span aria-hidden="true">→</span></a><a class="text-link" href="../research/#legal-evidence-retrieval">All studies <span aria-hidden="true">→</span></a></div>
</header>

<section class="results" aria-labelledby="results-h">
  <h2 id="results-h">Results</h2>
  <p class="results-intro">Precision is the share of quoted text that lies inside the reference passages. Recall is the share of reference text that was quoted. Both are character-level scores from the benchmark authors' scorer. Differences are in percentage points (pp), {A} minus {B}.</p>
  {headline(data)}
</section>

<section><div class="w">
  <h2>Precision and recall by model</h2>
  <figure class="figure-card" id="figure-1">
    <div class="legend">{legend}</div>
    <div class="panels"><div class="panel"><h3>Recall</h3>{chart(data, 'recall', cls, scale)}</div><div class="panel"><h3>Precision</h3>{chart(data, 'precision', cls, scale)}</div></div>
    <figcaption>Figure 1. Recall and precision on LegalBench-RAG-mini ({total:,} questions, {plural(n_done, 'model')}{f', {len(pending)} pending' if pending else ''}). The dashed line is the BM25 baseline, which returns the four highest-scoring 512-character passages (the same {data['budget']:,}-character budget).</figcaption>
  </figure>
  {figure_points(data)}
</div></section>

<section><div class="w">
  <h2>What we compared</h2>
  {compare_cards(data)}
</div></section>

<section id="replays"><div class="w">
  <h2>Replays</h2>
  <p class="section-intro">The steps of both harnesses side by side, from the first model message to the scored answer, for a fixed sample of {sample_n} questions (up to {rule.get('per_source', 6)} per source, drawn at random with seed {rule.get('seed', 174)}). The same questions are used for {reps}. Long outputs are shortened and long step lists scroll. Text from {esc(hidden_names)} documents is replaced by a dashed marker. Scores for all {total:,} questions are in the <a href="#questions">per-question table</a>.</p>
  <div class="rv-controls">
    <select id="rv-model" aria-label="Model"></select>
    <div class="chips" id="rv-chips" role="group" aria-label="Source"></div>
    <span class="note" id="rv-count"></span>
  </div>
  <div class="rv"><nav class="rv-list" id="rv-list" aria-label="Questions"></nav><div class="rv-main" id="rv-main"></div></div>
</div></section>

<section class="details" id="report" aria-labelledby="report-h">
  <h2 id="report-h">Method and full report</h2>
  <p>Setup, statistics, all tables and the limitations, in the order of a paper.</p>
  {more("setup", "Setup: benchmark, systems and models", setup)}
  {more("metrics", "Metrics and statistical analysis", metrics)}
  {more("results", "Full results by model", results)}
  {more("analysis", "Analysis", analysis(data, cls, end_no, work_no, first_table, last_table))}
  {more("limitations", "Limitations", limitations(data))}
  {more("questions", f"Per-question results ({total:,} questions)", explorer)}
  {more("reproduce", "Reproducibility and licenses", reproduce)}
  {more("references", "References", references_html())}
</section>
</main>
{footer('../')}"""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    links = json.dumps(LINKS).replace("</", "<\\/")
    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Legal Evidence Retrieval · Local AI Lab</title>\n"
            f"<meta name=\"description\" content=\"An evaluation of two agent harnesses, Agent Studio and mini-swe-agent, on LegalBench-RAG-mini ({total} questions) "
            "with the same open-weight models: character-level precision and recall from the authors' scorer, paired bootstrap intervals, "
            "per-question results and trajectory replays.\">\n"
            f"<link rel=\"stylesheet\" href=\"../lab.css\">{stylesheet('../')}\n<style>{CSS}</style>\n</head>\n"
            f"<body id=\"top\"><a class=\"skip\" href=\"#content\">Skip to content</a>{navigation('../', 'research')}{body}\n"
            f"<script type=\"application/json\" id=\"bench-data\">{payload}</script>\n"
            f"<script>const LINKS = {links};{JS}</script>\n</body>\n</html>\n")
    names = {n for n in (Path.home().name, getpass.getuser()) if len(n) >= 4}
    leaks = USER_PATH.findall(page) + [n for n in names
                                       if re.search(r"(?<![A-Za-z])" + re.escape(n) + r"(?![A-Za-z])", page, re.I)]
    if leaks:
        raise SystemExit(f"refusing to write: user paths or names in the page data: {sorted(set(leaks))[:5]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(done)} model(s) with results, {len(pending)} pending)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    build(a.data, a.out)
