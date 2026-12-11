"""Build the results page for the legal harness benchmark (Agent Studio compared with mini-swe-agent
on LegalBench-RAG-mini).

    python3 site/legal_benchmark.py [--data PATH] [--out PATH]

Reads the compact file written by the benchmark's build_legal_demo.py (default:
products/agent-studio/benchmark/legal_benchmark.json) and writes a self-contained page (default:
docs/products/legal-benchmark.html) laid out like the method and results sections of a paper: abstract,
principal findings, experimental setup, metrics and statistics, results per model with the BM25 baseline
and the paired differences, an analysis of failure modes, limitations, reproducibility, references, and two
appendices (a per-question explorer and side-by-side replays of a fixed sample). Models marked pending in
the data are shown as pending. Every sentence that states a result is computed from the data file.
"""
from __future__ import annotations

import argparse
import getpass
import html
import json
import re
from pathlib import Path

from lab_navigation import navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
CODE_URL = "https://github.com/shivamkalakaar/local-ai-lab-agents/tree/main/products/agent-studio/benchmark"
DATA = ROOT / "products" / "agent-studio" / "benchmark" / "legal_benchmark.json"
OUT = ROOT / "docs" / "products" / "legal-benchmark.html"
PAPER = "https://arxiv.org/abs/2408.10343"
UPSTREAM = "https://github.com/zeroentropy-ai/legalbenchrag"
# The Gemma run of 2026-12-08: the first job for shard 8 ran out of memory (that folder is not used).
SHARD_NOTE = (" For Gemma 4 31B, the first attempt at shard 8 stopped when the job ran out of memory. We repeated that "
              "shard with the same settings and more memory, and only the repeated attempt is used.")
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
    "openai2025": ("OpenAI", "2025", "OpenAI. 2025. gpt-oss-120b &amp; gpt-oss-20b Model Card. arXiv:2508.10925.",
                   "https://arxiv.org/abs/2508.10925"),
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
             "openai/gpt-oss-120b": "openai2025"}
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def esc(x) -> str:
    return html.escape(str(x))


def pc(x, digits=1) -> str:
    return "–" if x is None else f"{x * 100:.{digits}f}%"


def pp(x) -> str:
    return "–" if x is None else f"{x * 100:+.1f}"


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


# ------------------------------------------------------------------ chart

def nice_max(v) -> float:
    for top in (0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        if v <= top:
            return top
    return 1.0


def chart(data, metric, cls, scale) -> str:
    """Horizontal bars in HTML (they reflow on phones), one group per model, BM25 as a dashed line."""
    base = data["baseline"]
    ticks = [scale * i / 4 for i in range(5)]
    grid = ",".join(f"linear-gradient(var(--line),var(--line)) {100 * t / scale:.2f}% 0/1px 100% no-repeat" for t in ticks)
    axis = ('<div class="caxis" aria-hidden="true"><span></span><div class="ticks">'
            + "".join(f'<span style="left:{100 * t / scale:.2f}%">{t * 100:.0f}%</span>' for t in ticks) + "</div></div>")
    ref = (f'<span class="refline" style="left:{100 * base[metric] / scale:.2f}%"></span>' if base else "")
    groups = []
    for m in data["models"]:
        label = f'<div class="clabel"><b>{esc(m["label"])}</b><span>{esc(meta_line(m))}</span></div>'
        if m["status"] == "pending":
            groups.append(f'<div class="cgroup">{label}<div class="cbars"><span class="note">Run pending</span></div></div>')
            continue
        bars = []
        for h in data["harnesses"]:
            s = m["harnesses"].get(h["key"])
            if not s:
                continue
            v = s.get(metric)
            if v is None:
                bars.append(f'<div class="brow {cls[h["key"]]}"><div class="track"></div><span class="val">not scored</span></div>')
                continue
            tip = (f"{h['short']} · {m['label']}|Recall {pc(s['recall'])} · precision {pc(s['precision'])}|"
                   f"Answered {s['answered']:,} of {data['questions_total']:,} questions (at least one placed quote)")
            bars.append(f'<div class="brow {cls[h["key"]]}" tabindex="0" data-tip="{esc(tip)}" '
                        f'aria-label="{esc(h["short"])}: {metric} {pc(v)}">'
                        f'<div class="track" style="background:{grid}"><span class="mark" style="width:{max(0.6, 100 * v / scale):.2f}%"></span>{ref}</div>'
                        f'<span class="val">{pc(v)}</span></div>')
        groups.append(f'<div class="cgroup">{label}<div class="cbars">{"".join(bars)}</div></div>')
    return (f'<div class="chart"><p class="sr">{metric.title()} by model and harness. The dashed line marks the BM25 baseline.</p>'
            + axis + "".join(groups) + "</div>")


# ------------------------------------------------------------------ tables

def source_cells(by_source, sources) -> str:
    out = []
    for s in sources:
        v = (by_source or {}).get(s["key"]) or {}
        out.append(f'<td class="num">{pc(v.get("precision"))} / {pc(v.get("recall"))}</td>')
    return "".join(out)


def results_table(data, m, cls) -> str:
    sources, total = data["sources"], data["questions_total"]
    head = ("<tr><th>Harness</th><th>Precision</th><th>Recall</th><th>Answered</th>"
            + "".join(f"<th>{esc(s['name'])}<br><span class='thsub'>P / R</span></th>" for s in sources) + "</tr>")
    if m["status"] == "pending":  # a plain note: a table with no rows would scroll sideways on phones
        return '<p class="note">Run in progress. Results will be added when it completes.</p>'
    body = []
    for h in data["harnesses"]:
        s = m["harnesses"].get(h["key"])
        if not s:
            continue
        body.append(f'<tr><td><span class="sw {cls[h["key"]]}"></span>{esc(h["name"])}</td>'
                    f'<td class="num"><b>{pc(s["precision"])}</b></td><td class="num"><b>{pc(s["recall"])}</b></td>'
                    f'<td class="num">{s["answered"]:,} of {total:,}</td>{source_cells(s["by_source"], sources)}</tr>')
    b = data.get("baseline")
    if b and m["status"] != "pending":
        body.append(f'<tr class="ref"><td><span class="sw bm25"></span>BM25 baseline (no language model)</td><td class="num">{pc(b["precision"])}</td>'
                    f'<td class="num">{pc(b["recall"])}</td><td class="num">{(b.get("answered") or total):,} of {total:,}</td>'
                    f'{source_cells(b["by_source"], sources)}</tr>')
    return f'<div class="tbl"><table class="res">{head}{"".join(body)}</table></div>'


def model_note(data, m) -> str:
    total = data["questions_total"]
    notes = []
    if m["status"] == "partial":
        notes.append(f"Partial run: {m['ran']:,} of {total:,} questions completed. Questions not yet run are scored as zero.")
    if m["status"] != "pending" and not m.get("scored"):
        notes.append("Not yet scored (legal_score.py has not been run on its output folders).")
    if m.get("scores_stale"):
        notes.append("The scores do not yet cover every output folder of this model.")
    if m["status"] != "pending":
        notes.append(f"Serving configuration: {esc(m.get('served_by'))}. Run {m.get('run', 1)}, merged from "
                     f"{plural(len(m.get('folders', [])), 'output folder')}.")
    return f'<p class="note">{" ".join(notes)}</p>' if notes else ""


def diff_sentences(data, m) -> str:
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    what = {"recall": ("recovered more of the reference text", "Recall"),
            "precision": ("placed a larger share of its quoted text inside the reference spans", "Precision")}
    items = []
    for d in sorted(m.get("diffs", []), key=lambda x: (x["a"], x["b"], x["metric"] != "recall")):
        a, b = short.get(d["a"], d["a"]), short.get(d["b"], d["b"])
        if d["diff"] is None or d["lo"] is None:
            continue
        head = (f"<b>{what[d['metric']][1]}:</b> {esc(a)} minus {esc(b)} is {pp(d['diff'])} pp "
                f"(95% CI {pp(d['lo'])} to {pp(d['hi'])}).")
        if d["lo"] > 0:
            tail = f" The interval lies entirely above zero: on this question set, {esc(a)} {what[d['metric']][0]}."
        elif d["hi"] < 0:
            tail = f" The interval lies entirely below zero: on this question set, {esc(b)} {what[d['metric']][0]}."
        else:
            tail = " The interval contains zero, so this run does not establish a difference."
        items.append(f"<li>{head}{tail}</li>")
    return "<ul class='diffs'>" + "".join(items) + "</ul>" if items else ""


def findings(data) -> str:
    """The principal findings, read from the data: which harness scored higher with each finished model."""
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    base, items = data.get("baseline"), []
    for m in data["models"]:
        hs = m.get("harnesses") or {}
        if m["status"] == "pending" or "ours" not in hs or "mini" not in hs:
            continue
        o, i = hs["ours"], hs["mini"]
        if None in (o["precision"], o["recall"], i["precision"], i["recall"]):
            continue
        ahead = {k: ("mini" if i[k] > o[k] else "ours" if o[k] > i[k] else None) for k in ("precision", "recall")}
        if ahead["precision"] == ahead["recall"] and ahead["recall"]:
            w = ahead["recall"]
            l = "ours" if w == "mini" else "mini"
            s = (f"With {esc(m['label'])}, <b>{esc(short[w])} obtained higher precision and recall than {esc(short[l])}</b>: "
                 f"precision {pc(hs[w]['precision'])} vs. {pc(hs[l]['precision'])}, recall "
                 f"{pc(hs[w]['recall'])} vs. {pc(hs[l]['recall'])}.")
        else:
            s = (f"With {esc(m['label'])}, precision was {pc(o['precision'])} for {esc(short['ours'])} and "
                 f"{pc(i['precision'])} for {esc(short['mini'])}, and recall was {pc(o['recall'])} and {pc(i['recall'])}.")
        ds = [d for d in m.get("diffs", []) if d["a"] == "ours" and d["b"] == "mini" and d["lo"] is not None]
        below = [d["metric"] for d in ds if d["hi"] < 0]
        above = [d["metric"] for d in ds if d["lo"] > 0]
        for side, ms in (("mini", below), ("ours", above)):
            if ms and not (below and above):
                gaps = ("Both paired 95% confidence intervals exclude zero" if len(ms) == 2
                        else f"The paired 95% confidence interval for {ms[0]} excludes zero")
                s += f" {gaps} in favor of {esc(short[side])}."
        items.append(f"<li>{s}</li>")
        items += unplaced_finding(m, short)
    # "Above" BM25 means at least one percentage point higher; a smaller gap is reported as a match.
    scored = [(m["label"], k, s) for m in data["models"] if m["status"] != "pending" for k, s in (m.get("harnesses") or {}).items()
              if k in ("ours", "mini") and s["precision"] is not None and s["recall"] is not None]
    near = [(label, k, metric, s[metric]) for label, k, s in scored for metric in ("recall", "precision")
            if base and s[metric] - base[metric] < 0.01]
    if base and items and not near:
        every = "With every model, both harnesses" if len(scored) > 2 else "Both harnesses"
        items.append(f"<li>{every} exceeded the BM25 baseline, which uses no language model, by at least 1 pp on both metrics "
                     f"(BM25 recall {pc(base['recall'])}, precision {pc(base['precision'])}).</li>")
    elif base and items:
        how = words(f"{esc(short[k])} with {esc(label)}, which {'matched' if v > base[metric] - 0.01 else 'fell below'} it "
                    f"on {metric} ({pc(v)} vs. {pc(base[metric])})" for label, k, metric, v in near)
        items.append(f"<li>The BM25 baseline, which uses no language model, obtained recall {pc(base['recall'])} and precision "
                     f"{pc(base['precision'])}. Every configuration exceeded it by at least 1 pp on both metrics, except {how}. "
                     "We count a difference of less than 1 pp as a match.</li>")
    pending = [m["label"] for m in data["models"] if m["status"] == "pending"]
    if pending:
        items.append(f"<li>Results for {esc(words(pending))} are pending.</li>")
    if not items:
        return ""
    head = "Principal findings (preliminary)" if pending else "Principal findings"
    return f'<div class="findings"><p class="eyebrow">{head}</p><ul>{"".join(items)}</ul></div>'


def unplaced_shares(hs) -> dict:
    return {k: hs[k]["work"]["unplaced"] / hs[k]["work"]["quotes_total"] for k in ("ours", "mini")
            if k in hs and hs[k]["work"].get("quotes_total")}


def unplaced_finding(m, short) -> list:
    """A finding when one harness's quotes often could not be found in the documents (30% or more, and at least twice the other's)."""
    hs = m.get("harnesses") or {}
    if "ours" not in hs or "mini" not in hs:
        return []
    share_ = unplaced_shares(hs)
    out = []
    for k, other in (("ours", "mini"), ("mini", "ours")):
        if k in share_ and other in share_ and share_[k] >= 0.3 and share_[k] >= 2 * share_[other]:
            w, o = hs[k]["work"], hs[other]["work"]
            s = (f"<li>With {esc(m['label'])}, {w['unplaced']:,} of the {w['quotes_total']:,} quotes returned by {esc(short[k])} "
                 f"({share_[k]:.0%}) could not be located in the documents, compared with {o['unplaced']:,} of {o['quotes_total']:,} "
                 f"({share_[other]:.0%}) for {esc(short[other])}.")
            qb = w.get("quote_before_result") or {}
            if qb.get("sessions"):
                s += (f" In {qb['sessions']:,} of its {w['ran']:,} questions, {esc(short[k])} wrote a quote in the same message "
                      f"as a tool call, before it had seen that call's result. In {qb['final_reused']:,} of these questions, the "
                      "final answer contained only quotes written in this way.")
            out.append(s + "</li>")
    return out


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


def abstract(data) -> str:
    """The abstract. The result sentences are computed from the data and are left out when their condition does not hold."""
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    names = {h["key"]: h["name"] for h in data["harnesses"]}
    a, b = short.get("ours", "Agent Studio"), short.get("mini", "mini-swe-agent")
    done = [m for m in data["models"] if m["status"] != "pending"]
    ps = pair_stats(data)
    s = ["We study how the agent harness, the software around a language model, affects evidence retrieval when the "
         "model and data are held fixed.",
         f"We compare {esc(a)}, a harness we built for a course assignment, with {esc(names.get('mini', b))}, a minimal "
         f"agent that uses only a bash shell, on the {data['questions_total']:,} questions of LegalBench-RAG-mini "
         f"{citep('pipitone2024')}.",
         "Each question asks for the passages of a legal document that answer it."]
    if done:
        s.append(f"{nword(len(done)).capitalize()} open-weight model{'s' if len(done) != 1 else ''} "
                 f"({esc(words(m['label'] for m in done))}) {'were' if len(done) != 1 else 'was'} self-hosted with llama.cpp, "
                 "and each configuration was run once.")
    s.append("Scoring uses character-level precision and recall from the benchmark authors' code.")
    if ps and all(i[k] > o[k] for _, o, i, _ in ps for k in ("precision", "recall")):
        every = "with every model" if len(ps) > 1 else f"with {esc(ps[0][0]['label'])}"
        excl = all(len(ds) == 2 and all(d["hi"] < 0 for d in ds.values()) for *_, ds in ps)
        s.append(f"{esc(b)} obtained higher precision and recall than {esc(a)} {every}"
                 + (", and every paired 95% confidence interval excludes zero." if excl else "."))
    rec = sorted(((m, ds["recall"]) for m, _, _, ds in ps if "recall" in ds), key=lambda x: abs(x[1]["diff"]))
    if len(rec) >= 2:
        (m1, d1), (m2, d2) = rec[0], rec[-1]
        s.append(f"The recall difference ({esc(a)} minus {esc(b)}) ranged from {pp(d1['diff'])} pp (95% CI "
                 f"{pp(d1['lo'])} to {pp(d1['hi'])}) with {esc(m1['label'])} to {pp(d2['diff'])} pp ({pp(d2['lo'])} to "
                 f"{pp(d2['hi'])}) with {esc(m2['label'])}.")
    elif rec:
        (m1, d1), = rec
        s.append(f"The paired recall difference ({esc(a)} minus {esc(b)}) was {pp(d1['diff'])} pp (95% CI "
                 f"{pp(d1['lo'])} to {pp(d1['hi'])}).")
    for m, o, i, _ in ps:
        sh = unplaced_shares(m["harnesses"])
        for k, other, w in (("ours", "mini", o), ("mini", "ours", i)):
            if k in sh and other in sh and sh[k] >= 0.3 and sh[k] >= 2 * sh[other]:
                t = f"With {esc(m['label'])}, {sh[k]:.0%} of the quotes from {esc(short[k])} could not be located in the documents"
                qb = w["work"].get("quote_before_result") or {}
                if qb.get("sessions"):
                    t += (f", and in {qb['sessions']:,} of {w['work']['ran']:,} questions it wrote quotes before seeing the "
                          "result of a tool call issued in the same message")
                s.append(t + ".")
    return f'<section class="abstract"><h2 id="abstract">Abstract</h2><p>{" ".join(s)}</p></section>'


def run_notes(data) -> str:
    """Limitations read from each finished model's proxy log: model requests that got no reply in time."""
    short = {h["key"]: h["short"] for h in data["harnesses"]}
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
        by = words(f"{n:,} from {esc(short.get(h, h))}" for h, n in sorted(errs.items(), key=lambda kv: -kv[1]) if n)
        s = f"<li>With {esc(m['label'])}, {total:,} of {reqs:,} model requests received no usable response ({by})."
        if kinds and set(kinds) <= {"timeout", "late"}:
            s += " Each exceeded the 600-second response timeout of the harnesses."
            if kinds.get("timeout"):
                s += f" In {kinds['timeout']:,}, the proxy also ended the request at its 900-second limit (HTTP 502)."
            if kinds.get("late"):
                s += f" In {'the other ' if kinds.get('timeout') else ''}{kinds['late']:,}, the response arrived after the harness had stopped waiting."
        elif len(kinds) == 1:
            k = next(iter(kinds))
            s += f" The proxy recorded {'it' if total == 1 else 'all of them'} as {esc(k.upper())} errors."
        elif kinds:
            s += " Error types recorded by the proxy: " + ", ".join(f"{esc(k.upper())} ({v:,})" for k, v in kinds.items()) + "."
        items.append(s + "</li>")
    return "".join(items)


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


def model_notes(data) -> str:
    """Limitations that belong to one model's run: a changed chat template, and answers mini-swe-agent left before its step limit."""
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    items, parts = [], []
    for m in data["models"]:
        if m["status"] == "pending":
            continue
        if "no-role-check" in str(m.get("served_by") or ""):
            items.append(f"<li>{esc(m['label'])} was served with one change to its chat template, the template that converts a "
                         "conversation into the model's input. We removed only its check on the order of messages. That check made "
                         f"the server reject a user message that directly follows tool calls, and {esc(short['mini'])} sends such a "
                         "message after a format error. The rest of the template is the one distributed with the model file, and "
                         "both harnesses used the same template.</li>")
        perq, hs = m.get("perq") or {}, m.get("harnesses") or {}
        # perq rows: [precision, recall, quotes, placed spans, status]
        hit = {q for q, v in perq.items() if v.get("mini") and v["mini"][4] == "LimitsExceeded" and v["mini"][3]}
        if hit and "ours" in hs:
            p, r = source_mean(perq, "mini", hit)
            still = (f", still above {esc(short['ours'])}" if p > hs["ours"]["precision"] and r > hs["ours"]["recall"] else "")
            parts.append(f"{plural(len(hit), 'question')} with {esc(m['label'])} (scoring {'it' if len(hit) == 1 else 'them'} as "
                         f"zero gives {esc(short['mini'])} precision {pc(p)} and recall {pc(r)}{still})")
    if parts:
        ours_hit = sum(1 for m in data["models"] if m["status"] != "pending"
                       for v in (m.get("perq") or {}).values() if v.get("ours") and v["ours"][4] != "done" and v["ours"][3])
        ours_s = ("none of these messages contained a quote that could be placed" if not ours_hit
                  else f"{ours_hit:,} of these messages contained a quote that could be placed, and we scored it")
        items.append(f"<li>{esc(short['mini'])} writes its answer to a file before it submits. When it reached its step limit "
                     f"after writing the file, we still scored the file. This applies to {words(parts)}. "
                     f"{esc(short['ours'])} returns its answer in its final message. When it reaches the step limit, that message "
                     f"reports how far it got, and {ours_s}.</li>")
    return "".join(items)


def work_table(data, cls) -> str:
    rows = []
    for m in data["models"]:
        hs = [h for h in data["harnesses"] if h["key"] in m["harnesses"]]
        for i, h in enumerate(hs):
            w = m["harnesses"][h["key"]]["work"]
            a = (m.get("audit") or {}).get(h["key"])
            same = f'{a["forced_ok"]:,} of {a["requests"]:,}' if a else "–"
            rows.append(
                f"<tr>{f'<td rowspan={len(hs)}><b>' + esc(m['label']) + '</b></td>' if i == 0 else ''}"
                f'<td class="hn"><span class="sw {cls[h["key"]]}"></span>{esc(h["short"])}</td><td class="num">{w["ran"]:,}</td>'
                f'<td class="num">{w["answered"]:,}</td><td class="num">{num(w["quotes"])}</td>'
                f'<td class="num">{w["unplaced"]:,} of {w["quotes_total"]:,}</td><td class="num">{w["over_budget"]:,}</td>'
                f'<td class="num">{num(w["calls"])}</td><td class="num">{w["output_tokens"]:,}</td>'
                f'<td class="num">{num(w["seconds"])}</td><td class="num">{w["format_errors"]:,}</td><td class="num">{same}</td></tr>')
    if not rows:
        return ""
    head = ("<tr><th>Model</th><th>Harness</th><th>Questions run</th><th>Answered</th><th>Quotes per question</th>"
            "<th>Unplaced quotes</th><th>Over 2,048 characters</th><th>Model calls per question</th>"
            "<th>Output tokens per question</th><th>Seconds per question</th><th>Format errors</th><th>Requests with enforced settings</th></tr>")
    return f'<div class="tbl"><table>{head}{"".join(rows)}</table></div>'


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
    rows = "".join(
        f'<tr><td><b>{esc(m["label"])}</b></td><td>{esc(m.get("maker") or "–")}</td><td class="num">{esc(m.get("size") or "–")}</td>'
        f'<td>{esc(quantization(m.get("served_by")))}</td><td><code>{esc(reasoning_setting(m) or "–")}</code></td>'
        f'<td class="wrapany">{esc(m.get("served_by") or "–")}</td></tr>' for m in ms)
    head = ("<tr><th>Model</th><th>Developer</th><th>Parameters</th><th>Quantization</th><th>Reasoning setting</th>"
            "<th>Serving configuration</th></tr>")
    return f'<div class="tbl"><table>{head}{rows}</table></div>'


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
    served = ", ".join(sorted({str(x.get("served_by")) for x in ms})) or "–"
    rows = [
        ("Model and weights", "One llama.cpp server per model on a cluster GPU node. Both harnesses send every request to it.", served),
        ("Decoding", "A metering proxy rewrites every request before it reaches the server.", ", ".join(sampling) or "–"),
        ("Question text", "The authors' question inside identical instructions. Only the last line differs: Agent Studio "
                          "returns the quotes as its final message, and mini-swe-agent writes them to <code>answer.txt</code>.", "Same wording"),
        ("Documents", "The same documents in a read-only <code>corpus/</code> directory, checked against the release at the start of each job.", docs),
        ("Answer format", "Each quote with its source file, as <code>FILE:</code> and <code>QUOTE:</code> lines.",
         f"At most {data['budget']:,} characters in total, the budget of the BM25 baseline"),
        ("Limits", "Set identically in the configuration of both harnesses.", limits),
        ("Isolation", "Each harness runs as a separate process in the same container.",
         "The reference spans are never on the machine that runs the harnesses"),
        ("Scoring", "The same quote-matching rules for both harnesses, followed by the authors' scorer.", "Each source weighted one quarter"),
    ]
    body = "".join(f'<tr><td><b>{a}</b></td><td>{b}</td><td class="wrapany">{esc(c) if "<" not in c else c}</td></tr>' for a, b, c in rows)
    return f'<div class="tbl"><table><tr><th>Condition</th><th>How it was enforced</th><th>Value</th></tr>{body}</table></div>'


# ------------------------------------------------------------------ analysis

DONE_STATUS = {"done", "Submitted"}
LIMIT_STATUS = {"max_turns", "LimitsExceeded"}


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
            rows.append(
                f"<tr>{f'<td rowspan={len(hs)}><b>' + esc(m['label']) + '</b></td>' if i == 0 else ''}"
                f'<td class="hn"><span class="sw {cls[h["key"]]}"></span>{esc(h["short"])}</td>'
                f'<td class="num">{fin:,}</td><td class="num">{lim:,}</td><td>{other}</td></tr>')
    if not rows:
        return ""
    head = "<tr><th>Model</th><th>Harness</th><th>Answer submitted</th><th>Step limit reached</th><th>Other outcome</th></tr>"
    return f'<div class="tbl"><table>{head}{"".join(rows)}</table></div>'


def analysis(data, cls, table_no, work_no, first_table, last_table) -> str:
    """Section 5, computed from the data: coverage and unplaced quotes, quotes written before tool results, how questions
    ended, results by source, and cost. A sentence whose condition does not hold is left out."""
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    a, b = esc(short.get("ours", "Agent Studio")), esc(short.get("mini", "mini-swe-agent"))
    ps = pair_stats(data)
    if not ps:
        return '<p class="note">The analysis will be added when both harnesses have been scored with at least one model.</p>'
    total = data["questions_total"]
    many = len(ps) > 1
    out = []

    # 5.1 coverage and unplaced quotes
    ans = words(f"{o['work']['answered']:,} vs. {i['work']['answered']:,} with {esc(m['label'])}" for m, o, i, _ in ps)
    if all(o["work"]["answered"] < i["work"]["answered"] for _, o, i, _ in ps):
        t = f"{a} answered fewer questions than {b} with {'every model' if many else esc(ps[0][0]['label'])} ({ans}; Table {work_no})."
    else:
        t = f"The numbers of answered questions ({a} vs. {b}) were {ans} (Table {work_no})."
    rows = [(m, o["work"], i["work"]) for m, o, i, _ in ps if o["work"].get("quotes_total") and i["work"].get("quotes_total")]
    if rows:
        t += (f" The share of unplaced quotes ({a} vs. {b}) was "
              + words(f"{share(wo['unplaced'], wo['quotes_total'])} vs. {share(wi['unplaced'], wi['quotes_total'])} with {esc(m['label'])}"
                      for m, wo, wi in rows) + ".")
        for m, wo, wi in rows:
            so, si = wo["unplaced"] / wo["quotes_total"], wi["unplaced"] / wi["quotes_total"]
            o_rec, i_rec = m["harnesses"]["ours"]["recall"], m["harnesses"]["mini"]["recall"]
            if so >= 0.3:
                t += (f" With {esc(m['label'])}, only {wo['quotes_total'] - wo['unplaced']:,} of the {wo['quotes_total']:,} quotes from "
                      f"{a} could be placed, and an unplaced quote adds nothing to either metric.")
            elif si > so and i_rec > o_rec:
                t += (f" With {esc(m['label'])}, {b} had the larger share of unplaced quotes and still the higher recall, so "
                      "unplaced quotes do not explain the difference for that model.")
    out.append(f'<h3 id="coverage">5.1 Answered questions and unplaced quotes</h3><p>{t}</p>')

    # 5.2 quotes written in the same message as a tool call (measured for Agent Studio only)
    qbs = sorted(((m, o["work"]["quote_before_result"], o["work"]["ran"], o["work"]) for m, o, _, _ in ps
                  if (o["work"].get("quote_before_result") or {}).get("sessions")), key=lambda x: -x[1]["sessions"])
    if qbs:
        top, tq, _, tw = qbs[0]
        t = ("A model message can contain both quotes and a tool call. Quotes in such a message are written before the model "
             f"has seen the result of that call. {a} produced such messages in "
             + words((f"{q['sessions']:,} of {n:,} questions" if j == 0 else f"{q['sessions']:,}") + f" with {esc(m['label'])}"
                     for j, (m, q, n, _) in enumerate(qbs)) + ". ")
        t += (f"With {esc(top['label'])}, the final answer in {tq['final_reused']:,} of these {tq['sessions']:,} questions "
              "consisted only of quotes written in this way.")
        if tw.get("quotes_total") and tw["unplaced"] / tw["quotes_total"] >= 0.3:
            t += (" Such quotes cannot draw on the pending tool result. This is consistent with the high share of unplaced "
                  "quotes for that configuration (Section 5.1), although the data do not show which quotes were affected.")
        t += f" The released data contain this measure for {a} only."
        out.append(f'<h3 id="early-quotes">5.2 Quotes written before tool results</h3><p>{t}</p>')

    # 5.3 how each question ended
    step = (next((m.get("limits") or {} for m, *_ in ps), {}).get("step_limit") or {}).get("default", 20)
    lims = []
    for m, o, i, _ in ps:
        lo = sum(v for k, v in (o["work"].get("status") or {}).items() if k in LIMIT_STATUS)
        li = sum(v for k, v in (i["work"].get("status") or {}).items() if k in LIMIT_STATUS)
        lims.append((lo + li, lo, li, m))
    t = (f"Table {table_no} reports how each question ended. A question ends at the step limit when the harness reaches "
         f"{step} model calls without submitting an answer.")
    big = max(lims, key=lambda x: x[0])
    if big[0]:
        t += (f" The step limit was reached most often with {esc(big[3]['label'])}: on {big[1]:,} of {total:,} questions for {a} "
              f"and {big[2]:,} for {b}.")
    if step_limit_answers(data):
        t += (f" Because {b} writes its answer file before it submits, a question that ends at the step limit can still have "
              "a scored answer. Section 6 reports how the scores change when these answers are scored as zero.")
    fe = [(m, o["work"]["format_errors"], i["work"]["format_errors"]) for m, o, i, _ in ps
          if i["work"]["format_errors"] > o["work"]["format_errors"]
          and all(i[k] > o[k] for k in ("precision", "recall"))]
    if fe:
        t += (f" With {esc(words(m['label'] for m, _, _ in fe))}, {b} recorded more format errors than {a} ("
              + words(f"{ni:,} vs. {no:,}" for _, no, ni in fe)
              + f"; Table {work_no}) and still obtained higher precision and recall, so format errors alone do not account "
              "for the difference.")
    out.append(f'<h3 id="termination">5.3 How questions ended</h3><p>{t}</p>'
               f'<p class="caption" id="table-{table_no}"><b>Table {table_no}:</b> Outcome of each question by model and harness. '
               f'"Answer submitted" means the harness returned an answer within its limits. "Other outcome" lists the remaining '
               f'questions under the status the harness reported.</p>{termination_table(data, cls)}')

    # 5.4 results by source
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
    if not ahead["precision"] and not ahead["recall"]:
        t = f"{b} obtained higher precision and recall than {a} {scope} ({tables})."
    else:
        parts = []
        for metric in ("recall", "precision"):
            if not ahead[metric]:
                parts.append(f"{b} obtained higher {metric} than {a} {scope}.")
            else:
                cases = ahead[metric]
                parts.append(f"{a} had higher {metric} in {nword(len(cases))} source and model combination"
                             f"{'s' if len(cases) != 1 else ''}: "
                             + words(f"{esc(names[k].lower())} with {esc(m['label'])} ({pc(vo)} vs. {pc(vi)})" for m, k, vo, vi in cases)
                             + ".")
        t = f"{tables} break the scores down by source. " + " ".join(parts)
    t += " We did not compute confidence intervals per source, so these comparisons are descriptive."
    out.append(f'<h3 id="by-source">5.4 Results by source</h3><p>{t}</p>')

    # 5.5 cost per question
    tok = all(o["work"]["output_tokens"] < i["work"]["output_tokens"] for _, o, i, _ in ps)
    sec = all(o["work"]["seconds"] is not None and i["work"]["seconds"] is not None
              and o["work"]["seconds"] < i["work"]["seconds"] for _, o, i, _ in ps)
    if tok or sec:
        what = "fewer output tokens and less wall-clock time" if tok and sec else ("fewer output tokens" if tok else "less wall-clock time")
        t = (f"{a} used {what} per question than {b} with {'every model' if many else esc(ps[0][0]['label'])} (Table {work_no}). "
             f"The higher scores of {b} therefore came with a higher cost per question.")
        calls = {o["work"]["calls"] < i["work"]["calls"] for _, o, i, _ in ps}
        if many and len(calls) > 1:
            t += " The number of model calls per question showed no consistent direction across models."
        if sec:
            t += " Wall-clock times depend on server load and are indicative only."
        out.append(f'<h3 id="cost">5.5 Cost per question</h3><p>{t}</p>')
    return "".join(out)


def references_html() -> str:
    items = sorted(REFS.items(), key=lambda kv: kv[1][0].lower())
    return ('<ul class="bib">' + "".join(
        f'<li id="ref-{k}">{entry} <a href="{url}">{esc(url.split("//", 1)[1])}</a></li>' for k, (_, _, entry, url) in items)
        + "</ul>")


# ------------------------------------------------------------------ page

CSS = """
:root{--bg:#f3f5f7;--paper:#fff;--ink:#17202a;--muted:#56626f;--line:#d9dee4;--accent:#0d6e6a;--accent-soft:#e1f0ef;
--plant-bg:#fff3d1;--plant-line:#d99a00;--crit-text:#b42a2b;--good-text:#006c10;--s-h0:#00a383;--s-h1:#e8682a;--s-h2:#6a4ce2;--s-h3:#d28e05;
--ref:#56626f;--code-bg:#0f1720;--code-fg:#dde5ec;--quote-bg:#f6f8fa;
--f-display:"Bricolage Grotesque","Avenir Next",system-ui,sans-serif;--f-body:"IBM Plex Sans",system-ui,sans-serif;
--f-mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0e1419;--paper:#151d24;--ink:#e4eaef;--muted:#97a4b0;
--line:#28343e;--accent:#5cc2bb;--accent-soft:#16302f;--plant-bg:#35290c;--plant-line:#fbb315;--crit-text:#f27878;--good-text:#53c556;
--s-h0:#00a888;--s-h1:#e76624;--s-h2:#9887ef;--s-h3:#d28e05;--ref:#97a4b0;--quote-bg:#101820;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0e1419;--paper:#151d24;--ink:#e4eaef;--muted:#97a4b0;--line:#28343e;--accent:#5cc2bb;
--accent-soft:#16302f;--plant-bg:#35290c;--plant-line:#fbb315;--crit-text:#f27878;--good-text:#53c556;
--s-h0:#00a888;--s-h1:#e76624;--s-h2:#9887ef;--s-h3:#d28e05;--ref:#97a4b0;--quote-bg:#101820;color-scheme:dark}
*{box-sizing:border-box}html{background:var(--bg)}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 var(--f-body)}
a{color:var(--accent)}.wrap{max-width:1080px;margin:0 auto;padding:28px 16px 80px}
.top{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:14px;margin-bottom:26px}.top a{text-decoration:none}
.top span{display:flex;gap:16px;flex-wrap:wrap}
.eyebrow{font:600 12px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin:0}
h1{font:800 clamp(28px,4.2vw,42px)/1.12 var(--f-display);letter-spacing:-.015em;margin:10px 0 12px;max-width:30ch}
h2{font:700 26px/1.2 var(--f-display);margin:54px 0 10px;padding-top:18px;border-top:1px solid var(--line)}
h3{font:700 18px/1.3 var(--f-display);margin:26px 0 8px}h3 .meta{font:400 13px var(--f-body);color:var(--muted);margin-left:8px}
p,li{max-width:72ch}.lede{font-size:19px;color:var(--muted);max-width:66ch;margin:0}
.banner{margin:22px 0 0;padding:12px 16px;border-radius:12px;background:var(--plant-bg);border:1px solid var(--plant-line);border-left-width:5px;max-width:none}
.findings{margin:26px 0 0;padding:14px 18px 4px;background:var(--paper);border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:12px}
.findings ul{margin:6px 0 10px;padding-left:20px}.findings li{margin:4px 0}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:30px 0 0}
.fact{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.fact b{display:block;font:800 26px var(--f-display);color:var(--accent);font-variant-numeric:tabular-nums}.fact span{color:var(--muted);font-size:14px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:18px;overflow-x:auto}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin:0 0 10px}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.sw.h0{background:var(--s-h0)}.sw.h1{background:var(--s-h1)}.sw.h2{background:var(--s-h2)}.sw.h3{background:var(--s-h3)}
.sw.bm25{background:none;border-left:2px dashed var(--ref);border-radius:0;width:8px}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:28px}.panels h3{margin:4px 0 10px}
.chart{display:flex;flex-direction:column;gap:14px;font-family:var(--f-mono)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
.caxis,.cgroup{display:grid;grid-template-columns:140px 1fr;gap:10px;align-items:center}
.caxis{font-size:11px;color:var(--muted);height:14px}
.ticks{position:relative;height:14px;margin-right:62px}.ticks span{position:absolute;transform:translateX(-50%)}
.clabel b{display:block;font:700 14px var(--f-display);color:var(--ink)}.clabel span{font-size:11px;color:var(--muted)}
.cbars{display:flex;flex-direction:column;gap:2px}.cbars .note{font-family:var(--f-body)}
.brow{display:grid;grid-template-columns:1fr 54px;gap:8px;align-items:center;border-radius:4px;cursor:default}
.brow:focus{outline:none}.brow:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.track{height:18px;position:relative}
.mark{display:block;height:100%;border-radius:0 4px 4px 0;transition:opacity .15s}
.refline{position:absolute;top:-2px;bottom:-2px;border-left:2px dashed var(--ref)}
.brow.h0 .mark{background:var(--s-h0)}.brow.h1 .mark{background:var(--s-h1)}.brow.h2 .mark{background:var(--s-h2)}.brow.h3 .mark{background:var(--s-h3)}
.brow:hover .mark,.brow:focus .mark{opacity:.8}
.val{font:600 13px var(--f-mono);color:var(--ink);white-space:nowrap}
#tip{position:fixed;pointer-events:none;background:var(--paper);color:var(--ink);border:1px solid var(--line);border-radius:8px;
padding:8px 10px;font-size:13px;line-height:1.45;box-shadow:0 8px 24px rgba(0,0,0,.15);opacity:0;transition:opacity .1s;z-index:10;max-width:280px}
#tip b{display:block;margin-bottom:2px}
.tbl{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--paper);margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;min-width:640px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font:600 11.5px var(--f-mono);text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}.thsub{font-weight:400;text-transform:none}
tr:last-child td{border-bottom:0}tr.ref td{color:var(--muted)}.res td:first-child{white-space:nowrap}td.hn{white-space:nowrap}
td.num{font-family:var(--f-mono);white-space:nowrap;font-variant-numeric:tabular-nums}
.note{color:var(--muted);font-size:14px}code{font-family:var(--f-mono);font-size:.92em;overflow-wrap:anywhere}
.diffs li{margin:6px 0}
.abstract{margin:24px 0 0;padding:16px 20px;background:var(--paper);border:1px solid var(--line);border-radius:12px}
.abstract h2{font:600 12px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin:0 0 6px;padding:0;border:0}
.abstract p{margin:0;max-width:80ch}
.caption{font-size:14.5px;margin:22px 0 6px;max-width:82ch}.caption b{font-family:var(--f-display)}
.card+.caption{margin-top:10px}.lim li{margin:6px 0}sub{font-size:.75em}.wrapany{overflow-wrap:anywhere}
.bib{list-style:none;padding:0;margin:8px 0}.bib li{padding-left:1.6em;text-indent:-1.6em;margin:0 0 8px;font-size:14.5px;max-width:82ch;overflow-wrap:anywhere}
pre{background:var(--code-bg);color:var(--code-fg);border-radius:12px;padding:16px 18px;overflow-x:auto;font:13.5px/1.6 var(--f-mono)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}.cols .card h3{margin-top:0}
.wh{font:italic 12px var(--f-body);color:var(--muted);background:var(--quote-bg);border:1px dashed var(--line);border-radius:4px;padding:0 4px;white-space:nowrap}
/* controls */
.rv-controls{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin:8px 0 12px}
.rv-controls select{font:inherit;font-size:14px;padding:6px 10px;border-radius:8px;border:1px solid var(--line);background:var(--paper);color:var(--ink);max-width:100%}
.chips{display:flex;gap:6px;flex-wrap:wrap}.chip{font:500 13px var(--f-mono);padding:5px 10px;border-radius:999px;border:1px solid var(--line);background:var(--paper);color:var(--ink);cursor:pointer}
.chip[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
:root[data-theme="dark"] .chip[aria-pressed="true"]{color:#0e1419}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .chip[aria-pressed="true"]{color:#0e1419}}
/* explorer */
.ex{min-width:860px}.ex td,.ex th{padding:7px 9px}.ex th.grp{text-align:center;border-bottom:0}
.ex tbody tr.q{cursor:pointer}.ex tbody tr.q:hover{background:var(--accent-soft)}.ex tbody tr.q[aria-expanded="true"]{background:var(--accent-soft)}
.ex .doc{max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ex .qid{font:500 12px var(--f-mono);white-space:nowrap}.ex .lead{font-weight:600}
.ex tr.detail td{background:var(--bg);padding:12px 14px}.detail-inner{position:sticky;left:14px}
.detail-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:8px}
.detail-grid h4,.refs h4{margin:0 0 4px;font:600 12px var(--f-mono);text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.spanlist{list-style:none;margin:0;padding:0;font-size:13px}.spanlist li{margin:0 0 6px;max-width:none}
blockquote{margin:4px 0 0;padding:6px 10px;border-left:3px solid var(--line);background:var(--quote-bg);font-size:13px;line-height:1.5;border-radius:0 6px 6px 0;overflow-wrap:anywhere}
.more{font:inherit;font-size:14px;padding:7px 14px;border-radius:8px;border:1px solid var(--line);background:var(--paper);color:var(--ink);cursor:pointer;margin:4px 0}
/* replay viewer */
.rv{display:grid;grid-template-columns:270px minmax(0,1fr);gap:14px;align-items:start}
.rv-list{background:var(--paper);border:1px solid var(--line);border-radius:12px;max-height:760px;overflow:auto}
.rv-list button{display:flex;gap:8px;align-items:flex-start;width:100%;text-align:left;font:inherit;font-size:13.5px;line-height:1.35;padding:9px 12px;
border:0;border-bottom:1px solid var(--line);background:none;color:var(--ink);cursor:pointer}
.rv-list button:hover{background:var(--accent-soft)}.rv-list button[aria-current="true"]{background:var(--accent-soft);box-shadow:inset 3px 0 0 var(--accent)}
.rv-list .qtext{min-width:0}.rv-list .qid{display:block;font:500 11px var(--f-mono);color:var(--muted)}
.marks{margin-left:auto;display:flex;flex-direction:column;gap:3px;font:600 11px var(--f-mono);white-space:nowrap}
.mk{display:inline-block;min-width:40px;text-align:right;padding:0 5px;border-radius:4px;border-left:4px solid}
.mk.h0{border-color:var(--s-h0)}.mk.h1{border-color:var(--s-h1)}.mk.h2{border-color:var(--s-h2)}.mk.h3{border-color:var(--s-h3)}
.rv-main{min-width:0}.rv-q{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:12px}
.rv-q .kind{font:600 11px var(--f-mono);text-transform:uppercase;letter-spacing:.08em;color:var(--accent)}.rv-q p{margin:4px 0}
.refs{margin-top:10px}
.rv-cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.lane{background:var(--paper);border:1px solid var(--line);border-radius:12px;min-width:0;overflow:hidden}
.lane>header{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 14px;border-bottom:1px solid var(--line);font:700 15px var(--f-display)}
.lane>header .stat{font:500 12px var(--f-mono);color:var(--muted)}
.steps{list-style:none;margin:0;padding:8px 10px;display:flex;flex-direction:column;gap:6px;max-height:560px;overflow:auto;border-bottom:1px solid var(--line)}
.step{border-radius:8px;padding:7px 10px;font-size:13px;line-height:1.45;border:1px solid var(--line);overflow-wrap:anywhere}
.step .lbl{display:block;font:600 11px var(--f-mono);text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin-bottom:2px}
.step pre{margin:0;padding:0;background:none;color:inherit;font:12.5px/1.5 var(--f-mono);white-space:pre-wrap;word-break:break-word}
.step.call{background:var(--accent-soft);border-color:transparent}.step.result{background:transparent}
.step.harness{border-style:dashed}.step.user{border-left:3px solid var(--accent)}.step.think{white-space:pre-wrap}
.final{margin:10px;padding:10px 12px;border-radius:8px;border:1px solid var(--line);font-size:13.5px}
.final .scores{font:600 13px var(--f-mono)}.final details{margin-top:6px;font-size:13px}
@media (max-width:900px){.detail-inner{max-width:calc(100vw - 64px)}}
@media (max-width:700px){.ex{min-width:600px}.ex .src{display:none}.ex .doc{max-width:120px}}
@media (max-width:820px){.rv{grid-template-columns:1fr}.rv-list{max-height:280px}.rv-cols,.cols,.panels{grid-template-columns:1fr}}
@media (max-width:560px){.cgroup{grid-template-columns:1fr;gap:6px}.caxis{grid-template-columns:1fr}.caxis>span:first-child{display:none}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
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
const wh = s => esc(s).replace(/\[(?:text withheld|withheld|(?:document text|output) withheld[^\]]*)\]/g, m => '<span class="wh">'+m+'</span>');
const pc = x => x == null ? '–' : (x * 100).toFixed(1) + '%';
const n0 = x => Number(x || 0).toLocaleString('en-US');
const fname = i => i >= 0 ? D.files[i] : '(unknown file)';
const shortf = f => f.split('/').pop().replace(/\.txt$/, '');
const qord = q => { const [s, i] = q.split('/'); return [SIDX[s] ?? 9, +i]; };
const byOrder = (a, b) => { const x = qord(a), y = qord(b); return x[0] - y[0] || x[1] - y[1]; };
// tooltips for the chart bars
const tip = document.getElementById('tip');
function showTip(el, x, y){ const p = el.dataset.tip.split('|'); tip.innerHTML = '<b>'+esc(p[0])+'</b>'+p.slice(1).map(esc).join('<br>');
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8)) + 'px'; tip.style.top = (y + 14) + 'px'; tip.style.opacity = 1; }
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('mousemove', e => showTip(el, e.clientX, e.clientY));
  el.addEventListener('mouseleave', () => tip.style.opacity = 0);
  el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); showTip(el, r.left + r.width / 3, r.top); });
  el.addEventListener('blur', () => tip.style.opacity = 0);
});
function chips(box, onPick){ box.innerHTML = '<button class="chip" data-s="all" aria-pressed="true">All</button>' +
  D.sources.map(s => '<button class="chip" data-s="'+s.key+'" aria-pressed="false">'+esc(s.name)+'</button>').join('');
  box.querySelectorAll('.chip').forEach(c => c.onclick = () => { box.querySelectorAll('.chip').forEach(x => x.setAttribute('aria-pressed', x === c)); onPick(c.dataset.s); }); }
function modelSelect(sel, list, onPick){ list.forEach(m => { const o = document.createElement('option'); o.value = m.model; o.textContent = m.label; sel.appendChild(o); });
  sel.onchange = () => onPick(sel.value); }
function spanItem(sp, withText){ const f = fname(sp[0]); const allowed = SRC[f.split('/')[0]]?.text_shown;
  let s = '<li><code>'+esc(f)+'</code> · characters '+n0(sp[1])+'–'+n0(sp[2])+' ('+n0(sp[2] - sp[1])+')';
  if (withText) s += sp[3] ? '<blockquote>'+esc(sp[3])+'</blockquote>' : (allowed ? '' : ' <span class="wh">text not shown (license)</span>');
  return s + '</li>'; }
function refList(q){ const x = D.questions[q];
  return '<ul class="spanlist">' + x.g.map((g, i) => spanItem([g[0], g[1], g[2], x.gt[i]], true)).join('') + '</ul>'; }

// ---------------- per-question explorer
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
  let t = '<div class="tbl"><table class="ex"><thead><tr><th rowspan="2">Question</th><th rowspan="2" class="src">Source</th><th rowspan="2">Document</th>' +
    hs.map(h => '<th colspan="3" class="grp"><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</th>').join('') +
    (gap ? '<th rowspan="2">Recall gap</th>' : '') + '</tr><tr>' + hs.map(() => '<th>Recall</th><th>Precision</th><th>Quotes</th>').join('') + '</tr></thead><tbody>';
  const cols = 3 + hs.length * 3 + (gap ? 1 : 0);
  qs.slice(0, ex.limit).forEach(q => { const x = D.questions[q]; const f = fname(x.g[0][0]); const open = ex.open.has(q);
    t += '<tr class="q" data-q="'+esc(q)+'" aria-expanded="'+open+'" tabindex="0"><td class="qid">'+esc(q)+'</td><td class="src">'+esc(SRC[x.s].name)+'</td><td class="doc" title="'+esc(f)+'">'+esc(shortf(f))+'</td>';
    hs.forEach(h => { const v = m.perq[q][h];
      if (!v) { t += '<td class="num" colspan="3">not run</td>'; return; }
      const odd = v[4] && !/^(done|Submitted)$/.test(v[4]) ? ' <span class="note">'+esc(v[4])+'</span>' : '';
      t += '<td class="num">'+pc(v[1])+'</td><td class="num">'+pc(v[0])+'</td><td class="num">'+v[2]+odd+'</td>'; });
    if (gap) { const a = m.perq[q][hs[0]], b = m.perq[q][hs[1]];
      t += '<td class="num">'+(a && b && a[1] != null && b[1] != null ? ((a[1] - b[1]) * 100 >= 0 ? '+' : '') + ((a[1] - b[1]) * 100).toFixed(1) : '–')+'</td>'; }
    t += '</tr>';
    if (open) {
      t += '<tr class="detail"><td colspan="'+cols+'"><div class="detail-inner"><b>'+esc(x.q)+'</b><div class="detail-grid"><div class="refs"><h4>Reference spans</h4>'+refList(q)+'</div>' +
        hs.map(h => { const v = m.perq[q][h]; const sp = v ? v[3] : [];
          return '<div><h4><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</h4>'+(sp.length ? '<ul class="spanlist">'+sp.map(s => spanItem(s, false)).join('')+'</ul>' : '<p class="note">No quote could be placed in the documents.</p>')+'</div>'; }).join('') +
        '</div>' + (D.sample.includes(q) ? '<p class="note"><a href="#m='+encodeURIComponent(ex.model)+'&q='+encodeURIComponent(q)+'">Open the trajectory replay for this question</a></p>' : '') + '</div></td></tr>';
    } });
  t += '</tbody></table></div>';
  if (qs.length > ex.limit) t += '<button class="more" id="ex-more">Show '+Math.min(100, qs.length - ex.limit)+' more of '+(qs.length - ex.limit).toLocaleString('en-US')+'</button>';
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
  keys.forEach(k => { const q = D.questions[k], b = document.createElement('button');
    const marks = HK.filter(h => rep[k][h]).map(h => '<span class="mk '+CLS[h]+'" title="'+esc(SHORT[h])+': recall '+pc(rep[k][h].r)+'">R '+(rep[k][h].r == null ? '–' : Math.round(rep[k][h].r * 100) + '%')+'</span>').join('');
    b.innerHTML = '<span class="qtext"><span class="qid">'+esc(k)+'</span>'+esc(q.q.slice(0, 96))+(q.q.length > 96 ? '…' : '')+'</span><span class="marks">'+marks+'</span>';
    b.setAttribute('aria-current', k === rv.key); b.onclick = () => { rv.key = k; writeHash(); rvList(); }; list.appendChild(b); });
  rvMain();
}
function stepHtml(s){ const lbl = ({think: 'Model', call: 'Tool call', result: 'Result', harness: 'Harness', user: 'User'}[s.k] || s.k) + (s.l ? ' · ' + s.l : '');
  const body = (s.k === 'call' || s.k === 'result') ? '<pre>'+wh(s.t)+'</pre>' : wh(s.t);
  return '<li class="step '+s.k+'"><span class="lbl">'+esc(lbl)+'</span>'+body+'</li>'; }
function laneHtml(h, x){
  if (!x) return '<section class="lane"><header><span><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</span></header><p class="note" style="padding:0 14px">Not run for this model.</p></section>';
  const calls = x.steps.filter(s => s.k === 'call').length;
  const secs = x.secs != null ? ' · ' + Math.round(x.secs) + ' s' : '';
  const placed = x.spans.length ? '<ul class="spanlist">' + x.spans.map(s => spanItem(s, true)).join('') + '</ul>' : '<p class="note">No quote could be placed in the documents.</p>';
  const unpl = x.unplaced.length ? '<details><summary>Unplaced quotes ('+x.unplaced.length+')</summary><ul class="spanlist">' +
    x.unplaced.map(u => '<li><code>'+esc(u.file || 'no file named')+'</code><blockquote>'+wh(u.t)+'</blockquote></li>').join('') + '</ul></details>' : '';
  return '<section class="lane"><header><span><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</span><span class="stat">'+calls+' tool call'+(calls === 1 ? '' : 's')+secs+'</span></header>' +
    '<ol class="steps">'+(x.steps.map(stepHtml).join('') || '<li class="note">The harness stopped before the model replied.</li>')+'</ol>' +
    '<div class="final"><div class="scores">Recall '+pc(x.r)+' · Precision '+pc(x.p)+'</div>' +
    '<div class="note">'+x.quotes+' quote'+(x.quotes === 1 ? '' : 's')+' given, '+x.unplaced.length+' unplaced · status '+esc(x.status)+(x.over ? ' · truncated to the 2,048-character budget' : '')+'</div>' +
    '<div class="note">'+n0(x.chars)+' characters placed, '+n0(x.overlap)+' of them inside the reference spans</div>' + placed + unpl + '</div></section>'; }
function rvMain(){
  const main = $('#rv-main');
  if (!rv.key) { main.innerHTML = '<p class="note">No replays for this selection.</p>'; return; }
  const q = D.questions[rv.key], r = D.replays[rv.model][rv.key];
  main.innerHTML = '<div class="rv-q"><span class="kind">'+esc(SRC[q.s].name)+' · '+esc(rv.key)+'</span><p><b>'+esc(q.q)+'</b></p>' +
    '<div class="refs"><h4>Reference spans</h4>'+refList(rv.key)+'</div></div>' +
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
"""


def build(data_path: Path, out: Path) -> None:
    data = json.loads(data_path.read_text(encoding="utf-8"))
    models, sources, total = data["models"], data["sources"], data["questions_total"]
    done = [m for m in models if m["status"] != "pending"]
    pending = [m for m in models if m["status"] == "pending"]
    cls = {h["key"]: f"h{min(i, 3)}" for i, h in enumerate(data["harnesses"])}
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    values = [v for m in done for s in m["harnesses"].values() for v in (s["precision"], s["recall"]) if v is not None]
    base = data.get("baseline")
    scale = nice_max(max(values + ([base["precision"], base["recall"]] if base else []) + [0.01]) * 1.08)
    text_names = " and ".join(s["dataset"] for s in sources if s["text_shown"])
    hidden_names = " and ".join(s["dataset"] for s in sources if not s["text_shown"])
    sample_n = len(data["sample"])
    rule = data.get("sample_rule") or {}
    a, b = (short.get("ours", "Agent Studio"), short.get("mini", "mini-swe-agent"))

    banner = ""
    if data.get("test_data"):
        banner = ('<p class="banner"><b>Test data.</b> The numbers below come from a scripted stand-in model that gives '
                  'the same answer to every question, on a small subset of the questions. They show that the page and the '
                  'scoring work. They say nothing about either harness. The real runs are queued.</p>')
    pending_li = (f"<li>Results for {esc(' and '.join(m['label'] for m in pending))} will be added when "
                  f"{'their runs finish' if len(pending) > 1 else 'its run finishes'}.</li>" if pending else "")
    legend = ("".join(f'<span><span class="sw {cls[h["key"]]}"></span>{esc(h["name"])}</span>' for h in data["harnesses"])
              + ('<span><span class="sw bm25"></span>BM25 baseline</span>' if base else ""))

    # Table numbers: 1 models, 2 controlled conditions, then one per finished model, then behavior, then outcomes.
    first_table = 3
    per_model, n = [], first_table
    for m in models:
        if m["status"] == "pending":
            per_model.append(f'<p class="caption"><b>{esc(m["label"])}:</b> run pending.</p>{results_table(data, m, cls)}')
            continue
        per_model.append(
            f'<p class="caption" id="table-{n}"><b>Table {n}:</b> Results with {esc(m["label"])}. '
            f"Precision and recall on all {total:,} questions and per source (P / R), with the number of answered questions. "
            f'The BM25 row is the same for every model.</p>{results_table(data, m, cls)}{model_note(data, m)}{diff_sentences(data, m)}')
        n += 1
    last_table = n - 1
    work_no, end_no = n, n + 1
    tables_ref = (f"Tables {first_table} to {last_table}" if last_table > first_table
                  else f"Table {first_table}" if last_table == first_table else "")

    src_items = "".join(
        f"<li>{esc(s['name'])}: {s['questions']} questions over {plural(s['documents'], 'document')}, from {esc(s['dataset'])}"
        f"{' ' + citep(DATASET_REF[s['dataset']]) if s['dataset'] in DATASET_REF else ''}.</li>" for s in sources)
    model_list = words(f"{esc(m['label'])}{' ' + citep(MODEL_REF[m['model']]) if m.get('model') in MODEL_REF else ''}"
                       for m in done) if done else ""
    f0 = (done[0].get("forced") or {}) if done else {}
    decoding = ", ".join(x for x in (f"temperature {f0['temperature']}" if "temperature" in f0 else "",
                                     f"at most {f0['max_tokens']:,} output tokens" if "max_tokens" in f0 else "") if x)
    shards = {len(m.get("shards") or []) for m in done}
    shard_text = (f" A run was split into {nword(shards.pop())} shards, submitted as separate cluster jobs."
                  if len(shards) == 1 and min(shards) > 1 else "")
    if any(m.get("model") == "google/gemma-4-31b-it" for m in done):
        shard_text += SHARD_NOTE
    settings = {reasoning_setting(m) for m in done}
    reasoning_li = ("<li>Reasoning settings differ across models (Table 1). Within a model, both harnesses used the same "
                    "setting, so the comparison between harnesses is not affected, but comparisons across models partly reflect "
                    "this choice.</li>" if len(settings) > 1 else "")
    reps = f"{done[0]['label']}" if len(done) == 1 else "each model"
    commit = (f" (commit <code>{esc(str(data.get('upstream_commit'))[:7])}</code>)" if data.get("upstream_commit") else "")

    body = f"""
<div class="wrap">
  <div class="top"><a href="../research/">← Research</a><span><a href="agent-studio.html">Agent Studio</a><a href="harness-benchmark.html">Course-question benchmark</a></span></div>
  <p class="eyebrow">Local AI Lab · Evaluation report</p>
  <h1>Effect of the Agent Harness on Legal Evidence Retrieval with Open-Weight Models</h1>
  <p class="lede">A controlled comparison of Agent Studio and mini-swe-agent on LegalBench-RAG-mini</p>
  {banner}
  {abstract(data)}
  {findings(data)}
  <div class="facts">
    <div class="fact"><b>{total:,}</b><span>questions in LegalBench-RAG-mini, selected by the benchmark authors</span></div>
    <div class="fact"><b>{data['documents']}</b><span>legal documents from four public datasets</span></div>
    <div class="fact"><b>{len(models)}</b><span>open-weight model{'s' if len(models) != 1 else ''}{f', {len(pending)} pending' if pending else ''}</span></div>
    <div class="fact"><b>{data['budget']:,}</b><span>characters of quoted text allowed per answer</span></div>
  </div>

  <h2 id="intro">1 Introduction</h2>
  <p>A language-model agent consists of a model and a harness. The harness is everything around the model: the prompt, the tools, the loop that executes tool calls, and the checks applied to the answer. Comparisons between agent systems often change the model and the harness together, which makes it hard to attribute a difference in scores to either one. In this evaluation we fix the model and its decoding parameters, as well as the documents and the scorer, and vary only the harness.</p>
  <p>Our research question is whether, under these conditions, the harness changes how much of the relevant text an agent retrieves. We study it on LegalBench-RAG-mini {citep('pipitone2024')}, a retrieval benchmark over legal contracts and privacy policies. A <a href="harness-benchmark.html">previous evaluation</a> of the same two harnesses used 62 questions from a course assignment. The present benchmark differs in two ways. Its questions and reference spans were chosen by the benchmark authors rather than by us, and its scorer is public, so the results can be checked independently.</p>

  <h2 id="setup">2 Experimental setup</h2>
  <h3 id="benchmark">2.1 Benchmark</h3>
  <p>LegalBench-RAG {citep('pipitone2024')} builds retrieval questions from four existing legal datasets. Each question names one document and comes with one or more reference spans, given as character offsets into that document. We use LegalBench-RAG-mini, the published selection of {total:,} questions, and take the questions and their spans from the authors' release in the original order. The selection consists of:</p>
  <ul>{src_items}</ul>
  <h3 id="systems">2.2 Systems</h3>
  <p>Both systems receive the authors' question inside identical instructions and return their quotes in the same format. Everything else that a harness controls is left as each system defines it.</p>
  <div class="cols">
    <div class="card"><h3><span class="sw {cls.get('ours', 'h0')}"></span>Agent Studio</h3><p class="note">Agent Studio is the harness we developed for Assignment 1 of Stanford CS329Z (Engineering AI Agents). It has its own control loop and tool-call format, repairs malformed tool calls, and checks the answer before returning it. In this evaluation it has three tools: keyword search over the documents with BM25, a tool that reads a document by line number, and a sandboxed terminal. We removed the components specific to the course scenario, such as the email tools and memory. The course caps document-tool output at 5,600 tokens per conversation, which suits the 24 short documents of the course scenario. One merger agreement in this benchmark contains about 810,000 characters, so we removed the cap.</p></div>
    <div class="card"><h3><span class="sw {cls.get('mini', 'h1')}"></span>mini-swe-agent</h3><p class="note">mini-swe-agent {citep('minisweagent2026')} is a minimal agent from the SWE-agent project {citep('yang2024')}. We use its unmodified default configuration, which was written for software-engineering tasks. Its only tool is a bash shell, so it searches the documents with commands such as <code>grep</code> and <code>sed</code>. It keeps the full conversation history and sends a format reminder when a reply contains no valid tool call. It writes its quotes to <code>answer.txt</code> and then submits.</p></div>
  </div>
  <h3 id="models">2.3 Models and serving</h3>
  <p>We evaluate {nword(len(done))} open-weight model{'s' if len(done) != 1 else ''}: {model_list}. Table 1 gives the size and quantization of each model, along with its reasoning setting. Each model was served by its own llama.cpp server {citep('ggml2023')} on one node of the Stanford FarmShare cluster with two NVIDIA L40S GPUs. To fit in GPU memory, the weights were quantized to 8 or 4 bits. Both harnesses sent every request to this server through a metering proxy. The proxy logged each call and overwrote the decoding parameters: {decoding}, plus the reasoning setting of the model.</p>
  <p class="caption" id="table-1"><b>Table 1:</b> Models and serving configuration. The reasoning setting is passed to the model's chat template and is the same for both harnesses.</p>
  {models_table(data)}
  <h3 id="conditions">2.4 Controlled conditions and runs</h3>
  <p>Table 2 lists the conditions held constant across the two harnesses, how each was enforced, and the recorded value. Each answer was limited to {data['budget']:,} characters of quoted text, the budget of the BM25 baseline (Section 3.3). We ran every configuration once over all {total:,} questions.{shard_text}</p>
  <p class="caption" id="table-2"><b>Table 2:</b> Conditions held constant across harnesses.</p>
  {held_equal(data)}

  <h2 id="metrics">3 Metrics and statistical analysis</h2>
  <h3 id="prf">3.1 Character-level precision and recall</h3>
  <p>For a question <i>q</i>, let <i>G<sub>q</sub></i> be the set of characters covered by its reference spans and <i>A<sub>q</sub></i> the set covered by the spans placed from the answer, with each character identified by its document and offset. Following {citet('pipitone2024')}, recall is |<i>A<sub>q</sub></i> ∩ <i>G<sub>q</sub></i>| / |<i>G<sub>q</sub></i>| and precision is |<i>A<sub>q</sub></i> ∩ <i>G<sub>q</sub></i>| / |<i>A<sub>q</sub></i>|. A question without a placed quote scores zero on both. We average each metric over the questions of a source, then over the four sources with equal weight, as the original paper does. A question counts as <i>answered</i> when at least one of its quotes is placed.</p>
  <h3 id="placement">3.2 Quote placement</h3>
  <p>An answer is a list of quotes, each paired with a file name. One set of matching rules, shared by both harnesses, maps every quote to a character span. The matcher accepts small differences in whitespace and punctuation, and differences in letter case. A quote that contains an ellipsis is split into its parts. If the named file does not contain the quote, we search the other files and keep the quote only when exactly one file contains it. Spans beyond the {data['budget']:,}-character budget are truncated. The authors' unmodified scoring code{commit} then computes precision and recall. Applied to the BM25 passages, this pipeline reproduces the published baseline exactly. A quote that cannot be mapped to a span is called <i>unplaced</i>. It scores zero.</p>
  <h3 id="bm25">3.3 BM25 baseline</h3>
  <p>As a reference point without a language model, we report the baseline published with the benchmark, which uses BM25 {citep('robertson2009')}. It ranks passages of the documents, with file names included, and returns the four highest-scoring 512-character passages. This is the same {data['budget']:,}-character budget that the harnesses receive.</p>
  <h3 id="stats">3.4 Statistical analysis</h3>
  <p>Both harnesses answered the same questions, so we compare them with paired differences. For each question we take the difference in precision and in recall ({esc(a)} minus {esc(b)}) and aggregate the differences with the same source weights as the metrics. Differences are given in percentage points (pp). We estimate 95% confidence intervals (CI) with a stratified cluster bootstrap {citep('efron1993')}. Within each source, documents are resampled with replacement together with all of their questions, and the weighted mean difference is recomputed. We draw 3,000 resamples with a fixed seed (174) and report the percentile interval, that is, the 2.5th and 97.5th percentiles of the resampled means. Resampling documents rather than single questions accounts for the correlation between questions about the same document. The intervals describe uncertainty from the choice of questions and documents. They do not include variation between repeated runs (Section 6).</p>

  <h2 id="results">4 Results</h2>
  <p>Figure 1 shows recall and precision for every model and harness. {tables_ref} report precision and recall on all questions and for each source, together with the number of answered questions. Each table is followed by the paired differences between the harnesses. Table {work_no} describes how the harnesses behaved on each question.</p>
  <div class="card"><div class="legend">{legend}</div>
    <div class="panels"><div><h3>Recall</h3>{chart(data, 'recall', cls, scale)}</div><div><h3>Precision</h3>{chart(data, 'precision', cls, scale)}</div></div></div>
  <p class="caption" id="figure-1"><b>Figure 1:</b> Recall and precision on LegalBench-RAG-mini ({total:,} questions) by model and harness. The dashed line in each panel marks the BM25 baseline, which returns the four highest-scoring 512-character passages (the same {data['budget']:,}-character budget). Values appear on hover or keyboard focus.</p>
  {"".join(per_model)}
  <p class="caption" id="table-{work_no}"><b>Table {work_no}:</b> Behavior and cost per question for each model and harness. Answered: questions with at least one placed quote. Unplaced quotes could not be located in any document, even with the tolerances of the matcher, and score zero. Over {data['budget']:,} characters: answers truncated to the budget. Format errors are totals per run. The last column, taken from the proxy log, counts the requests that reached the model with the enforced decoding settings.</p>
  {work_table(data, cls)}

  <h2 id="analysis">5 Analysis</h2>
  {analysis(data, cls, end_no, work_no, first_table, last_table)}

  <h2 id="limitations">6 Limitations and threats to validity</h2>
  <ul class="lim">
    <li>Each configuration was run once (the course-question benchmark used three runs). Even at temperature 0, outputs vary somewhat between runs because the server batches requests. The confidence intervals in Section 3.4 do not include this variation.</li>
    <li>mini-swe-agent was used as released. Its default prompt was written for software-engineering tasks, and a prompt designed for evidence retrieval might score higher.</li>
    <li>For Agent Studio we chose the tools and removed the course's cap on document-tool output. Other choices could change its scores. We also developed Agent Studio ourselves, while mini-swe-agent was run without adaptation.</li>
    <li>The models were quantized to fit the available GPUs (8-bit or 4-bit weights, Table 1). Scores may differ from those of hosted versions of the same models at higher precision.</li>
    {reasoning_li}
    <li>All runs used one serving setup: llama.cpp on a single node type with two L40S GPUs. Other inference engines or hardware may change both the outputs and the timing of requests.</li>
    <li>Tool calling depends on each model's chat template and on how the server parses tool calls from the model output. Both harnesses share this dependency, but it may affect them differently, since {esc(b)} sends a format reminder after a malformed reply and {esc(a)} repairs malformed tool calls.</li>
    <li>The scorer counts characters. A correct quote that extends beyond the reference span lowers precision, and a quote that the matcher cannot place scores zero even when it points to the right passage.</li>
    <li>The {data['budget']:,}-character budget follows the BM25 baseline. A larger budget would likely raise recall and lower precision for every method.</li>
    <li>The trajectory replays (Appendix B) cover {sample_n} of the {total:,} questions and are included for illustration.</li>
    {run_notes(data)}
    {model_notes(data)}
    {pending_li}
  </ul>

  <h2 id="reproduce">7 Reproducibility</h2>
  <p>The benchmark code, the run configuration and the data behind this page are available in <a href="{CODE_URL}">products/agent-studio/benchmark</a>. The commands below run one model (Gemma 4 31B) in eight shards, score the outputs and rebuild this page. Scoring needs the reference spans, so it runs on a different machine from the harnesses.</p>
  <pre>sbatch farmshare/benchmark_job.sbatch gemma 1 --suite legal --legal-dir LEGAL_DIR --shard 1/8   # and 2/8 to 8/8
python legal_score.py RUN_DIR_1 ... RUN_DIR_8 --out legal_scores.json       # where the reference ranges are
python build_legal_demo.py RUN_DIR_1 ... RUN_DIR_8 --scores legal_scores.json
python3 site/legal_benchmark.py</pre>
  <p>The released results file records, for every run, the model, the weights file, the decoding settings and the limits shown in Tables 1 and 2. Each job also writes the llama.cpp build to its log, but the build is not part of the results file.</p>
  <h3 id="licenses">7.1 Data sources and licenses</h3>
  <p class="note">LegalBench-RAG is described in {citet('pipitone2024')}, and its <a href="{UPSTREAM}">code</a> is public. It is built from PrivacyQA {citep('ravichander2019')}, ContractNLI {citep('koreeda2021')}, MAUD {citep('wang2023')} and CUAD {citep('hendrycks2021')}. We display document text only for {esc(text_names)}, which are released under CC BY 4.0. For {esc(hidden_names)} we display only file names and character offsets next to the scores, and the replays replace their text with a dashed marker. mini-swe-agent is released by the SWE-agent team under the MIT license. Data generated {esc(data.get('generated', ''))}.</p>

  <h2 id="references">References</h2>
  {references_html()}

  <h2 id="questions">Appendix A: Per-question results</h2>
  <p>The table lists every question that the selected model has run, with the recall and precision of each harness and the number of quotes it gave. Selecting a row shows the reference spans next to the spans that each harness placed. Document text is shown only for {esc(text_names)} (Section 7.1).</p>
  <div class="rv-controls">
    <select id="ex-model" aria-label="Model"></select>
    <div class="chips" id="ex-chips" role="group" aria-label="Source"></div>
    <select id="ex-sort" aria-label="Sort order"></select>
    <span class="note" id="ex-count"></span>
  </div>
  <div id="ex-table"></div>

  <h2 id="replays">Appendix B: Trajectory replays</h2>
  <p>For a fixed sample of {sample_n} questions (up to {rule.get('per_source', 6)} per source, drawn at random with seed {rule.get('seed', 174)}), we show the steps of both harnesses side by side, from the first model message to the scored answer. The same questions are used for {reps}. Long outputs are shortened, and long step lists scroll. Text from {esc(hidden_names)} documents is replaced by a dashed marker (Section 7.1).</p>
  <div class="rv-controls">
    <select id="rv-model" aria-label="Model"></select>
    <div class="chips" id="rv-chips" role="group" aria-label="Source"></div>
    <span class="note" id="rv-count"></span>
  </div>
  <div class="rv"><nav class="rv-list" id="rv-list" aria-label="Questions"></nav><div class="rv-main" id="rv-main"></div></div>
</div>
<div id="tip" role="tooltip"></div>"""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Legal Benchmark · Local AI Lab</title>\n"
            f"<meta name=\"description\" content=\"An evaluation of two agent harnesses, Agent Studio and mini-swe-agent, on LegalBench-RAG-mini ({total} questions) "
            "with the same open-weight models: character-level precision and recall from the authors' scorer, paired bootstrap intervals, "
            "per-question results and trajectory replays.\">\n"
            "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\"><link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>\n"
            "<link rel=\"stylesheet\" href=\"https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap\">\n"
            f"<style>{CSS}</style>{stylesheet('../')}\n</head>\n<body>{navigation('../', 'research')}{body}\n"
            f"<script type=\"application/json\" id=\"bench-data\">{payload}</script>\n<script>{JS}</script>\n</body>\n</html>\n")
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
