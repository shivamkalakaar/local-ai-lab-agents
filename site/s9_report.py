"""Build the report page for Study S9: Legal RAG, with its configuration frozen on the development split, evaluated on
the held-out test split of LegalBench-RAG and compared with BM25 and with the two harnesses of our earlier harness comparison (internal ID S3).

    python3 site/s9_report.py                # refresh the public data file when the private inputs exist, then build
    python3 site/s9_report.py --no-refresh   # build from docs/research/data/s9-results.json only
    python3 site/s9_report.py --check        # check the built page against the public data file; write nothing

Private inputs (on the scoring machine only; never copied into docs/):
  products/legal-rag/work/runs/s9-results.json   aggregates written by products/legal-rag/eval/s9_report.py; every
                                                 score, interval, count and time on the page comes from this file
  products/legal-rag/work/splits/gold/{dev,test,mini776}.jsonl  question and document counts per split and source
                                                 (counts only; no question text or reference span is copied)
  products/legal-rag/work/corpora/eval-714.json  number of documents in the evaluation corpus
  products/legal-rag/work/runs/s9-test-{pipeline,bm25}/config.json  GPU count of the test run, BM25 window count
  products/legal-rag/eval/run.py, products/legal-rag/legal_rag/models.py  evidence budget, BM25 window length and
                                                 decoding temperature, read from the code

Without the aggregates, the page is built from the existing public data file. Without the counts, the counts of the
existing public data file are kept. Three dates cannot be read from any input and are recorded below (RECORDED).
Before writing, the builder checks that every number in the visible text of the page is a rounding of a number in the
public data file or of a value derived from it (derived()), and that the sentences whose wording depends on a
direction (below, higher, most) still match the data (check_prose()). The agent-mode section (development split only)
shows a pending note until products/legal-rag/eval/s9_report.py has written dev.agent.

Outputs: docs/research/data/s9-results.json (aggregates only) and docs/research/legal-retrieval-full-scale.html, in the
shared site style (docs/lab.css, docs/lab-nav.css, site/lab_navigation.py; the paper layout and CSS of site/s8_report.py),
with a redirect stub at the former address docs/research/s9-legal-rag.html. The page names studies in words; the study
ID below is kept only in the data file.
"""
from __future__ import annotations

import argparse
import getpass
import html
import json
import math
import re
from datetime import date
from pathlib import Path
from statistics import mean

import legal_benchmark
import s8_report as s8
from lab_navigation import footer, moved_page, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
LEGAL = ROOT / "products" / "legal-rag"
PRIVATE = LEGAL / "work"
RESULTS = PRIVATE / "runs" / "s9-results.json"
GOLD = PRIVATE / "splits" / "gold"
CORPUS = PRIVATE / "corpora" / "eval-714.json"
RUN_CONFIGS = {"pipeline": PRIVATE / "runs" / "s9-test-pipeline" / "config.json",
               "bm25": PRIVATE / "runs" / "s9-test-bm25" / "config.json"}
PUBLIC = ROOT / "docs" / "research" / "data" / "s9-results.json"
OUT = ROOT / "docs" / "research" / "legal-retrieval-full-scale.html"
OLD = ROOT / "docs" / "research" / "s9-legal-rag.html"  # former address; now a redirect stub
HARNESS_STUDY = "../products/legal-benchmark.html"  # report of the earlier harness comparison on legal retrieval

STUDY = "S9"  # internal study ID, written to the data file only
TITLE = "Sentence-Cited Evidence Retrieval on the Full LegalBench-RAG: A Held-Out Evaluation of Legal RAG"
SOURCES = (("privacy_qa", "PrivacyQA"), ("contractnli", "ContractNLI"), ("maud", "MAUD"), ("cuad", "CUAD"))
NAME = dict(SOURCES)
METRICS = ("f1", "precision", "recall")
RATES = METRICS + ("document_hit", "routing_accuracy", "sentence_recall")
MINI_ARMS = (("pipeline", "Legal RAG (pipeline)"), ("agent-studio", "Agent Studio"),
             ("mini-swe-agent", "mini-swe-agent"), ("bm25_72", "BM25 baseline"))
S3_PAIRS = (("pipeline-agent-studio", "Legal RAG minus Agent Studio"),
            ("pipeline-mini-swe-agent", "Legal RAG minus mini-swe-agent"))

# Dates that no input file holds. Sources: commit 5e12e4d of site/lab_home.py (the published S9 design), and the shared
# handoff log (configuration frozen; the user's decision to run agent mode on the development split).
RECORDED = {
    "design_published": "2026-12-11",
    "configuration_frozen": "2026-12-14",
    "agent_mode_dev_decided": "2026-12-20",
    "sources": "Design: S9 entry of site/lab_home.py, commit 5e12e4d. Freeze and agent-mode decision: handoff log.",
}
# Model identities as pinned in products/legal-rag/legal_rag/models.py and MODELS.md.
MODELS = {
    "generator": "Gemma 4 31B (gemma-4-31B-it, Q8_0 GGUF), served by llama.cpp",
    "gpu": "NVIDIA L40S",
    "embedder": "google/embeddinggemma-300m",
    "reranker": "ibm-granite/granite-embedding-reranker-english-r2",
    "support": "lytang/MiniCheck-Flan-T5-Large",
}
REFS = {k: s8.REFS[k] for k in ("efron1993", "gemma2026", "ggml2023", "hendrycks2021", "koreeda2021", "pipitone2024",
                                "ravichander2019", "tang2024", "wang2023")}
REFS.update({k: legal_benchmark.REFS[k] for k in ("robertson2009", "minisweagent2026")})
LEAK_WORDS = ()  # extra words to refuse; the user and home-folder names are always checked


# ------------------------------------------------------------------ refresh: private inputs -> public data file

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def counts():
    """Question and document counts per split and source, and fixed settings read from the code and run configs."""
    rows = {n: read_jsonl(GOLD / f"{n}.jsonl") for n in ("dev", "test", "mini776")}
    splits = {}
    for n, cases in rows.items():
        by = {}
        for c in cases:
            b = by.setdefault(c["id"].split("/")[0], {"questions": 0, "documents": set()})
            b["questions"] += 1
            b["documents"].add(c["snippets"][0]["file_path"])
        splits[n] = dict(questions=len(cases), documents=len({c["snippets"][0]["file_path"] for c in cases}),
                         by_source={s: {"questions": by[s]["questions"], "documents": len(by[s]["documents"])}
                                    for s, _ in SOURCES if s in by})
    dev_docs = {c["snippets"][0]["file_path"] for c in rows["dev"]}
    test_docs = {c["snippets"][0]["file_path"] for c in rows["test"]}
    if dev_docs & test_docs:
        raise SystemExit("a document has questions in both the development and the test split")
    test_ids = {c["id"] for c in rows["test"]}
    splits["mini776"]["in_test"] = sum(c["id"] in test_ids for c in rows["mini776"])
    documents = json.loads(CORPUS.read_text(encoding="utf-8"))["document_count"]
    if documents != len(dev_docs) + len(test_docs):
        raise SystemExit("the two splits do not cover the corpus")
    run_py = (LEGAL / "eval" / "run.py").read_text(encoding="utf-8")
    models_py = (LEGAL / "legal_rag" / "models.py").read_text(encoding="utf-8")
    cfg = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in RUN_CONFIGS.items()}
    settings = dict(evidence_budget=int(re.search(r"^BUDGET = (\d+)$", run_py, re.M)[1]),
                    bm25_windows=int(cfg["bm25"]["k"]),
                    bm25_window_characters=int(re.search(r"range\(0, len\(text\), (\d+)\)", run_py)[1]),
                    temperature=int(re.search(r"temperature=(\d+)", models_py)[1]),
                    gpus=int(cfg["pipeline"]["gpus"]))
    return dict(documents=documents, splits=splits, settings=settings)


def arm(a, routes=True):
    """The public part of one score summary of eval/score.py: rates, intervals, counts and times."""
    keep = ("questions", "answered", "errors", *RATES, "valid_citations", "checked_citations", "claims",
            "unsupported_claims", "mean_seconds", "median_seconds")
    out = {k: a[k] for k in keep if k in a}
    if not routes:
        out.pop("routing_accuracy", None)  # the BM25 baseline does not route; the scorer records 0
    if not a.get("checked_citations"):
        out.pop("valid_citations", None), out.pop("checked_citations", None)
    if not a.get("claims"):
        out.pop("claims", None), out.pop("unsupported_claims", None)
    rates = [r for r in RATES if r in out]
    out["interval_95"] = {r: a["interval_95"][r] for r in rates if r in a.get("interval_95", {})}
    out["by_source"] = {s: {r: a["by_source"][s][r] for r in rates if r in a["by_source"][s]}
                        for s, _ in SOURCES if s in a.get("by_source", {})}
    return out


def public_from(results, facts):
    t, m, dv = results["test"], results["mini776"], results["dev"]
    for n in ("dev", "test", "mini776"):
        if facts["splits"][n]["questions"] != results["splits"][n]:
            raise SystemExit(f"{n}: the gold file and s9-results.json disagree on the number of questions")
    key = next(k for k in t if k.startswith("unsupported_at_"))
    threshold = float(key.removeprefix("unsupported_at_").replace("_", "."))
    mini_docs = facts["splits"]["mini776"]["documents"]
    dev = dict(pipeline=arm(dv["pipeline"]))
    if "agent" in dv:
        cfg = dv.get("agent_config") or {}
        dev.update(status="complete", agent=arm(dv["agent"]), agent_errors=dv.get("agent_errors", {}),
                   agent_minus_pipeline=dv["agent_minus_pipeline"],
                   agent_config={k: cfg[k] for k in ("mode", "k", "rerank", "threshold", "route_min_score",
                                                      "route_min_margin") if k in cfg})
    else:
        dev["status"] = "pending"
    return dict(
        study=STUDY, title=TITLE, generated=date.today().isoformat(),
        note="Aggregates only. Per-question outputs, question text and the test reference spans are not released.",
        recorded=RECORDED, models=MODELS, index_sha256_prefix=results["index_sha256"][:8],
        corpus=dict(documents=facts["documents"]), splits=facts["splits"], frozen=results["frozen"],
        settings=dict(facts["settings"], unsupported_threshold=threshold),
        test=dict(pipeline=arm(t["pipeline"]), bm25=arm(t["bm25"], routes=False), pipeline_errors=t["pipeline_errors"],
                  unsupported_at_threshold=t[key], pipeline_minus_bm25=t["pipeline_minus_bm25"],
                  sentence_ceiling=t["sentence_ceiling"], over_budget_only=t["over_budget_only"]),
        mini776=dict(arms={k: arm(m["arms"][k], routes=k != "bm25_72") for k, _ in MINI_ARMS},
                     documents_searched={k: facts["documents"] if k == "pipeline" else mini_docs for k, _ in MINI_ARMS},
                     paired=m["paired"], sentence_ceiling=m["sentence_ceiling"]),
        dev=dev)


def leaks(text):
    names = {n for n in (Path.home().name, getpass.getuser()) if len(n) >= 4} | set(LEAK_WORDS)
    return sorted(set(s8.USER_PATH.findall(text) + [n for n in names if re.search(re.escape(n), text, re.I)]))


def refresh(args):
    old = json.loads(args.public.read_text(encoding="utf-8")) if args.public.exists() else None
    if not args.results.exists():
        if old is None:
            raise SystemExit(f"neither {args.results.name} nor the public data file exists")
        print(f"warning: {args.results.name} not found; building from the public data file")
        return old
    results = json.loads(args.results.read_text(encoding="utf-8"))
    try:
        facts = counts()
    except FileNotFoundError as exc:
        if old is None:
            raise SystemExit(f"the counts need the private split files on the first refresh ({exc})")
        print(f"warning: {exc.filename} not found; keeping the counts of the public data file")
        facts = dict(documents=old["corpus"]["documents"], splits=old["splits"],
                     settings={k: v for k, v in old["settings"].items() if k != "unsupported_threshold"})
    data = public_from(results, facts)
    text = json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    if leaks(text):
        raise SystemExit(f"refusing to write the public data file: user paths or names {leaks(text)[:5]}")
    args.public.parent.mkdir(parents=True, exist_ok=True)
    args.public.write_text(text, encoding="utf-8")
    print(f"wrote {args.public} (agent mode on dev: {data['dev']['status']})")
    return data


# ------------------------------------------------------------------ formatting (helpers shared with the S8 report)

esc, f3, ul, ol = s8.esc, s8.f3, s8.ul, s8.ol


def pts(x, digits=1) -> str:
    """A difference of fractions in points (x 100), signed, with a true minus sign."""
    return s8.pts(x, digits)


def ci(c, digits=1) -> str:
    """A 95% interval of a difference, in points."""
    return f"{pts(c[0], digits)} to {pts(c[1], digits)}"


def mag(x, digits=1) -> str:
    """The size of a difference in points, without a sign."""
    return f"{abs(100 * x):.{digits}f}"


def ci3(c) -> str:
    return f"{f3(c[0])} to {f3(c[1])}"


def pct(x, digits=1) -> str:
    return f"{100 * x:.{digits}f}%"


def n0(x) -> str:
    return f"{x:,}"


def sec(x) -> str:
    return f"{x:.1f}"


def citep(*keys) -> str:
    return "(" + "; ".join(f'<a href="#ref-{k}">{REFS[k][0]}, {REFS[k][1]}</a>' for k in keys) + ")"


TN: dict = {}


def number_tables(d):
    keys = ["config", "splits", "test", "source", "devtest", "mini", "ceiling"] + (["agent"] if agent_done(d) else [])
    TN.clear()
    TN.update({k: i for i, k in enumerate(keys, 1)})


def tref(key) -> str:
    return f'<a href="#table-{key}">Table {TN[key]}</a>'


def caption(key, text) -> str:
    return f'<p class="caption" id="table-{key}"><b>Table {TN[key]}.</b> {text}</p>'


def table(head, rows, text_cols=()):
    return s8.table(head, rows, text_cols=text_cols)


def cell(a, m):
    """A score with its 95% interval underneath (on narrow screens) or beside it."""
    c = a["interval_95"][m]
    return f'{f3(a[m])} <span class="thsub">[{f3(c[0])}, {f3(c[1])}]</span>'


def compare(v, other):
    """'6.5 points higher than X', '15.2 points lower than X' or 'not clearly different from X (+0.8 points)'."""
    lo, hi = v["interval_95"]
    if lo > 0:
        return f"{mag(v['delta'])} points higher than {other} (95% CI {ci(v['interval_95'])})"
    if hi < 0:
        return f"{mag(v['delta'])} points lower than {other} (95% CI {ci(v['interval_95'])})"
    return f"not clearly different from {other} ({pts(v['delta'])} points, 95% CI {ci(v['interval_95'])})"


# ------------------------------------------------------------------ derived values and checks

def agent_done(d):
    return d["dev"].get("status") == "complete" and "agent" in d["dev"]


def shared_sources(d):
    return [s for s, _ in SOURCES if s in d["dev"]["pipeline"]["by_source"]]


def derived(d):
    """Every value on the page that is not itself in the public data file."""
    t, dv = d["test"]["pipeline"], d["dev"]["pipeline"]
    out = {
        "all questions": d["splits"]["dev"]["questions"] + d["splits"]["test"]["questions"],
        "test answers without evidence": t["questions"] - t["answered"],
        "test F1 on the sources of the development split": mean(t["by_source"][s]["f1"] for s in shared_sources(d)),
        "development minus test F1": dv["f1"] - t["f1"],
    }
    if agent_done(d):
        a = d["dev"]["agent"]
        out["agent answers without evidence"] = a["questions"] - a["answered"]
    return out


def check_prose(d):
    """The page states these directions in fixed words. Stop if the data say otherwise."""
    t, m, c = d["test"], d["mini776"], d["test"]["sentence_ceiling"]
    p, arms = m["paired"], m["arms"]
    dev_sources = shared_sources(d)
    claims = {
        "F1 below Agent Studio": p["pipeline-agent-studio"]["f1"]["interval_95"][1] < 0,
        "F1 below mini-swe-agent": p["pipeline-mini-swe-agent"]["f1"]["interval_95"][1] < 0,
        "precision below both": all(p[k]["precision"]["interval_95"][1] < 0 for k, _ in S3_PAIRS),
        "recall not clearly different from mini-swe-agent": p["pipeline-mini-swe-agent"]["recall"]["interval_95"][0]
        < 0 < p["pipeline-mini-swe-agent"]["recall"]["interval_95"][1],
        "recall higher than Agent Studio": p["pipeline-agent-studio"]["recall"]["interval_95"][0] > 0,
        "above BM25": t["pipeline_minus_bm25"]["f1"]["interval_95"][0] > 0,
        "every citation valid": t["pipeline"]["valid_citations"] == t["pipeline"]["checked_citations"] > 0,
        "threshold 0 shows every statement": t["pipeline"].get("unsupported_claims", 0) == 0
        and d["frozen"]["threshold"] == 0,
        "error kinds add up": sum(t["pipeline_errors"].values()) == t["pipeline"]["errors"],
        "dev above test": d["dev"]["pipeline"]["f1"] > t["pipeline"]["f1"],
        "PrivacyQA only in test": "privacy_qa" not in dev_sources and "privacy_qa" in t["pipeline"]["by_source"],
        "PrivacyQA hardest on test": min(t["pipeline"]["by_source"], key=lambda s: t["pipeline"]["by_source"][s]["f1"])
        == "privacy_qa",
        "mini all in test": d["splits"]["mini776"]["in_test"] == d["splits"]["mini776"]["questions"],
        "selection is most of the precision gap": c["precision"] - t["pipeline"]["precision"] > 1 - c["precision"],
        "mini ceiling above both harnesses": all(m["sentence_ceiling"]["precision"] > arms[k]["precision"]
                                                 for k in ("agent-studio", "mini-swe-agent")),
        "Agent Studio slower": arms["agent-studio"]["mean_seconds"] > arms["pipeline"]["mean_seconds"],
        "mini-swe-agent time not recorded": arms["mini-swe-agent"].get("mean_seconds") is None,
        "S3 harnesses searched fewer documents": m["documents_searched"]["agent-studio"]
        < m["documents_searched"]["pipeline"],
    }
    wrong = [k for k, ok in claims.items() if not ok]
    if wrong:
        raise SystemExit(f"the page text no longer matches the data: {wrong}")


def visible_text(page, for_check=False):
    """Visible text of a built page, one block per line: no styles, scripts, navigation, footer, figure tracks, axis
    ticks or reference list. For the number check, citations and heading numbers are removed too."""
    t = re.sub(r"<(style|script|nav|footer|svg)\b.*?</\1>", " ", page, flags=re.S)
    t = re.sub(r'<ul class="bib">.*?</ul>|<div class="ticks">.*?</div>|<title>.*?</title>', " ", t, flags=re.S)
    if for_check:
        t = re.sub(r'<a href="#ref-[^"]+">.*?</a>', " ", t, flags=re.S)
        t = re.sub(r"(<h[23][^>]*>)\d+(?:\.\d+)?\s", r"\1", t)
    t = re.sub(r"</?(?:p|li|h1|h2|h3|td|th|tr|figcaption|caption|div|section|header|ul|ol|table)\b[^>]*>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return "\n".join(line for line in (re.sub(r"\s+", " ", x).strip() for x in t.split("\n")) if line)


NUMBER = re.compile(r"(?<![\w.\-/])[−+]?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(%?)(?!\w)")
NOT_DATA = [r"Gemma 4 31B", r"\b8-bit\b", r"95% CIs?", r"95% confidence intervals?", r"score × 100", r"\bTable \d+",
            r"\bFigure \d+", r"\bSections? \d+(?:\.\d+)?"]


def check_numbers(page, d):
    """Every number in the visible text must round from a number in the public data file or from derived(d)."""
    text = visible_text(page, for_check=True)
    strings, values = [], []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                strings.append(str(k)), walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            strings.append(x)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            values.append(float(x))
    walk(d)
    values += list(derived(d).values())
    values += [float(n) for k in d["test"]["pipeline_errors"] for n in re.findall(r"\d+", k)]
    if agent_done(d):
        values += [float(n) for k in d["dev"].get("agent_errors", {}) for n in re.findall(r"\d+", k)]
    bad = [x for x in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text) if not any(x in s for s in strings)]
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    for pat in NOT_DATA:
        text = re.sub(pat, " ", text)
    checked = 0
    for match in NUMBER.finditer(text):
        num, percent = match.group(1), match.group(2)
        digits = len(num.split(".")[1]) if "." in num else 0
        v = float(num.replace(",", ""))
        scales = (100,) if percent else (1, 100)
        checked += 1
        if not any(abs(round(abs(x) * s, digits) - v) < 1e-9 for x in values for s in scales):
            bad.append(f"{match.group(0)} in '…{text[max(0, match.start() - 60):match.end() + 20]}…'")
    return checked, bad


# ------------------------------------------------------------------ page sections

def abstract(d):
    t, p, s = d["test"], d["mini776"]["paired"], d["splits"]
    pa, pm = p["pipeline-agent-studio"]["f1"], p["pipeline-mini-swe-agent"]["f1"]
    tp = t["pipeline"]
    return (
        "We evaluate Legal RAG, a retrieval system that answers questions about legal documents with short statements, "
        f"each citing whole sentences of the source. We fixed its configuration on the {n0(s['dev']['questions'])} "
        f"development questions of LegalBench-RAG and then ran it once on {n0(s['test']['questions'])} held-out test "
        f"questions over the same {n0(d['corpus']['documents'])} documents. On the test split it reached a "
        f"character-level F1 of {f3(tp['f1'])} (95% CI {ci3(tp['interval_95']['f1'])}), against {f3(t['bm25']['f1'])} "
        f"for a BM25 baseline, and all {n0(tp['checked_citations'])} citations resolved to real sentences. On the "
        f"{n0(s['mini776']['questions'])} questions of LegalBench-RAG-mini, with the same model and scorer, Legal RAG "
        "scored below both agent harnesses of our earlier comparison. Its F1 was "
        f"{mag(pa['delta'])} points lower than Agent Studio's (95% CI {ci(pa['interval_95'])}) and "
        f"{mag(pm['delta'])} points lower than mini-swe-agent's ({ci(pm['interval_95'])}). It found about as much of "
        "each answer as mini-swe-agent but cited more text outside it. An exploratory analysis shows that citing whole "
        f"sentences limits precision only to {f3(t['sentence_ceiling']['precision'])}, so most of the gap lies in "
        "which sentences are cited.")


def introduction(d):
    t, p, s, a = d["test"], d["mini776"]["paired"], d["splits"], d["mini776"]["arms"]
    tp, u = t["pipeline"], t["unsupported_at_threshold"]
    pb = t["pipeline_minus_bm25"]["f1"]
    pa, pm = p["pipeline-agent-studio"], p["pipeline-mini-swe-agent"]
    return (
        "<p>An agent harness is the software that connects a language model to its tools. Our earlier "
        f'<a href="{HARNESS_STUDY}">harness comparison</a> tested two harnesses on legal evidence retrieval, with the '
        "model held fixed. "
        "mini-swe-agent, which searches the documents with shell commands, obtained higher precision and recall than our "
        "Agent Studio with every model. With some models, many of Agent Studio's quotes could not be found in the "
        "documents at all.</p>"
        "<p>Legal RAG is a separate system that we designed after that result. It routes each question to the document it "
        "names and, when the routing score passes a threshold, searches only that document. It combines keyword and "
        "dense search, and has the model cite sentence identifiers instead of "
        f"writing quotes. We published the design of this study on {RECORDED['design_published']}, chose every setting "
        f"on a development split, froze the configuration on {RECORDED['configuration_frozen']}, and only then ran the "
        "test questions. The main findings are:</p>"
        + ol([f"On {n0(s['test']['questions'])} held-out test questions, F1 was {f3(tp['f1'])} (95% CI "
              f"{ci3(tp['interval_95']['f1'])}), {mag(pb['delta'])} points above the BM25 baseline "
              f"(95% CI {ci(pb['interval_95'])}).",
              f"Every one of the {n0(tp['checked_citations'])} citations was valid. A support model judged "
              f"{pct(u['unsupported_claim_rate'])} of the statements unsupported ({n0(u['unsupported_claims'])} of "
              f"{n0(u['claims'])}).",
              f"On the {n0(s['mini776']['questions'])} questions shared with the harness comparison, Legal RAG scored "
              f"below both harnesses on F1. Its precision was {mag(pa['precision']['delta'])} points lower than Agent Studio's and "
              f"{mag(pm['precision']['delta'])} points lower than mini-swe-agent's. It took "
              f"{sec(a['pipeline']['mean_seconds'])} seconds per question, against "
              f"{sec(a['agent-studio']['mean_seconds'])} for Agent Studio, measured in a different setup.",
              "Citing whole sentences is not the main limit. A system that cites exactly the sentences that overlap "
              f"the answer would reach precision {f3(t['sentence_ceiling']['precision'])} on the test split, against "
              f"{f3(tp['precision'])} for Legal RAG."]))


def config_table(d):
    fz, st = d["frozen"], d["settings"]
    rows = [
        ("Mode", f"{esc(fz['mode'].capitalize())}: one generator call over the retrieved sentences"),
        ("Routing", f"Search only the best-matching document if its score is at least {fz['route_min_score']:.2f} "
                    f"and its lead over the next document is at least {fz['route_min_margin']:.2f}, so any lead "
                    "suffices; otherwise search all documents"),
        ("Search", "BM25 and dense rankings combined, then reranked by "
                   f"<code>{esc(MODELS['reranker'])}</code>" if fz["rerank"] else "BM25 and dense rankings combined"),
        ("Passages kept", f"k = {fz['k']}"),
        ("Support threshold", f"{fz['threshold']:.1f}: every statement stays in the answer and in the evidence"),
        ("Evidence budget", f"{n0(st['evidence_budget'])} characters of whole cited sentences"),
        ("Generator", f"Gemma 4 31B, 8-bit weights (Q8_0), llama.cpp {citep('ggml2023')} on one {esc(MODELS['gpu'])}, "
                      f"temperature {st['temperature']}, reasoning off"),
        ("Embeddings", f"<code>{esc(MODELS['embedder'])}</code>"),
        ("Support check", f"<code>{esc(MODELS['support'])}</code> {citep('tang2024')}"),
    ]
    return (caption("config", f"The configuration frozen on {RECORDED['configuration_frozen']}. All settings were "
                              "chosen on the development split.")
            + table(("Component", "Setting"), rows, text_cols=(1,)))


def splits_table(d):
    sp = d["splits"]
    both = lambda x: f"{n0(x['questions'])} ({n0(x['documents'])})"
    cnt = lambda n, s: both(sp[n]["by_source"][s]) if s in sp[n]["by_source"] else "none"
    rows = [(NAME[s], cnt("dev", s), cnt("test", s)) for s, _ in SOURCES]
    rows.append(("All", both(sp["dev"]), both(sp["test"])))
    return (caption("splits", "Questions in each split, with the number of documents in parentheses. No document has "
                              "questions in both splits.")
            + table(("Source", "Development", "Test"), rows))


def method(d):
    sp, fz, st = d["splits"], d["frozen"], d["settings"]
    dv = derived(d)
    mini = sp["mini776"]
    return (
        '<h3 id="system">2.1 System</h3>'
        "<p>Legal RAG splits each document into sentences and gives each sentence a stable identifier and its exact "
        "character offsets. A router first compares the document named in the question with the titles and one-line "
        "summaries of all documents. If the best match passes two thresholds, search is restricted to that document; "
        f"otherwise all documents are searched. Search combines a keyword ranking, BM25 {citep('robertson2009')}, with "
        "a ranking by text embeddings, reranks the passages with a second model, and keeps the "
        f"{fz['k']} best passages.</p>"
        "<p>In pipeline mode the generator then makes one call. It sees the passages as numbered sentences and answers "
        "with short statements, each citing sentence identifiers, or with no statement if the answer is not there. "
        "The server replaces each identifier with the exact sentence, so the model never writes quoted text. An answer "
        "that is not valid, for example one that cites an identifier it was not shown, gets one retry. The evidence is "
        f"the cited sentences, taken whole in answer order up to {n0(st['evidence_budget'])} characters. A support "
        f"model, MiniCheck {citep('tang2024')}, scores each statement against its cited sentences. With the frozen "
        f"support threshold of {fz['threshold']:.1f}, the score never removes a statement; it only marks statements "
        "that may be unsupported. In agent mode, used only in Section 3.6, the generator instead calls search tools "
        f"itself before it answers. {tref('config')} lists the frozen settings.</p>"
        + config_table(d)
        + '<h3 id="data">2.2 Data</h3>'
        f"<p>LegalBench-RAG {citep('pipitone2024')} has {n0(dv['all questions'])} questions over "
        f"{n0(d['corpus']['documents'])} documents. Each question names one document and marks its answer as exact "
        f"character spans. The questions come from PrivacyQA {citep('ravichander2019')}, ContractNLI "
        f"{citep('koreeda2021')}, MAUD {citep('wang2023')} and CUAD {citep('hendrycks2021')}. We split the questions "
        f"by document into a development split of {n0(sp['dev']['questions'])} questions, used for all tuning, and a "
        f"test split of {n0(sp['test']['questions'])} questions ({tref('splits')}). The development split has no "
        f"PrivacyQA questions, because all {sp['test']['by_source']['privacy_qa']['documents']} PrivacyQA documents "
        f"fell in the test split. The {n0(mini['questions'])} questions of LegalBench-RAG-mini, used in the harness "
        f"comparison, cover "
        f"{mini['documents']} documents and all belong to the test split.</p>"
        + splits_table(d)
        + '<h3 id="procedure">2.3 Procedure</h3>'
        f"<p>We published the design of the study on {RECORDED['design_published']}. It named the test split, the "
        "metrics and the comparisons with BM25 and the two agent harnesses. We then chose every setting in "
        f"{tref('config')} on the development split. The support threshold followed a rule fixed before any run was "
        "scored: the highest development F1, with near ties going to the larger threshold. Every threshold above "
        f"{fz['threshold']:.1f} lowered development F1, so the rule chose {fz['threshold']:.1f}. We froze the "
        f"configuration on {RECORDED['configuration_frozen']} and then ran the test questions once. Before the test "
        f"run we also fixed that we would report the share of statements that MiniCheck scores below "
        f"{st['unsupported_threshold']:.1f}.</p>"
        + '<h3 id="comparisons">2.4 Comparisons</h3>'
        "<p><b>BM25 baseline.</b> The baseline published with LegalBench-RAG, which the harness comparison also "
        "reports, ranks "
        f"{st['bm25_window_characters']}-character windows of the documents, with file names included, by BM25 and "
        f"returns the {st['bm25_windows']} best windows, the same {n0(st['evidence_budget'])}-character budget as Legal "
        f"RAG. We ran it over "
        f"all {n0(d['corpus']['documents'])} documents on the test split.</p>"
        "<p><b>Agent harnesses.</b> The harness comparison ran Gemma 4 31B under two harnesses on the questions of "
        "LegalBench-RAG-mini: "
        f'<a href="agent-studio.html">Agent Studio</a>, our task-specific harness, and mini-swe-agent '
        f"{citep('minisweagent2026')}, which searches with shell commands. We rescored their saved answers with our "
        "scorer, which reproduces the published scores of that comparison. Both harnesses searched only the "
        f"{mini['documents']} documents of the mini set.</p>"
        '<h3 id="metrics">2.5 Metrics</h3>'
        "<p>Precision is the share of the cited characters that fall inside the reference spans. Recall is the share "
        "of the reference characters that were cited. F1 is their harmonic mean, computed per question and then "
        "averaged. We use the benchmark authors' scorer, average within each source and give the sources equal "
        "weight. An answer without evidence scores zero. The 95% confidence intervals (CI) come from a bootstrap "
        f"{citep('efron1993')} that resamples whole documents within each source, since questions about one document "
        "are related. Differences between systems are paired by question and given in points (score × 100).</p>"
        "<p>We also report four other measures. Routing accuracy is the share of questions whose search was restricted "
        "to a reference document. Document hit is the share whose evidence includes text from a reference document. "
        "Sentence recall is the share of the sentences overlapping a reference span that the answer cited. A citation "
        "is valid if its identifier resolves to a sentence of the named document with matching text and offsets.</p>")


def test_table(d):
    t = d["test"]
    rows = [("Legal RAG", *[cell(t["pipeline"], m) for m in METRICS]),
            ("BM25 baseline", *[cell(t["bm25"], m) for m in METRICS])]
    return (caption("test", f"Scores on the {n0(d['splits']['test']['questions'])} test questions, with 95% CIs in "
                            "brackets.")
            + table(("System", "F1", "Precision", "Recall"), rows))


def source_table(d):
    t = d["test"]["pipeline"]
    rows = [(NAME[s], *[f3(t["by_source"][s][m]) for m in METRICS + ("sentence_recall",)]) for s, _ in SOURCES]
    return (caption("source", f"Legal RAG on the test split, by source ({tref('splits')} gives the number of "
                              "questions). Per-source CIs were not computed.")
            + table(("Source", "F1", "Precision", "Recall", "Sentence recall"), rows))


def devtest_table(d):
    t, dv, dd = d["test"]["pipeline"], d["dev"]["pipeline"], derived(d)
    shared = shared_sources(d)
    rows = [(NAME[s], f3(dv["by_source"][s]["f1"]) if s in shared else "none", f3(t["by_source"][s]["f1"]))
            for s, _ in SOURCES]
    rows += [("All sources of the split", f3(dv["f1"]), f3(t["f1"])),
             (f"The {len(shared)} sources of the development split" if len(shared) != 3 else
              "The three sources of the development split", f3(dv["f1"]),
              f3(dd["test F1 on the sources of the development split"]))]
    return (caption("devtest", "F1 of the frozen configuration on the development and test splits. Sources have "
                               "equal weight.")
            + table(("Source", "Development", "Test"), rows))


def mini_table(d):
    m = d["mini776"]
    a, docs = m["arms"], m["documents_searched"]
    secs = lambda k: ("not recorded" if a[k].get("mean_seconds") is None else
                      sec(a[k]["mean_seconds"]) if a[k]["mean_seconds"] >= 0.05 else f"{a[k]['mean_seconds']:.3f}")
    rows = [(label, n0(docs[k]), *[f3(a[k][x]) for x in METRICS], secs(k)) for k, label in MINI_ARMS]
    return (caption("mini", f"The {n0(d['splits']['mini776']['questions'])} questions of LegalBench-RAG-mini. All "
                            "language-model systems use Gemma 4 31B. Seconds are the mean time per question. Paired "
                            "differences with 95% CIs are in Figure 1.")
            + table(("System", "Documents searched", "F1", "Precision", "Recall", "Seconds"), rows))


def ceiling_table(d):
    c, cm = d["test"]["sentence_ceiling"], d["mini776"]["sentence_ceiling"]
    t, mp = d["test"]["pipeline"], d["mini776"]["arms"]["pipeline"]
    rows = [(x.capitalize() if x != "f1" else "F1", f3(c[x]), f3(t[x]), f3(cm[x]), f3(mp[x])) for x in
            ("precision", "recall", "f1")]
    return (caption("ceiling", "Sentence ceiling and observed scores of Legal RAG. The ceiling ignores the evidence "
                               "budget.")
            + table(("Measure", "Test, ceiling", "Test, Legal RAG", "Mini, ceiling", "Mini, Legal RAG"), rows))


def diff_chart(d):
    """Figure 1: paired differences on the mini set (points) with 95% CIs, as dots and whiskers; the layout of the S8
    report's Figure 1. Each value is also printed at the end of its row."""
    paired = d["mini776"]["paired"]
    bounds = [abs(100 * x) for key, _ in S3_PAIRS for m in METRICS for x in paired[key][m]["interval_95"]]
    top = 5 * math.ceil(max(bounds) / 5)
    pos = lambda v: (100 * v + top) / (2 * top) * 100
    tick_vals = list(range(-top, top + 1, 5))
    grid = "".join(f'<line class="g" x1="{pos(t / 100):.2f}%" x2="{pos(t / 100):.2f}%" y1="0" y2="100%"/>'
                   for t in tick_vals if t)
    zero = f'<line class="z" x1="{pos(0):.2f}%" x2="{pos(0):.2f}%" y1="0" y2="100%"/>'
    ticks = "".join(f'<span class="{"minor" if t % 10 else "major"}" style="left:{pos(t / 100):.2f}%">'
                    f'{s8.minus(f"{t:+d}") if t else "0"}</span>' for t in tick_vals)
    names = {"f1": "F1", "precision": "Precision", "recall": "Recall"}
    groups = []
    for key, title in S3_PAIRS:
        rows = []
        for m in METRICS:
            v = paired[key][m]
            lo, hi, x = pos(v["interval_95"][0]), pos(v["interval_95"][1]), pos(v["delta"])
            tip = f"{names[m]}, {title.lower()}: {pts(v['delta'])} points (95% CI {ci(v['interval_95'])})"
            rows.append(
                f'<div class="dw-row {m}" title="{esc(tip)}"><span class="rname">{names[m]}</span>'
                f'<svg class="dw-track" aria-hidden="true" focusable="false">{grid}{zero}'
                f'<line class="w" x1="{lo:.2f}%" x2="{hi:.2f}%" y1="11" y2="11"/>'
                f'<line class="w" x1="{lo:.2f}%" x2="{lo:.2f}%" y1="7" y2="15"/>'
                f'<line class="w" x1="{hi:.2f}%" x2="{hi:.2f}%" y1="7" y2="15"/>'
                f'<circle class="d" cx="{x:.2f}%" cy="11" r="5"/></svg>'
                f'<span class="val">{pts(v["delta"])}</span></div>')
        groups.append(f'<div class="dw-grp"><p class="glabel">{esc(title)}</p>{"".join(rows)}</div>')
    axis = f'<div class="dw-axis" aria-hidden="true"><span></span><div class="ticks">{ticks}</div><span></span></div>'
    return (f'<div class="dw" role="group" aria-label="Paired differences in F1, precision and recall with 95% '
            f'confidence intervals; each value is printed at the end of its row.">{"".join(groups)}{axis}'
            '<p class="dw-xlabel">Difference in points (score × 100). Right of 0 favours Legal RAG.</p></div>')


ERROR_WORDS = {"invalid JSON object": "were not a valid JSON object", "more than 16 claims": "had more than 16 statements",
               "unknown sentence ID": "cited an unknown sentence identifier"}


def error_list(errs):
    """'120 were not a valid JSON object, 4 had more than 16 statements and 2 cited an unknown sentence identifier'."""
    items = [f"{n0(n)} {ERROR_WORDS.get(k, 'ended with the error: ' + esc(k))}"
             for k, n in sorted(errs.items(), key=lambda kv: -kv[1])]
    return (", ".join(items[:-1]) + " and " + items[-1]) if len(items) > 1 else "".join(items)


def agent_section(d):
    dv = d["dev"]
    head = (f"<p>This comparison was not part of the published design. On {RECORDED['agent_mode_dev_decided']}, after "
            "the configuration was frozen, we decided to also run agent mode on the "
            f"{n0(d['splits']['dev']['questions'])} development questions. It uses only the development split, so it "
            "cannot change the frozen configuration or the test results.</p>")
    if not agent_done(d):
        return head + ("<p>The agent-mode run is still in progress. This section will report it, against the pipeline "
                       "at the frozen support threshold, when the run is complete.</p>")
    a, p, diff = dv["agent"], dv["pipeline"], dv["agent_minus_pipeline"]
    other = "the pipeline's"
    errs = dv.get("agent_errors") or {}
    err_text = ""
    if a.get("errors"):
        err_text = (f" Of the agent-mode answers, {n0(a['errors'])} stayed invalid after the retry"
                    + (f": {error_list(errs)}." if errs else "."))
    secs = (f" Agent mode took {sec(a['mean_seconds'])} seconds per question on average, against "
            f"{sec(p['mean_seconds'])} for the pipeline." if a.get("mean_seconds") and p.get("mean_seconds") else "")
    rows = [(label, *[cell(x, m) for m in METRICS], n0(x["answered"]))
            for label, x in (("Pipeline", p), ("Agent", a))]
    return (head
            + f"<p>{tref('agent')} gives both modes on the development split, with the pipeline at support threshold "
              f"{d['frozen']['threshold']:.1f}. The F1 of agent mode was {compare(diff['f1'], other)}. Its "
              f"precision was {compare(diff['precision'], other)}, and its recall "
              f"{compare(diff['recall'], other)}.{secs}{err_text} The pipeline's settings were chosen on these "
              "questions, which favours it in this comparison. Neither figure is a test result.</p>"
            + caption("agent", f"Pipeline and agent mode on the {n0(d['splits']['dev']['questions'])} development "
                               "questions, with 95% CIs in brackets. Answered counts the answers with evidence.")
            + table(("Mode", "F1", "Precision", "Recall", "Answered"), rows))


def results(d):
    t, m, dv, dd = d["test"], d["mini776"], d["dev"]["pipeline"], derived(d)
    tp, bm, pb = t["pipeline"], t["bm25"], t["pipeline_minus_bm25"]
    u, errs, st = t["unsupported_at_threshold"], t["pipeline_errors"], d["settings"]
    by = tp["by_source"]
    lo_src, hi_src = min(by, key=lambda s: by[s]["f1"]), max(by, key=lambda s: by[s]["f1"])
    err_text = error_list(errs)
    a, p = m["arms"], m["paired"]
    pa, pm = p["pipeline-agent-studio"], p["pipeline-mini-swe-agent"]
    c, cm = t["sentence_ceiling"], m["sentence_ceiling"]
    cby = c["by_source"]
    ob = t["over_budget_only"]
    gpus = "one GPU" if st["gpus"] == 1 else f"{st['gpus']} GPUs"
    rec_a, rec_m = compare(pa["recall"], "Agent Studio's"), compare(pm["recall"], "mini-swe-agent's")
    c_lo, c_hi = min(cby, key=lambda s: cby[s]["precision"]), max(cby, key=lambda s: cby[s]["precision"])
    return (
        '<h3 id="test-results">3.1 Held-out test</h3>'
        f"<p>Legal RAG reached F1 {f3(tp['f1'])}, precision {f3(tp['precision'])} and recall {f3(tp['recall'])} "
        f"({tref('test')}). The BM25 baseline reached F1 {f3(bm['f1'])}, and the paired difference was "
        f"{pts(pb['f1']['delta'])} points (95% CI {ci(pb['f1']['interval_95'])}). Routing accuracy was "
        f"{f3(tp['routing_accuracy'])}, document hit {f3(tp['document_hit'])} and sentence recall "
        f"{f3(tp['sentence_recall'])}. F1 ranged from {f3(by[lo_src]['f1'])} on {NAME[lo_src]} to "
        f"{f3(by[hi_src]['f1'])} on {NAME[hi_src]} ({tref('source')}).</p>"
        + test_table(d)
        + f"<p>Of the {n0(tp['questions'])} answers, {n0(tp['answered'])} returned evidence and "
          f"{n0(dd['test answers without evidence'])} returned none. The latter include {n0(tp['errors'])} answers that "
          f"stayed invalid after the retry: {err_text}. All answers without evidence score zero. Legal RAG took "
          f"{sec(tp['mean_seconds'])} seconds per question on average (median {sec(tp['median_seconds'])}), including "
          f"routing, search, generation and the support check, on {gpus}.</p>"
        + source_table(d)
        + '<h3 id="citations">3.2 Citations and unsupported statements</h3>'
        f"<p>Every citation was valid: all {n0(tp['checked_citations'])} cited identifiers resolved to a sentence of "
        f"the named document, with matching text and offsets. MiniCheck scored each of the {n0(u['claims'])} test "
        f"statements against its cited sentences. At the report threshold of "
        f"{st['unsupported_threshold']:.1f}, fixed before the test run, it judged {n0(u['unsupported_claims'])} statements "
        f"({pct(u['unsupported_claim_rate'])}) unsupported. Because the frozen support threshold is "
        f"{d['frozen']['threshold']:.1f}, these statements stayed in the answers and their citations stayed in the "
        "evidence; the check only marks them for the reader. Had the statements below "
        f"{st['unsupported_threshold']:.1f} been removed with their citations, test F1 would have been "
        f"{f3(u['f1'])}, and {n0(u['answered'])} questions instead of {n0(tp['answered'])} would have had evidence.</p>"
        + '<h3 id="dev-test">3.3 From development to test</h3>'
        f"<p>On the development split the frozen configuration reached F1 {f3(dv['f1'])} (95% CI "
        f"{ci3(dv['interval_95']['f1'])}). The test F1 was {mag(dd['development minus test F1'])} points lower. We "
        "chose the settings by their development F1, so that figure is optimistic. The two figures also average "
        f"different sources. The development split has no {NAME['privacy_qa']} questions, and {NAME['privacy_qa']} was "
        f"the hardest source on test (F1 {f3(by['privacy_qa']['f1'])}). Over the sources of the development split, "
        f"the test F1 was {f3(dd['test F1 on the sources of the development split'])} ({tref('devtest')}).</p>"
        + devtest_table(d)
        + '<h3 id="harnesses">3.4 Comparison with the agent harnesses</h3>'
        f"<p>{tref('mini')} compares Legal RAG with the saved answers of the harness comparison, from Gemma 4 31B "
        "under Agent Studio and "
        f"mini-swe-agent on the {n0(d['splits']['mini776']['questions'])} questions of LegalBench-RAG-mini. The same "
        "scorer was used for all, and Figure 1 gives the differences paired by question.</p>"
        f"<p>On F1, Legal RAG was below both harnesses: {compare(pa['f1'], 'Agent Studio')} and "
        f"{compare(pm['f1'], 'mini-swe-agent')}. Its recall was {rec_a} and {rec_m}. Its precision was {mag(pa['precision']['delta'])} points lower "
        f"than Agent Studio's and {mag(pm['precision']['delta'])} points lower than mini-swe-agent's. Legal RAG found "
        "about as much of each answer as the better harness but cited more text outside it, and the metric counts "
        "every extra character against precision.</p>"
        + mini_table(d)
        + '<figure class="figure-card" id="figure-1">' + diff_chart(d)
        + f"<figcaption><b>Figure 1.</b> Paired differences on the {n0(d['splits']['mini776']['questions'])} questions "
          "of LegalBench-RAG-mini. Dots are estimates and whiskers are 95% CIs. F1 is in the accent colour."
          "</figcaption></figure>"
        + "<p>The setups differ in ways that limit this comparison:</p>"
        + ul([f"The agent harnesses searched only the {n0(m['documents_searched']['agent-studio'])} documents of the "
              f"mini set, while Legal RAG routed among all {n0(m['documents_searched']['pipeline'])}. Its routing "
              f"accuracy on these questions was {f3(a['pipeline']['routing_accuracy'])}.",
              f"Legal RAG took {sec(a['pipeline']['mean_seconds'])} seconds per question and Agent Studio "
              f"{sec(a['agent-studio']['mean_seconds'])}, but the two were measured in different runs on different "
              "serving setups. The saved results of the harness comparison do not record the time of mini-swe-agent, "
              "so we do not report it.",
              "Each harness ran once in the harness comparison, and we ran Legal RAG once.",
              "The agent harnesses could call tools many times per question. The pipeline makes one generator call, plus "
              "a retry for an invalid answer."])
        + '<h3 id="ceiling">3.5 Sentence ceiling (exploratory)</h3>'
        "<p>We planned this analysis after the test results. Legal RAG cites whole sentences, but a reference span can start or "
        "end inside a sentence. To measure how much this alone limits the scores, we scored a hypothetical system that "
        "cites exactly the sentences of our index that overlap each reference span. We call its scores the sentence "
        "ceiling. "
        f"On the test split it reached precision {f3(c['precision'])}, recall {f3(c['recall'])} and F1 "
        f"{f3(c['f1'])} ({tref('ceiling')}). Ceiling precision was lowest on {NAME[c_lo]} "
        f"({f3(cby[c_lo]['precision'])}) and highest on {NAME[c_hi]} ({f3(cby[c_hi]['precision'])}). The ceiling "
        f"ignores the {n0(st['evidence_budget'])}-character budget. In {n0(c['over_budget'])} of the "
        f"{n0(tp['questions'])} test questions the reference sentences together exceed it, so no answer within the "
        "budget can reach the ceiling on those questions.</p>"
        f"<p>The ceiling precision of {f3(c['precision'])} lies far above the observed {f3(tp['precision'])}. On the "
        f"mini set the ceiling precision was {f3(cm['precision'])}, also above the precision of both agent harnesses "
        f"({f3(a['agent-studio']['precision'])} and {f3(a['mini-swe-agent']['precision'])}), which quote free text. "
        "Citing whole sentences therefore explains the smaller part of the gap to perfect precision. Most of the gap "
        "comes from which sentences Legal RAG cites.</p>"
        f"<p>The budget also causes a loss of its own. In {n0(ob['total'])} test questions the answer had supported "
        "statements with valid citations, but every cited sentence alone was longer than the "
        f"{n0(st['evidence_budget'])}-character budget, so Legal RAG returned no evidence and the question scored zero. "
        f"{n0(ob['by_source'].get('maud', 0))} of them were {NAME['maud']} questions, whose merger agreements contain "
        "very long sentences.</p>"
        + ceiling_table(d)
        + '<h3 id="agent">3.6 Pipeline and agent mode on the development split (deviation)</h3>'
        + agent_section(d))


def limitations(d):
    return (
        ul(["Each system ran once. The CIs do not cover run-to-run variation.",
            "The questions of LegalBench-RAG name their document, which helps routing. Questions that do not name a "
            "document may route less well.",
            "The comparison with the agent harnesses is not fully controlled. Besides the differences listed in "
            "Section 3.4, the harness comparison served the model with an earlier llama.cpp build.",
            "The metric counts every extra character against precision. A metric that weights recall more would "
            "favour Legal RAG in the comparison with the agent harnesses.",
            "Unsupported statements were judged by MiniCheck, a model, and not by people."])
        + '<h3 id="deviations">4.1 Deviations from the plan</h3>'
        + ul([f"Agent mode on the development split was added on {RECORDED['agent_mode_dev_decided']}, after the "
              "freeze, and is reported for that split only (Section 3.6).",
              "The sentence ceiling and the count of answers lost to the evidence budget (Section 3.5) were added "
              "after the test results.",
              "The comparison with the agent harnesses uses their saved answers rather than new runs."]))


def conclusion(d):
    t, p, a = d["test"], d["mini776"]["paired"], d["mini776"]["arms"]
    pa, pm = p["pipeline-agent-studio"]["f1"], p["pipeline-mini-swe-agent"]["f1"]
    return (
        f"<p>With its configuration frozen on development questions, Legal RAG reached F1 {f3(t['pipeline']['f1'])} on "
        f"{n0(d['splits']['test']['questions'])} held-out test questions, against {f3(t['bm25']['f1'])} for BM25, and "
        "every citation resolved to a real sentence. It did not improve on the agent harnesses of our earlier "
        f"comparison. On the shared questions, its F1 was below both, by {mag(pa['delta'])} points against Agent Studio and "
        f"{mag(pm['delta'])} points against mini-swe-agent. It found about as much of each answer but cited more text "
        "outside it. Citing whole sentences is not the main cause, since an exact sentence selector would reach "
        f"precision {f3(t['sentence_ceiling']['precision'])}. The parts to improve are the choice of sentences and the handling of sentences longer than the evidence "
        "budget.</p>")


def code_and_data(d):
    return (
        '<p>Aggregate results are in <a href="data/s9-results.json">data/s9-results.json</a>. Per-question outputs, '
        "question text and the test reference spans are not released. The code is in <code>products/legal-rag/</code> "
        "of the project repository: the system in <code>legal_rag/</code>, the runner in <code>eval/run.py</code>, the "
        "scorer in <code>eval/score.py</code> and the aggregates in <code>eval/s9_report.py</code>. This page is built "
        "by <code>site/s9_report.py</code>. The SHA-256 of the evaluation index begins "
        f"<code>{esc(d['index_sha256_prefix'])}</code>. Data generated {esc(d['generated'])}.</p>")


def references_html() -> str:
    items = sorted(REFS.items(), key=lambda kv: kv[1][0].lower())
    return ('<ul class="bib">' + "".join(
        f'<li id="ref-{k}">{entry} <a href="{url}">{esc(url.split("//", 1)[1])}</a></li>'
        for k, (_, _, entry, url) in items) + "</ul>")


CSS = s8.CSS + """
.paper .caption code{font-size:.88em}
table.data td code{overflow-wrap:anywhere}
@media (max-width:520px){
.paper table.data thead th,.paper table.data td.n{white-space:normal}
.paper table.data{font-size:13px}
.paper table.data th,.paper table.data td{padding-right:6px}
}
"""


def render(d):
    check_prose(d)
    number_tables(d)
    sections = [("introduction", "1 Introduction", introduction(d)), ("method", "2 Method", method(d)),
                ("results", "3 Results", results(d)), ("limitations", "4 Limitations", limitations(d)),
                ("conclusion", "5 Conclusion", conclusion(d)), ("code", "Code and data", code_and_data(d)),
                ("references", "References", references_html())]
    body = f"""
<main id="content"><article class="paper">
<header>
  <p class="kicker">Research report</p>
  <h1>Sentence-Cited Retrieval on the Full LegalBench-RAG</h1>
  <p class="byline">Local AI Lab · Design published {RECORDED['design_published']} · Configuration frozen {RECORDED['configuration_frozen']} · Data generated {esc(d['generated'])}</p>
  <div class="links-row"><a class="text-link" href="data/s9-results.json">Data <span aria-hidden="true">→</span></a><a class="text-link" href="../products/legal-rag.html">Legal RAG <span aria-hidden="true">→</span></a><a class="text-link" href="index.html#legal-retrieval-full-scale">All studies <span aria-hidden="true">→</span></a></div>
</header>
<section class="abstract" aria-labelledby="abstract-h"><h2 id="abstract-h">Abstract</h2><p>{abstract(d)}</p></section>
""" + "".join(f'<section id="{i}" aria-labelledby="{i}-h"><h2 id="{i}-h">{t}</h2>{b}</section>\n'
              for i, t, b in sections) + f"""</article></main>
{footer('../')}"""
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Sentence-Cited Retrieval on LegalBench-RAG · Local AI Lab</title>\n"
            "<meta name=\"description\" content=\"A held-out evaluation of Legal RAG, a retrieval system that cites whole "
            "sentences, on LegalBench-RAG: character-level F1 with document-clustered bootstrap intervals, citation "
            "validity and unsupported statements, and paired comparisons with BM25 and two agent harnesses.\">\n"
            f"<link rel=\"stylesheet\" href=\"../lab.css\">{stylesheet('../')}\n<style>{CSS}</style>\n</head>\n"
            f"<body id=\"top\"><a class=\"skip\" href=\"#content\">Skip to content</a>{navigation('../', 'research')}{body}\n"
            "</body>\n</html>\n")


def verify(page, d):
    found = leaks(page)
    if found:
        raise SystemExit(f"refusing to write: user paths or names in the page: {found[:5]}")
    if "—" in visible_text(page):
        raise SystemExit("the visible text contains an em dash")
    if re.search(r"\bStudy S\d|\bS\d harness", page):
        raise SystemExit("the page names a study by its internal number")
    checked, bad = check_numbers(page, d)
    if bad:
        raise SystemExit("numbers on the page that do not trace to the public data file:\n  " + "\n  ".join(bad))
    return checked


def build(d, out):
    page = render(d)
    checked = verify(page, d)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    if out == OUT:
        OLD.write_text(moved_page(OUT.name, "Sentence-Cited Retrieval on LegalBench-RAG"), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB; {checked} numbers traced to the data file; "
          f"agent mode on dev: {d['dev']['status']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-refresh", action="store_true", help="build from the public data file only")
    ap.add_argument("--check", action="store_true", help="check the built page against the public data file")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--public", type=Path, default=PUBLIC, help="public data file to write and read")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.check:
        data = json.loads(args.public.read_text(encoding="utf-8"))
        check_prose(data)
        print(f"{args.out.name}: {verify(args.out.read_text(encoding='utf-8'), data)} numbers traced; no leaks")
    else:
        data = json.loads(args.public.read_text(encoding="utf-8")) if args.no_refresh else refresh(args)
        build(data, args.out)
