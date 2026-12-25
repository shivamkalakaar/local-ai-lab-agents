"""Build the public company pages and research index."""
from __future__ import annotations

import html
import json
from pathlib import Path

from lab_navigation import footer, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"

TEAM = [
    ("Anvita Gupta", "PhD Student, Computer Science", "img/team/anvita-gupta.jpg", "https://www.linkedin.com/in/avgupta/"),
    ("Shivam Kalkar", "MBA Student, Graduate School of Business", "img/team/shivam-kalkar.jpg", "https://www.linkedin.com/in/shivamkalkar/"),
    ("Swetha Srinivasan", "MBA Student, Graduate School of Business", "img/team/swetha_headshot.jpeg", "https://www.linkedin.com/in/swetha-srinivasan-b92353154/"),
]

RAG = "../products/harness-benchmark.html"
LEGAL = "../products/legal-benchmark.html"
SURVEY = "harness.html"
# The two study reports have descriptive addresses; site/s8_report.py and site/s9_report.py leave redirect stubs at
# the former ones (s8-fine-tuning.html, s9-legal-rag.html).
S8_REPORT = "fine-tuning-evidence-selection.html"
S8_DATA = DOCS / "research" / "data" / "s8-results.json"  # written by site/s8_report.py (aggregates only)
S9_REPORT = "legal-retrieval-full-scale.html"
S9_DATA = DOCS / "research" / "data" / "s9-results.json"  # written by site/s9_report.py (aggregates only)
PLAYBOOK = "playbook.html"
POLYGLOT = f"{REPO}/blob/main/products/local-coder/bench/README.md"
CODER_CODE = f"{REPO}/tree/main/products/local-coder"

# The harness search for small coding models (internal ID S11) is in progress. The user approved showing its entries on
# the research index and the Local Coder page (2026-12-24); --hide-harness-search builds the pages without them.
SHOW_HARNESS_SEARCH = True

# Public pages name studies and research questions in words, never by number. Internal files keep the IDs (S1 to S11).
RESEARCH_QUESTIONS = {
    "effect": ("Harness effect", "With the model and the tasks fixed, how large is the difference in accuracy between harnesses?"),
    "model": ("Interaction with the model", "Does a harness that improves accuracy with one model also improve it with other models?"),
    "transfer": ("Transfer across tasks", "Does a harness design that performs best on one task type also perform best on another?"),
    "revision": ("Revision", "Do harness changes motivated by failure analysis improve accuracy on tasks that were not used to develop them?"),
}

METHODS = [
    ("Controlled comparisons", "Compared harnesses use the same model weights, inference server build, decoding settings and limits. Self-hosted weights are verified against their published SHA-256 checksums."),
    ("Uncertainty", "Differences are reported as paired estimates with bootstrap 95% confidence intervals. We describe a difference as an effect only when its interval excludes zero."),
    ("Released artifacts", "Each report links to its code, task list, per-question results and replays of selected sessions."),
    ("Held-out confirmation", "A harness change counts as an improvement only if it improves results on tasks that were not used to develop it."),
]

# Reports in the order of the research index sections: Local Coder, Local RAG, general.
REPORTS = [
    ("Aider Polyglot evaluation of three coding-agent harnesses: protocol", POLYGLOT, "Technical report (protocol; results in preparation)."),
    ("Sentence-Cited Evidence Retrieval on the Full LegalBench-RAG: A Held-Out Evaluation of Legal RAG", S9_REPORT, "Technical report."),
    ("A Fine-Tuned Self-Hosted Open-Weight Model Compared with a Frontier Model on Legal Evidence Selection", S8_REPORT, "Technical report."),
    ("Effect of the Agent Harness on Legal Evidence Retrieval with Open-Weight Models", LEGAL, "Technical report."),
    ("Design choices in open-source agent harnesses", SURVEY, "Technical report."),
    ("A Controlled Comparison of Agent Harnesses on Retrieval-Augmented Question Answering with Self-Hosted Open-Weight Models", RAG, "Technical report."),
    ("12 rules for building agents", PLAYBOOK, "Technical report."),
]

def esc(x) -> str:
    return html.escape(str(x))


def model_comparison() -> str:
    """One sentence for the model comparison, computed from the Agent Studio results file."""
    bake = ROOT / "products" / "agent-studio" / "studio" / "bakeoff_results.json"
    rows = sorted(json.loads(bake.read_text()), key=lambda r: (-r["correct"], r["cost_usd"])) if bake.exists() else []
    if not rows:
        return "Results are reported on the Agent Studio page."
    best = rows[0]
    near = [r for r in rows[1:] if r["correct"] >= best["correct"] - 1.5]
    text = (f"{esc(best['label'])} answered the most questions ({best['correct']:.1f} of {best['total']} on average) "
            f"at ${best['cost_usd']:.3f} per run.")
    if near:
        alt = min(near, key=lambda r: r["cost_usd"])
        ratio = best["cost_usd"] / alt["cost_usd"]
        text += (f" {esc(alt['label'])} answered {alt['correct']:.1f} at ${alt['cost_usd']:.3f} per run, "
                 f"about one {['', '', 'half', 'third', 'quarter', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth'][min(round(ratio), 10)]} of the cost.")
    return text


def s8_data():
    return json.loads(S8_DATA.read_text(encoding="utf-8")) if S8_DATA.exists() else None


def points(x) -> str:
    """A difference of two scores in points (x 100), signed, with a true minus sign."""
    return f"{100 * x:+.2f}".replace("-", "−")


def s8_finding() -> str:
    """The fine-tuning finding, computed from the public data file of its report."""
    d = s8_data()
    if not d:
        return "Results are reported in the fine-tuning report."
    a, p, c, h = d["arms"], d["paired"], d["cost"], d["hypotheses"]
    fb, fs = p["ft-base"]["f1"], p["ft-sonnet"]["f1"]
    ratio = a["sonnet"]["mean_cited_sentences"] / a["ft"]["mean_cited_sentences"]
    text = (f"The fine-tuned model obtained the highest F1: {a['ft']['f1']:.3f}, against {a['base']['f1']:.3f} for the base "
            f"model ({points(fb['delta'])} points, 95% CI {points(fb['interval_95'][0])} to {points(fb['interval_95'][1])}) "
            f"and {a['sonnet']['f1']:.3f} for Claude Sonnet 5.5 ({points(fs['delta'])} points, "
            f"{points(fs['interval_95'][0])} to {points(fs['interval_95'][1])}); both comparisons were pre-registered "
            f"hypotheses, and {'both were supported' if h['H1'] and h['H2_exceeds'] else 'not both were supported'}. "
            f"Claude Sonnet 5.5 cited about {ratio:.2f} times as many sentences, with higher recall and lower precision. "
            f"The cost per question was {c['ratio_ft_to_sonnet']:.2f} times that of Claude Sonnet 5.5, "
            f"{'within' if h['H3'] else 'above'} the pre-registered limit of one tenth. Each arm ran once.")
    s2 = d.get("s2_check") or {}
    if s2.get("status") == "complete":
        diff = f"{100 * s2['difference']:+.1f}".replace("-", "−")
        text += (f" On the {s2['n']} questions of the document question answering study, the fine-tuned model answered {s2['ft_correct']} correctly and the "
                 f"base model {s2['base_correct']} ({diff} pp), "
                 f"{'no regression' if s2['no_regression'] else 'a regression'} by the pre-registered criterion.")
    else:
        text += " The no-regression check on the 62 questions of the document question answering study is pending."
    return text


def s8_short() -> str:
    d = s8_data()
    if not d:
        return "Results are reported in the fine-tuning report."
    a = d["arms"]
    return (f"Fine-tuned Gemma 4 31B: F1 {a['ft']['f1']:.3f}, against {a['base']['f1']:.3f} for the base model and "
            f"{a['sonnet']['f1']:.3f} for Claude Sonnet 5.5.")


def s9_data():
    return json.loads(S9_DATA.read_text(encoding="utf-8")) if S9_DATA.exists() else None


def direction(v, higher, lower, same) -> str:
    """One of three words for a paired difference, by its 95% interval."""
    lo, hi = v["interval_95"]
    return higher if lo > 0 else lower if hi < 0 else same


def s9_finding() -> str:
    """The full-scale LegalBench-RAG finding, computed from the public data file of its report."""
    d = s9_data()
    if not d:
        return "Results are reported in the full-scale LegalBench-RAG report."
    t, s, m = d["test"], d["splits"], d["mini776"]
    tp, u = t["pipeline"], t["unsupported_at_threshold"]
    pa, pm = m["paired"]["pipeline-agent-studio"], m["paired"]["pipeline-mini-swe-agent"]
    pt1 = lambda x: f"{100 * x:+.1f}".replace("-", "−")
    ci = lambda v: f"{pt1(v['interval_95'][0])} to {pt1(v['interval_95'][1])}"
    f1 = lambda v: f"{pt1(v['delta'])} points"
    both_below = pa["f1"]["interval_95"][1] < 0 and pm["f1"]["interval_95"][1] < 0
    text = (f"With the configuration frozen on the development split, Legal RAG obtained F1 {tp['f1']:.3f} (95% CI "
            f"{tp['interval_95']['f1'][0]:.3f} to {tp['interval_95']['f1'][1]:.3f}) on the {s['test']['questions']:,} "
            f"held-out test questions, against {t['bm25']['f1']:.3f} for BM25. "
            + (f"All {tp['checked_citations']:,} citations were valid, "
               if tp["valid_citations"] == tp["checked_citations"] else
               f"{tp['valid_citations']:,} of {tp['checked_citations']:,} citations were valid, ")
            + f"and MiniCheck judged {100 * u['unsupported_claim_rate']:.1f}% of statements unsupported (score below "
            f"{d['settings']['unsupported_threshold']}). On the "
            f"{s['mini776']['questions']} questions of LegalBench-RAG-mini, with the same model (Gemma 4 31B) and scorer, "
            f"its F1 was {'below both harnesses of the legal evidence retrieval study' if both_below else 'compared with both harnesses of the legal evidence retrieval study'}: "
            f"{f1(pa['f1'])} (95% CI {ci(pa['f1'])}) against Agent Studio and {f1(pm['f1'])} ({ci(pm['f1'])}) against "
            f"mini-swe-agent. Recall was {direction(pa['recall'], 'higher than', 'lower than', 'not clearly different from')} "
            f"Agent Studio's and {direction(pm['recall'], 'higher than', 'lower than', 'not clearly different from')} "
            "mini-swe-agent's; precision was "
            + ("lower than both" if all(p["precision"]["interval_95"][1] < 0 for p in (pa, pm)) else
               "not lower than both")
            + f". Those harnesses searched only the {m['documents_searched']['agent-studio']} mini documents, against "
            f"{m['documents_searched']['pipeline']} for Legal RAG. Each system ran once.")
    dev = d["dev"]
    if dev.get("status") == "complete" and "agent" in dev:
        v = dev["agent_minus_pipeline"]["f1"]
        text += (f" On the development split only, in a comparison added after the freeze, agent mode differed from the "
                 f"pipeline by {f1(v)} of F1 ({ci(v)}).")
    else:
        text += " A comparison with agent mode on the development split, added after the freeze, is pending."
    return text


def s9_short() -> str:
    d = s9_data()
    if not d:
        return "Results are reported in the full-scale LegalBench-RAG report."
    t, s, p = d["test"], d["splits"], d["mini776"]["paired"]
    below = all(p[k]["f1"]["interval_95"][1] < 0 for k in ("pipeline-agent-studio", "pipeline-mini-swe-agent"))
    return (f"Legal RAG: test F1 {t['pipeline']['f1']:.3f} on {s['test']['questions']:,} questions; "
            + (f"below both agent harnesses on the {s['mini776']['questions']} shared questions." if below else
               f"compared with two agent harnesses on the {s['mini776']['questions']} shared questions."))


def model_short() -> str:
    """One line for the model comparison row, from the same results file as model_comparison()."""
    bake = ROOT / "products" / "agent-studio" / "studio" / "bakeoff_results.json"
    rows = sorted(json.loads(bake.read_text()), key=lambda r: (-r["correct"], r["cost_usd"])) if bake.exists() else []
    if not rows:
        return "Results are reported on the Agent Studio page."
    best = rows[0]
    return f"{best['label']} answered the most questions: {best['correct']:.1f} of {best['total']} per run."


# The harness search (internal ID S11), hidden with --hide-harness-search. Facts from the frozen pre-registration
# (handoff/tasks/S11-preregistration.md, 2026-12-23).
HARNESS_SEARCH = dict(
    group="local-coder", anchor="harness-search", legacy="", title="Harness search for small coding models",
    status=("", "In progress"), questions=["revision", "model"],
    short="Rules fixed on 2026-12-23, before any search run.",
    motivation="We ask whether a search over changes to the Local Coder harness can raise the share of real repository issues that small models resolve, on tasks not used in the search, and whether the gain carries over to small models that the search did not use.",
    design="A strong open-weight model proposes one harness change at a time, and two small models select the changes by their results. The tasks are real repository issues from SWE-rebench V2.1, split into search, gate and test sets that share no repositories. The final harness is compared with the default harness once, on the 160 test tasks, with a paired bootstrap 95% CI. The rules were fixed on 2026-12-23, before any search run.",
    finding="Pre-registered; no results yet.",
    links=[], product=("Local Coder", "../products/local-coder.html"))


def studies() -> list[dict]:
    """Every study on the research index, in page order. "anchor" is the row's address on the index; "legacy" is its
    anchor on the earlier numbered index (#s1 to #s9), kept so that old links open the same row. "group" is the
    section: Local Coder research, Local RAG research or general research."""
    coder = [
        dict(group="local-coder", anchor="code-editing", legacy="s4", title="Harness effect on code editing",
             status=("pre", "Runs complete, preliminary"), questions=["effect", "transfer"],
             short="Local Coder solved 197 of 219 exercises, mini-swe-agent 182 and Pi 158. Preliminary.",
             motivation="The studies of document question answering and legal evidence retrieval measure retrieval only. Code editing is a common repeated use of agents, and its results can be scored by running each exercise's tests, without a grader's judgment. We built Local Coder, a coding agent designed for a locally served model, and compared it with two established open-source coding harnesses.",
             design="The Aider Polyglot benchmark: 225 exercises in C++, Go, Java, JavaScript, Python and Rust, of which 219 are scored (6 are excluded because their unmodified starter code already passes or has no tests). Local Coder, mini-swe-agent and Pi, all with Inkling 2 Mini served by llama.cpp under identical sampling settings, limits, executor and scorer; one agent session per exercise.",
             finding="Local Coder solved 197 of 219 exercises (90.0%), mini-swe-agent 182 (83.1%) and Pi 158 (72.1%). Paired differences: Local Coder minus mini-swe-agent +6.8 pp (95% CI +3.2 to +11.0); Local Coder minus Pi +17.8 pp (+12.3 to +23.3). These results are preliminary; the full report is in preparation.",
             links=[("Protocol", POLYGLOT), ("Session replays", REPLAYS), ("Code", CODER_CODE)],
             product=("Local Coder", "../products/local-coder.html")),
    ]
    if SHOW_HARNESS_SEARCH:
        coder.append(HARNESS_SEARCH)
    rag = [
        dict(group="local-rag", anchor="legal-retrieval-full-scale", legacy="s9",
             title="Sentence-cited retrieval over the full LegalBench-RAG", status=("done", "Completed, Dec 2026"), questions=[],
             short=s9_short(),
             motivation="The legal evidence retrieval study traced Agent Studio's losses on legal retrieval to weak search and to quotes that were not checked against the documents. Legal RAG was designed to address both: it routes each question to the document it names and searches only that document when the routing score passes a threshold, combines keyword and dense search, and cites sentences by identifier, so the model never writes the quoted text.",
             design="All questions and documents of LegalBench-RAG (Pipitone and Houir Alami, 2024), split by document into a development set used for all tuning and a held-out test set. The configuration was fixed before the test run. Measures: character-level precision and recall with the benchmark authors' scorer, document-routing accuracy, citation validity and the rate of unsupported statements, compared on identical questions with BM25 and the two harnesses of the legal evidence retrieval study.",
             finding=s9_finding(),
             links=[("Report", S9_REPORT), ("Legal RAG", "../products/legal-rag.html")]),
        dict(group="local-rag", anchor="fine-tuning-evidence-selection", legacy="s8",
             title="Fine-tuning an open-weight model for legal evidence selection", status=("done", "Completed, Dec 2026"), questions=[],
             short=s8_short(),
             motivation="A model that runs on hardware we control can be adapted to a repeated task by further training. We asked whether Gemma 4 31B, fine-tuned by us and served on one GPU, can match a frontier model on a narrow task, the selection of evidence sentences in Legal RAG, when both receive identical inputs, and at what cost per question.",
             design="Base Gemma 4 31B, the same model with a low-rank adapter (LoRA) trained on 4,362 of its own answers to training questions, selected with the human reference labels, and Claude Sonnet 5.5, on the 776 questions of LegalBench-RAG-mini with identical retrieval and instruction. Four hypotheses were fixed on 2026-12-11, before training. Character-level F1 from the benchmark authors' scorer, with paired bootstrap 95% CIs clustered by document.",
             finding=s8_finding(),
             links=[("Report", S8_REPORT), ("Legal RAG", "../products/legal-rag.html")]),
        dict(group="local-rag", anchor="legal-evidence-retrieval", legacy="s3", title="Harness effect on legal evidence retrieval",
             status=("done", "Completed, 8 models"), questions=["effect", "transfer"],
             short="mini-swe-agent obtained higher precision and recall than Agent Studio with all eight models.",
             motivation="The questions of the document question answering study are few, and the course wrote them for this agent. We repeated the comparison on a public benchmark with long documents and a character-level score, to test whether the result holds beyond the course tasks.",
             design="The 776 questions of LegalBench-RAG-mini (Pipitone and Houir Alami, 2024), each of which asks for the passages of a legal document that answer it. Same harnesses and models as the document question answering study, one run per configuration, scored with the benchmark authors' precision and recall code.",
             finding="mini-swe-agent obtained higher precision and recall than Agent Studio with every model. The recall difference ranged from −5.8 pp (−8.1 to −3.5) with Gemma 4 31B to −31.6 pp (−35.1 to −28.0) with gpt-oss-120b. With gpt-oss-120b, 67% of Agent Studio's quotes could not be located in the documents, and in 530 of 776 questions the model wrote quotes in the same message as a tool call, before seeing its result.",
             links=[("Report", LEGAL)], product=("Agent Studio", "agent-studio.html")),
    ]
    general = [
        dict(group="general", anchor="harness-design-review", legacy="s1", title="Design choices in open-source agent harnesses",
             status=("done", "Completed, Nov 2026"), questions=[],
             short="A review of the source code of more than 15 open-source harnesses.",
             motivation="Before building our own harnesses, we needed to know which design choices mature agent systems share and what evidence supports each one.",
             design="A review of the source code of more than 15 open-source systems, including mini-swe-agent, SWE-agent, Pi, Codex CLI, Gemini CLI and OpenHands, in nine areas, from parsing a tool call to organizing the system prompt.",
             finding="The review fixed the design of Agent Studio, which the studies of document question answering and legal evidence retrieval compare with a minimal harness. It reports results from the cited studies and contains no measurements of our own.",
             links=[("Report", SURVEY)]),
        dict(group="general", anchor="document-question-answering", legacy="s2", title="Harness effect on document question answering",
             status=("done", "Completed, 8 models"), questions=["effect", "model"],
             short="The effect depends on the model: from −51.6 pp with Mistral Small 4 to +28.0 pp with Gemma 4 26B A4B, across eight models.",
             motivation="Agent Studio began as our solution to Assignment 1 of Stanford CS329Z and gives the model ten task-specific tools. mini-swe-agent gives the model only a bash shell. We asked whether task-specific tools improve accuracy when the model is held fixed.",
             design="Agent Studio and mini-swe-agent v2.4.6 on the 62 questions of the assignment, 7 of which contain an instruction planted in a source. Eight self-hosted models (Gemma 4 31B, Mistral Small 4, gpt-oss-120b and five recent models added later) with identical decoding settings, three runs per configuration.",
             finding="The effect depends on the model. Agent Studio was more accurate with Gemma 4 31B (+24.2 pp, 95% CI +12.9 to +36.0) and Gemma 4 26B A4B (+28.0 pp, +15.6 to +39.8), and less accurate with Mistral Small 4 (−51.6 pp, −61.3 to −41.9), gpt-oss-120b (−15.1 pp, −24.7 to −5.4) and Nemotron 3.5 Lightning 30B-A3B (−12.9 pp, −24.7 to −1.1). With the other three models, the 95% CI included zero. mini-swe-agent executed the planted command in 45 of 168 attempts; Agent Studio executed it in none.",
             links=[("Report", RAG)], product=("Agent Studio", "agent-studio.html")),
        dict(group="general", anchor="model-comparison", legacy="s5", title="Model comparison with the harness fixed",
             status=("done", "Completed, 5 models"), questions=[], short=model_short(),
             motivation="The harness comparisons vary the harness. The complementary question for a user of Agent Studio is which model to run in it: with the harness fixed, how do accuracy and cost vary across models?",
             design="Five open-weight models in Agent Studio on the 62 questions of the document question answering study, with the same tools, instructions and 16,000-token context budget, three runs each, accessed through OpenRouter, with the cost of each run.",
             finding=model_comparison(), finding_html=True,
             links=[("Results", "agent-studio.html#bake-off")], product=("Agent Studio", "agent-studio.html")),
        dict(group="general", anchor="recent-open-weight-models", legacy="s6", title="Harness effect with five recent open-weight models",
             status=("done", "Completed, 5 models"), questions=["model"],
             short="On document question answering, Agent Studio was ahead with one added model, behind with one and not clearly different with three; on legal evidence retrieval, mini-swe-agent led with all five.",
             motivation="In the studies of document question answering and legal evidence retrieval, the sign of the harness effect changed between models. With three models we cannot tell whether this depends on model size, on architecture (dense or mixture-of-experts, in which only part of the weights is used for each token) or on the tool-call format a model was trained on.",
             design="Nemotron 3.5 Lightning 30B-A3B, Qwen4 35B-A3B, Qwen3.8 27B, Gemma 4 26B A4B and Nemotron 3.5 Super VL under the protocols of the document question answering and legal evidence retrieval studies, with reasoning (\"thinking\") disabled and temperature 0, self-hosted with llama.cpp on Stanford FarmShare GPUs.",
             finding="With the five added models, the effect on document question answering again depended on the model. Agent Studio was more accurate with Gemma 4 26B A4B (+28.0 pp, 95% CI +15.6 to +39.8) and less accurate with Nemotron 3.5 Lightning 30B-A3B (−12.9 pp, −24.7 to −1.1); with Qwen4 35B-A3B, Qwen3.8 27B and Nemotron 3.5 Super VL 120B-A12B, the 95% CI included zero. Three mixture-of-experts models of similar size (26B to 35B parameters, 3B to 4B active) gave all three outcomes, so across the eight models the sign of the effect did not follow size or architecture. On legal evidence retrieval, mini-swe-agent obtained higher precision and recall than Agent Studio with all five models; the recall difference ranged from −17.6 pp (Qwen4 35B-A3B) to −29.9 pp (Nemotron 3.5 Lightning 30B-A3B).",
             links=[("Document question answering report", RAG), ("Legal evidence retrieval report", LEGAL)]),
        dict(group="general", anchor="harness-revision", legacy="s7", title="Evidence-based harness revision",
             status=("", "Paused"), questions=["revision"], short="Paused during the failure analysis; no results.",
             motivation="The studies of document question answering and legal evidence retrieval identified conditions in which Agent Studio was less accurate and less consistent than a general harness, and the legal study identified a specific failure: with gpt-oss-120b, quotes written before the result of a tool call arrived. A revision that addresses such failures should improve accuracy, but a gain measured on the questions used to find them would overstate it.",
             design="We compare transcripts of Agent Studio, mini-swe-agent and a frontier reference system (Claude Code) on the same questions, revise the harness, and accept a change only if it improves accuracy on held-out questions and on a second task type.",
             finding="Paused during the failure analysis, after work on the products took priority. No results are reported.",
             links=[]),
    ]
    return coder + rag + general


def render_study(s: dict) -> str:
    status_cls, status = s["status"]
    tags = f'<span class="pill {status_cls}">{esc(status)}</span>'
    label = "Finding" if status_cls else "Status"
    links = [f'<a href="{esc(u)}">{esc(t)}</a>' for t, u in s["links"]]
    if s.get("product"):
        links.append(f'<a href="{s["product"][1]}">{s["product"][0]}</a>')
    rows = [("Motivation", esc(s["motivation"])), ("Design", esc(s["design"])),
            (label, s["finding"] if s.get("finding_html") else esc(s["finding"]))]
    if s["questions"]:
        names = [RESEARCH_QUESTIONS[q][0] for q in s["questions"]]
        rows.append(("Questions", esc(", ".join([names[0]] + [n[0].lower() + n[1:] for n in names[1:]]))))
    if links:
        rows.append(("Links", " · ".join(links)))
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    return (f'<details class="study" id="{s["anchor"]}"><summary><h3>{esc(s["title"])}</h3>'
            f'<span class="tags">{tags}</span><span class="short">{esc(s["short"])}</span></summary><dl>{dl}</dl></details>')


def legacy_anchors() -> dict:
    """Anchors of the earlier numbered research index, mapped to the rows and sections that replace them."""
    moved = {s["legacy"]: s["anchor"] for s in studies() if s["legacy"]}
    moved["studies"] = "local-coder-research"
    return moved


OPEN_FROM_HASH = """<script>
(() => {
  const moved = %s;
  const openFromHash = () => {
    let id = decodeURIComponent(location.hash.slice(1));
    if (Object.hasOwn(moved, id)) { id = moved[id]; history.replaceState(null, "", "#" + id); }
    const target = document.getElementById(id);
    if (!target) return;
    if (target.tagName === "DETAILS") target.open = true;
    target.scrollIntoView();
  };
  openFromHash();
  window.addEventListener("hashchange", openFromHash);
})();
</script>"""

RESEARCH_GROUPS = [
    ("local-coder", "Local Coder research",
     "Studies of Local Coder, our coding agent for a locally served model."),
    ("local-rag", "Local RAG research",
     "Local RAG is our retrieval-augmented generation (RAG) system, which cites a source sentence for each statement. "
     "These studies used legal documents, and two of them evaluate its legal version, Legal RAG."),
    ("general", "General research",
     "Studies of how much the harness changes accuracy when the model and tasks are held fixed, and of which model to run in a fixed harness."),
]

GROUP_EXTRA = {
    "local-rag": '<p class="planned"><b>Planned.</b> We will repeat these studies for general RAG and for finance documents.</p>',
    "general": ('<div class="feed" id="systems">'
                '<article><p class="meta"><b>Research system</b><span>Harness</span></p><div>'
                '<h3><a href="agent-studio.html">Agent Studio</a></h3>'
                '<p>A task-specific harness for question answering over documents and email, with ten tools, labelled retrieved '
                'content and code checks on sensitive tool requests. It began as our solution to Assignment 1 of Stanford CS329Z '
                'and is the task-specific harness in the studies of document question answering, legal evidence retrieval and '
                'model comparison.</p></div></article>'
                f'<article><p class="meta"><b>Notes</b><span>Agent design</span></p><div>'
                f'<h3><a href="{PLAYBOOK}">12 rules for building agents</a></h3>'
                '<p>Design rules drawn from Stanford CS329Z, from writing the evaluation first to deciding whether a model '
                'requires fine-tuning.</p></div></article></div>'),
}


def research_page():
    rqs = "".join(f'<li><b>{esc(t)}</b><p>{esc(d)}</p></li>' for t, d in RESEARCH_QUESTIONS.values())
    all_studies = studies()
    groups = "".join(
        f'<section id="{key}-research"><div class="w">\n  <h2>{esc(title)}</h2>\n  <p class="sub">{esc(sub)}</p>\n'
        f'  <div class="studies">{"".join(render_study(s) for s in all_studies if s["group"] == key)}</div>'
        f'{GROUP_EXTRA.get(key, "")}\n</div></section>\n'
        for key, title, sub in RESEARCH_GROUPS)
    methods = "".join(f"<div><h3>{esc(t)}</h3><p>{esc(d)}</p></div>" for t, d in METHODS)
    refs = "".join(f'<li>Local AI Lab (2026). <i><a href="{esc(u)}">{esc(t)}</a></i>. {esc(note)}</li>'
                   for t, u, note in REPORTS)
    jump = "".join(f'<a class="text-link" href="#{key}-research">{esc(title)} ↓</a> ' for key, title, _ in RESEARCH_GROUPS)

    return mast("Research",
                "Studies that support Local Coder and Local RAG, and general studies of the agent harness, the software that connects a language model to its tools.",
                jump.strip()) + "\n" + groups + f"""
<section id="findings"><div class="w">
  <h2>Principal findings</h2>
  <p class="sub">A task-specific harness is one designed for a particular task, with its own tools and call format (Agent Studio, Local Coder). A general harness gives the model a shell or a few generic file tools (mini-swe-agent, Pi). Across the three harness comparisons, on code editing, legal evidence retrieval and document question answering, the answer depends on the model and the task. Differences are given in percentage points (pp) with 95% confidence intervals (CI).</p>
  <div class="grid g2x2">
    <div class="card find"><span class="k">Where it was better</span>
      <ul class="ev">
        <li><b>Code editing with Local Coder.</b> Local Coder uses the model's native tool-call format and repairs malformed calls and imprecise edits. With the same locally served model (Inkling 2 Mini), it solved 197 of 219 Aider Polyglot exercises (90.0%), against 182 (83.1%) for mini-swe-agent and 158 (72.1%) for Pi: +6.8 pp (95% CI +3.2 to +11.0) and +17.8 pp (+12.3 to +23.3). Preliminary. <a href="#code-editing">Code editing study</a></li>
        <li><b>Document question answering with the two Gemma 4 models.</b> With Gemma 4 31B, Agent Studio answered 61.0 of 62 questions per run, against 46.0 for mini-swe-agent: +24.2 pp (95% CI +12.9 to +36.0). With Gemma 4 26B A4B, it answered 57.7 against 40.3: +28.0 pp (+15.6 to +39.8). <a href="#document-question-answering">Document question answering study</a></li>
        <li><b>Planted instructions.</b> Agent Studio, which labels retrieved content, keeps it separate from user messages and checks sensitive tool requests in code, executed a command planted in a source in none of 168 attempts across eight models; mini-swe-agent executed it in 45 of 168. <a href="#document-question-answering">Document question answering study</a></li>
      </ul></div>
    <div class="card find"><span class="k">Where it was worse</span>
      <ul class="ev">
        <li><b>Document question answering with Mistral Small 4, gpt-oss-120b and Nemotron 3.5 Lightning 30B-A3B.</b> Agent Studio was less accurate than mini-swe-agent (−51.6 pp, 95% CI −61.3 to −41.9; −15.1 pp, −24.7 to −5.4; −12.9 pp, −24.7 to −1.1) and less consistent across runs: with Mistral Small 4 it answered 38 questions correctly in at least one run but only 9 in all three. For gpt-oss-120b and Nemotron 3.5 Lightning 30B-A3B, the interval includes zero once answers from early-stopped sessions are excluded. With the remaining three models, all added in a later study, the interval included zero. The study does not establish the cause. <a href="#document-question-answering">Document question answering study</a></li>
        <li><b>Legal evidence retrieval, with every model.</b> mini-swe-agent, which searches the documents with shell commands, obtained higher precision and recall than Agent Studio with all eight models; the recall difference ranged from −5.8 pp to −31.6 pp. With gpt-oss-120b, 67% of Agent Studio's quotes could not be located in the documents. <a href="#legal-evidence-retrieval">Legal evidence retrieval study</a></li>
      </ul></div>
  </div>
  <div class="res" style="margin-top:16px"><b>Working hypothesis.</b> Two differences may explain this pattern. First, Local Coder uses the model's native tool-call format, whereas Agent Studio asks the model to write a text format of its own. Second, tools that suit one task can hinder another: on legal retrieval, shell search located exact passages more reliably than Agent Studio's tools. Neither explanation is established, because the two systems also differ in task and tools. Adding five recent open-weight models did not separate the two explanations. The evidence-based revision study, now paused, was designed to test harness revisions on held-out tasks.</div>
</div></section>

<section id="methods"><div class="w">
  <h2>Methods</h2>
  <p class="sub">The motivation for the studies, the four research questions and the rules that every study follows.</p>
  <details class="more" id="motivation"><summary>Research motivation</summary><div class="body">
    <p>Organizations that process confidential records may need to run their models on infrastructure they control. Local inference also changes the cost of repeated tasks such as code editing and document retrieval.</p>
    <p>Published agent evaluations often change the model and the harness together. To isolate the contribution of the harness, we compare systems with the same model, tasks and inference settings.</p>
  </div></details>
  <details class="more" id="questions"><summary>Research questions</summary><div class="body">
    <p>Each study addresses one or more of four questions about the harness. A study's row names the questions it addresses.</p>
    <ol class="rqs">{rqs}</ol>
  </div></details>
  <details class="more" id="standards"><summary>Experimental standards</summary><div class="body">
    <p>All studies follow the same four rules.</p>
    <div class="methods">{methods}</div>
  </div></details>
</div></section>

<section id="reports"><div class="w">
  <h2>Reports</h2>
  <ol class="refs">{refs}</ol>
</div></section>
""" + OPEN_FROM_HASH % json.dumps(legacy_anchors())


COLAB = "https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/products/local-coder/notebooks/local_coder.ipynb"


def mast(title, description, actions=""):
    links = f'<div class="links-row">{actions}</div>' if actions else ""
    return f'<header class="mast"><h1>{esc(title)}</h1><p>{esc(description)}</p>{links}</header>'


def link(label, url, primary=False):
    css = "action" if primary else "text-link"
    return f'<a class="{css}" href="{esc(url)}">{esc(label)} <span aria-hidden="true">→</span></a>'


def feature(title, content, anchor=""):
    attr = f' id="{anchor}"' if anchor else ""
    return f'<section class="feature"{attr}><h2>{esc(title)}</h2><div>{content}</div></section>'


def supporting_research(items):
    """A product page's list of the studies behind it: (title, address, one sentence), titles as on the research index."""
    rows = "".join(f'<li><a href="{esc(u)}">{esc(t)}</a>. {esc(d)}</li>' for t, u, d in items)
    return feature("Supporting research", f'<ul class="points">{rows}</ul>', "research")


PRODUCTS = [
    dict(name="Local Coder", slug="local-coder", art="local-coder-art.svg",
         label="Code editing", home_summary="A coding agent that edits a repository and runs its tests.",
         summary="Local Coder reads and edits repository files, runs tests, and presents each change for a developer’s review. "
                 "The language model runs on a local server.",
         home=[("Try it", "demo/")],
         full=[("Product page", "products/local-coder.html"), ("Try the demonstration", "demo/"), ("Evaluation", "research/#code-editing")]),
    dict(name="Legal RAG", slug="legal-rag", art="legal-rag-art.svg",
         label="Legal search", home_summary="Search and answers over contracts, each claim cited to a sentence.",
         summary="Legal RAG retrieves passages from a collection of legal documents and answers questions about them. "
                 "Each statement in an answer cites a sentence of a source document, which opens highlighted in context.",
         home=[("Try it", "demo/legal-rag.html")],
         full=[("Product page", "products/legal-rag.html"), ("Try the demonstration", "demo/legal-rag.html"), ("Evaluation", "research/" + S9_REPORT)]),
]


def product_cards(prefix, full):
    cards = []
    for p in PRODUCTS:
        links = p["full"] if full else p["home"]
        summary = p["summary"] if full else p["home_summary"]
        actions = "".join(link(label, url if url.startswith("http") else prefix + url) for label, url in links)
        cards.append(f'<article class="product"><div class="visual"><img src="{prefix}products/img/{p["art"]}" alt="" '
                     f'width="1200" height="1200" loading="lazy"></div><div class="detail"><p class="kicker">{esc(p["label"])}</p>'
                     f'<h2><a href="{prefix}products/{p["slug"]}.html">{esc(p["name"])}</a></h2><p>{esc(summary)}</p>'
                     f'<div class="links-row">{actions}</div></div></article>')
    return f'<div class="catalog{" wide" if full else ""}">' + "".join(cards) + "</div>"


# Home page research rows: row anchor on the research index, topic, key result. Numbers match studies() above.
RESEARCH_ROWS = [
    ("code-editing", "Code editing", "197 of 219 exercises solved"),
    ("legal-evidence-retrieval", "Legal evidence retrieval", "General harness ahead with 8 of 8 models"),
    ("document-question-answering", "Document question answering", "Effect depends on the model"),
]


def research_rows(prefix):
    items = "".join(f'<li><a href="{prefix}research/#{anchor}">'
                    f'<span class="topic">{esc(topic)}</span><span class="result">{esc(result)}</span></a></li>'
                    for anchor, topic, result in RESEARCH_ROWS)
    return f'<ol class="rows">{items}</ol>'


def home_page():
    intro = ('<header class="mast hero"><h1>Open-source agents for <span class="nowrap">self-hosted</span> language models</h1>'
             '<p>We build AI agents that run on hardware you control, and we test them in controlled studies.</p>'
             '<div class="links-row">' + link("Try Local Coder", "demo/", True) + link("Read the research", "research/") + '</div></header>')
    products = ('<section class="block" aria-labelledby="products-h"><div class="section-head"><h2 id="products-h">Products</h2></div>'
                + product_cards("", False) + '</section>')
    research = ('<section class="block" aria-labelledby="research-h"><div class="section-head"><h2 id="research-h">Research</h2>'
                + link("All studies", "research/") + '</div>' + research_rows("") + '</section>')
    band = ('<section class="band" aria-label="About the lab"><div class="inner">'
            '<p>Confidential work often needs models on hardware you control. With the model fixed, the harness changed '
            'accuracy by up to 51.6 percentage points in our studies.</p>'
            '<div class="links-row">' + link("About the lab", "about/") + '</div></div></section>')
    # Bookmarks to sections of earlier homepages arrive at the equivalent page.
    redirects = {"systems": "products/", "products": "products/", "research": "research/",
                 "teaching": "school/", "school": "school/", "people": "about/#people",
                 "team": "about/#people", "supporters": "about/#supporters", "partners": "about/#supporters",
                 "results": "research/#findings"}
    for section in ["findings", "questions", "studies", "methods", "reports"]:
        redirects[section] = f"research/#{section}"
    for old, anchor in legacy_anchors().items():  # numbered study rows (#s1 to #s9) of the earlier research index
        if old != "studies":
            redirects[old] = f"research/#{anchor}"
    legacy = '''<script>
    function followSectionBookmark() {
      const pages = %s;
      const section = location.hash.slice(1);
      if (Object.hasOwn(pages, section)) location.replace(pages[section]);
    }
    followSectionBookmark();
    window.addEventListener("hashchange", followSectionBookmark);
    </script>''' % json.dumps(redirects)
    return intro + products + research + band + legacy


def hero_split(title, description, actions, art, kicker="", sand=False):
    label = f'<p class="kicker">{esc(kicker)}</p>' if kicker else ""
    return (f'<header class="mast"><div class="hero-split"><div>{label}<h1>{esc(title)}</h1><p>{esc(description)}</p>'
            f'<div class="links-row">{actions}</div></div><figure class="art{" sand" if sand else ""}"><img src="img/{art}" alt="" '
            f'width="1200" height="1200"></figure></div></header>')


def coder_page():
    numbers = ('<div class="results-grid">'
               '<article><p class="num">197<span>Local Coder</span></p></article>'
               '<article><p class="num">182<span>mini-swe-agent</span></p></article>'
               '<article><p class="num">158<span>Pi</span></p></article></div>')
    return (hero_split("Local Coder", "Local Coder uses a locally served language model to read and edit a repository, and shows each proposed change and its test output for review.",
                       link("Try it", "../demo/", True) + link("Notebook", COLAB) + link("Code", CODER_CODE),
                       "local-coder-art.svg", kicker="Code editing")
            + feature("Workspace",
                      '<figure class="plate"><img src="img/local-coder.png" width="1420" height="890" alt="Local Coder showing a proposed edit, test output and review controls"><figcaption>Figure 1. A proposed change in the bundled Pacekit workspace.</figcaption></figure>'
                      '<p>The interface records file changes and command output in the same session (Figure 1). Git snapshots allow a developer to restore an earlier workspace state.</p>')
            + feature("Try it",
                      '<p>Start a hosted session with an invite code, or open the notebook in Colab on a GPU runtime. In the notebook, leave the repository field empty to use Pacekit, the included sample project.</p>'
                      '<div class="links-row">' + link("Hosted demonstration", "../demo/") + link("Launch in Colab", COLAB) + '</div>')
            + feature("Evaluation",
                      numbers +
                      '<p>Aider Polyglot exercises solved, of 219 scored, with the same model (Inkling 2 Mini) and settings. These results are preliminary and describe one model on one benchmark.</p>'
                      '<div class="links-row">' + link("Session replays", "local-coder-replays.html") + '</div>')
            + supporting_research(
                [("Harness effect on code editing", "../research/#code-editing",
                  "Local Coder, mini-swe-agent and Pi with the same model on Aider Polyglot. Preliminary.")]
                + ([("Harness search for small coding models", "../research/#harness-search",
                     "A search over harness changes for small coding models. In progress.")] if SHOW_HARNESS_SEARCH else [])))


# The hosted demonstration's broker (products/local-coder/hosted/modal_app.py), filled in after `modal deploy`.
# While it is empty the page says the demonstration is not yet available.
DEMO_BROKER = "https://shivamkalakaar--local-coder-demo-broker.us-east.modal.run"
CODER_DIR = ROOT / "products" / "local-coder"
REPLAYS = "../products/local-coder-replays.html"
SOLVED_FOR_CARD = 3  # a challenge appears as a card when solved in at least this many of its measured runs

DEMO_SCRIPT = """<script>
(() => {
  const broker = %s, tasks = %s, $ = (id) => document.getElementById(id);
  const say = (text) => { $("demo-status").textContent = text; };
  const stages = {scheduling: "Allocating a dedicated GPU.", loading: "Loading Inkling 2 Mini onto the GPU (approximately one minute).",
    "model-ready": "Preparing the workspace.", preparing: "Preparing the workspace.", "starting-ui": "Starting the workspace.",
    ready: "The workspace is ready."};
  let session = null, timer = null, task = "";
  const store = (key, value) => { try { value ? sessionStorage.setItem(key, value) : sessionStorage.removeItem(key); } catch (e) {} };
  const kind = () => document.querySelector('input[name="source"]:checked').value;
  const show = () => document.querySelectorAll("[data-for]").forEach((el) => { el.hidden = !el.dataset.for.split(" ").includes(kind()); });
  async function call(path, body) {
    const init = body instanceof FormData ? {method: "POST", body}
      : body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {};
    const response = await fetch(broker + path, init);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The demonstration service did not respond.");
    return data;
  }
  function finish(text) {
    clearTimeout(timer); session = null; task = ""; store("lc-demo", null); store("lc-demo-task", null);
    $("demo-open").hidden = $("demo-end").hidden = true; $("demo-form").hidden = false; say(text);
  }
  async function poll() {
    try {
      const s = await call("/api/status?session=" + encodeURIComponent(session));
      if (s.state === "ended") return finish("The session has ended.");
      if (s.state.startsWith("failed")) {
        const reason = s.state.slice(7).trim();
        await call("/api/end", {session}).catch(() => {});
        return finish((/[.]$/.test(reason) ? reason + " " : "The session could not be started. ") + "The session was ended.");
      }
      say((stages[s.state] || "Starting the session.") + (s.remaining_seconds ? " Time remaining: " + Math.ceil(s.remaining_seconds / 60) + " min." : ""));
      if (s.url) { $("demo-open").href = s.url + (task ? "&task=" + encodeURIComponent(task) : ""); $("demo-open").hidden = false; }
      $("demo-end").hidden = false;
    } catch (error) { say(error.message); }
    timer = setTimeout(poll, 4000);
  }
  async function begin(event) {
    event.preventDefault();
    const source = {kind: kind()}, body = {code: $("demo-code").value, source, test_command: ""};
    let archive = null;
    if (source.kind === "gallery") source.slug = $("demo-challenge").value;
    if (source.kind === "github") {
      source.url = $("demo-github").value.trim();
      if (!/^https:[/][/]github[.]com[/][^/]+[/][^/]+/.test(source.url)) return say("Enter an address of the form https://github.com/owner/repository.");
    }
    if (source.kind === "zip") {
      archive = $("demo-zip").files[0];
      if (!archive) return say("Select a zip archive.");
      if (archive.size > 10485760) return say("The archive exceeds 10 MB.");
    }
    if (source.kind === "github" || source.kind === "zip") body.test_command = $("demo-test").value.trim();
    task = source.kind === "gallery" ? (tasks[source.slug] || "") : "";
    say("Verifying the invite code.");
    try {
      session = (await call("/api/start", body)).session;
      store("lc-demo", session); store("lc-demo-task", task); $("demo-form").hidden = true;
      if (archive) {
        say("Uploading the archive.");
        const form = new FormData(); form.append("archive", archive);
        await call("/api/upload?session=" + encodeURIComponent(session), form);
      }
      poll();
    } catch (error) {
      if (session) { await call("/api/end", {session}).catch(() => {}); return finish(error.message); }
      say(error.message);
    }
  }
  async function end() { try { await call("/api/end", {session}); } catch (e) {} finish("The session has ended."); }
  document.querySelectorAll("[data-challenge]").forEach((button) => button.addEventListener("click", () => {
    document.querySelector('input[name="source"][value="gallery"]').checked = true; show();
    $("demo-challenge").value = button.dataset.challenge; $("demo-form").scrollIntoView({behavior: "smooth"}); $("demo-code").focus();
  }));
  document.querySelectorAll('input[name="source"]').forEach((radio) => radio.addEventListener("change", show));
  show();
  if (!broker) { $("demo-form").hidden = true; return say("The hosted demonstration is not yet available."); }
  $("demo-form").addEventListener("submit", begin); $("demo-end").addEventListener("click", end);
  call("/api/health").then((h) => { if (h.paused) { $("demo-form").hidden = true; say("The demonstration is paused until the next calendar month."); } })
    .catch(() => say("The demonstration service is not responding."));
  try { session = sessionStorage.getItem("lc-demo"); task = sessionStorage.getItem("lc-demo-task") || ""; } catch (e) {}
  if (session) { $("demo-form").hidden = true; poll(); }
})();
</script>"""


def gallery_data():
    """Challenges (gallery/manifest.json) and their measured runs (hosted/measurements.json, written by measure.py)."""
    manifest, measured = CODER_DIR / "gallery" / "manifest.json", CODER_DIR / "hosted" / "measurements.json"
    challenges = json.loads(manifest.read_text()) if manifest.exists() else []
    results = json.loads(measured.read_text()) if measured.exists() else {}
    return challenges, results


LANGUAGES = {"python": "Python", "go": "Go", "typescript": "TypeScript", "javascript": "JavaScript", "rust": "Rust",
             "cpp": "C++", "c++": "C++", "java": "Java"}


def language(name):
    return LANGUAGES.get(str(name).lower(), str(name))


def origin_cell(origin):
    """Table cell: authored, or the upstream repository with a link to the commit that fixed the defect."""
    if origin == "authored":
        return "Written by the authors"
    repo = str(origin.get("repo", ""))
    fix = f'{repo}/commit/{origin["fix_commit"]}' if origin.get("fix_commit") else repo
    return (f'{esc(repo.removeprefix("https://github.com/"))}, historical defect '
            f'(<a href="{esc(fix)}">fix</a>, {esc(origin.get("license", ""))})')


def minutes(seconds):
    return f"{seconds / 60:.1f} min"


def gallery_section(challenges, results):
    runs = results.get("challenges", {})
    if not runs:
        return ""
    conditions = results.get("conditions", {})
    cards, rows = [], []
    for c in challenges:
        r = runs.get(c["slug"])
        if not r:
            continue
        rate = f'{r["solved"]} of {r["runs"]} runs'
        rows.append(f'<tr><th scope="row">{esc(c["title"])}</th><td>{esc(language(c["language"]))}</td><td>{origin_cell(c["origin"])}</td>'
                    f'<td class="n">{c["lines"]:,}</td><td class="n">{c["failing_tests"]}</td><td class="n">{rate}</td>'
                    f'<td class="n">{minutes(r["median_seconds"])}</td></tr>')
        if r["solved"] >= SOLVED_FOR_CARD:
            cards.append(f'<article><p class="eyebrow">{esc(language(c["language"]))} · {"Feature request" if c["kind"] == "feature" else "Bug report"}</p>'
                         f'<h3>{esc(c["title"])}</h3><p>{esc(c["summary"])}</p>'
                         f'<p class="rate"><b>{rate}</b> solved · median {minutes(r["median_seconds"])}</p>'
                         f'<button class="text-link" type="button" data-challenge="{esc(c["slug"])}">Use this challenge <span aria-hidden="true">→</span></button></article>')
    method = (f'<p>Each challenge is a small repository with an issue report and tests that fail on the supplied code. '
              f'We ran Local Coder {conditions.get("runs_per_challenge", 5)} times on each challenge, giving the agent only the issue text. '
              f'All runs used {esc(conditions.get("setup", "Inkling 2 Mini (UD-Q4_K_XL) on one NVIDIA L4 GPU"))}. '
              f'After each run we restored the original test files and counted the run as solved if they passed. '
              f'A run that reached the time limit was scored on the files it left. '
              f'Cards show the challenges solved in at least {SOLVED_FOR_CARD} of {conditions.get("runs_per_challenge", 5)} runs, and Table 1 lists every challenge we evaluated.</p>')
    table = ('<div class="table-wrap"><table class="data"><caption>Table 1. Measured runs per challenge.</caption>'
             '<thead><tr><th scope="col">Challenge</th><th scope="col">Language</th><th scope="col">Origin</th><th scope="col" class="n">Lines</th>'
             '<th scope="col" class="n">Failing tests</th><th scope="col" class="n">Solved</th><th scope="col" class="n">Median time</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>')
    authored = sum(1 for c in challenges if c["origin"] == "authored")
    limits = ('<p><b>Limitations.</b> The sample is small, and five runs per challenge leave wide uncertainty about each rate. '
              f'We wrote {authored} of the {len(challenges)} challenges and also developed the harness, which may favor it. '
              'Each historical defect is vendored at the parent of its upstream fix commit. In the sqlparse snapshot, an upstream source '
              'comment remains next to the defect and may make that challenge easier. '
              'All results describe one model, one quantization and one configuration.</p>')
    return feature("Challenge gallery", method + f'<div class="challenges">{"".join(cards)}</div>' + table + limits, "gallery")


def demo_page():
    challenges, results = gallery_data()
    runs = results.get("challenges", {})
    options = "".join(f'<option value="{esc(c["slug"])}">{esc(c["title"])} ({esc(language(c["language"]))})</option>'
                      for c in sorted(challenges, key=lambda c: -(runs.get(c["slug"], {}).get("solved", 0))))
    tasks = {c["slug"]: c["task"] for c in challenges}
    radios = "".join(f'<label><input type="radio" name="source" value="{value}"{" checked" if i == 0 else ""}> {label}</label>'
                     for i, (value, label) in enumerate([("gallery", "A challenge from the gallery"),
                                                         ("github", "A public GitHub repository"),
                                                         ("zip", "A zip archive of at most 10 MB"),
                                                         ("starter", "The sample project (Pacekit)")]))
    console = ('<form id="demo-form" class="demo-form">'
               f'<fieldset><legend>Workspace</legend>{radios}</fieldset>'
               f'<div class="field" data-for="gallery"><label for="demo-challenge">Challenge</label><select id="demo-challenge">{options}</select>'
               '<small>The challenge\'s issue report is entered as the first request.</small></div>'
               '<div class="field" data-for="github"><label for="demo-github">Repository address</label>'
               '<input id="demo-github" type="url" inputmode="url" spellcheck="false" placeholder="https://github.com/owner/repository">'
               '<small>The default branch is cloned (at most 20,000 files and 200 MB).</small></div>'
               '<div class="field" data-for="zip"><label for="demo-zip">Archive</label><input id="demo-zip" type="file" accept=".zip,application/zip">'
               '<small>At most 5,000 files and 50 MB when unpacked.</small></div>'
               '<div class="field" data-for="github zip"><label for="demo-test">Test command (optional)</label>'
               '<input id="demo-test" maxlength="300" spellcheck="false" placeholder="go test ./...">'
               '<small>When left empty, a command is inferred from the build files.</small></div>'
               '<div class="field"><label for="demo-code">Invite code</label>'
               '<input id="demo-code" name="code" autocomplete="off" spellcheck="false" placeholder="ABCD-EFGH-JKLM" required></div>'
               '<div><button class="action" type="submit">Start a session</button></div></form>'
               '<p id="demo-status" class="demo-status" role="status" aria-live="polite"></p>'
               '<div class="links-row"><a id="demo-open" class="action" target="_blank" rel="noopener noreferrer" hidden>Open Local Coder <span aria-hidden="true">→</span></a>'
               '<button id="demo-end" class="text-link demo-end" type="button" hidden>End the session</button></div>')
    return (mast("Try Local Coder",
                 "Each session runs Local Coder with Inkling 2 Mini on a dedicated NVIDIA L4 GPU, so no request goes to an external "
                 "model provider. A session lasts at most 20 minutes (5 without activity), its files are deleted when it ends, "
                 "and access requires an invite code.")
            + feature("Start a session", console)
            + gallery_section(challenges, results)
            + feature("Environment",
                      "<p>The agent's commands run in an isolated environment with Python 3.12, Node.js 22, Go 1.27, Rust 1.93, "
                      "Java with Maven, and C++ with CMake. Commands can install dependencies from PyPI, npm, crates.io, the Go "
                      "module proxy and Maven Central, and can clone from GitHub. All other network destinations are blocked.</p>"
                      "<p>Auto mode is enabled at the start of each session, so commands run without a confirmation for each step. "
                      "The rules that block destructive commands and protect files outside the workspace still apply. "
                      "The download button beside the project name saves the edited workspace as a zip archive.</p>")
            + feature("Benchmark replays",
                      "<p>The replays show complete sessions from our Aider Polyglot evaluation, in which Local Coder, "
                      "mini-swe-agent and Pi used the same model and settings. They include the exercises that only Local Coder "
                      "solved and the exercises on which it failed.</p>" + link("View the replays", REPLAYS))
            + DEMO_SCRIPT % (json.dumps(DEMO_BROKER), json.dumps(tasks).replace("</", "<\\/")))


LEGAL_BROKER = "https://shivamkalakaar--legal-rag-demo-broker.us-east.modal.run"

LEGAL_SCRIPT = """<script>
(() => {
  const broker = %s, $ = (id) => document.getElementById(id);
  const say = (text) => { $("demo-status").textContent = text; };
  const stages = {scheduling: "Allocating a dedicated GPU.", "loading-index": "Loading the search index.",
    "search-ready": "Search is available. The answer model is still loading.", "model-ready": "Starting answer mode.",
    ready: "Search and answers are available."};
  let session = null, timer = null;
  const store = (value) => { try { value ? sessionStorage.setItem("lr-demo", value) : sessionStorage.removeItem("lr-demo"); } catch (e) {} };
  async function call(path, body) {
    const init = body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {};
    const response = await fetch(broker + path, init);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The demonstration service did not respond.");
    return data;
  }
  function finish(text) {
    clearTimeout(timer); session = null; store(null);
    $("demo-open").hidden = $("demo-end").hidden = true; $("demo-form").hidden = false; say(text);
  }
  async function poll() {
    try {
      const s = await call("/api/status?session=" + encodeURIComponent(session));
      if (s.state === "ended") return finish("The session has ended.");
      if (s.state === "failed") return finish((s.detail ? s.detail.replace(/[.]?$/, ". ") : "The session could not be started. ") + "The session was ended.");
      say((stages[s.state] || "Starting the session.") + (s.remaining_seconds ? " Time remaining: " + Math.ceil(s.remaining_seconds / 60) + " min." : ""));
      if (s.url) { $("demo-open").href = s.url; $("demo-open").hidden = false; }
      $("demo-end").hidden = false;
    } catch (error) { say(error.message); }
    timer = setTimeout(poll, 4000);
  }
  async function begin(event) {
    event.preventDefault();
    say("Verifying the invite code.");
    try {
      session = (await call("/api/start", {code: $("demo-code").value})).session;
      store(session); $("demo-form").hidden = true; poll();
    } catch (error) { say(error.message); }
  }
  async function end() { try { await call("/api/end", {session}); } catch (e) {} finish("The session has ended."); }
  if (!broker) { $("demo-form").hidden = true; return say("The hosted demonstration is not yet available."); }
  $("demo-form").addEventListener("submit", begin); $("demo-end").addEventListener("click", end);
  call("/api/health").then((h) => { if (h.paused) { $("demo-form").hidden = true; say("The demonstration is paused until the next calendar month."); } })
    .catch(() => say("The demonstration service is not responding."));
  try { session = sessionStorage.getItem("lr-demo"); } catch (e) {}
  if (session) { $("demo-form").hidden = true; poll(); }
})();
</script>"""

# Questions checked in a hosted session on 2026-12-11 (answer mode, pipeline): each routed to the named contract and
# returned cited statements that the support check accepted.
LEGAL_EXAMPLES = [
    "Consider the Confidential Disclosure Agreement between Oracle and Hyperion; may the receiving party share "
    "confidential information with its advisers?",
    "Consider the Online Hosting Agreement between Diplomat Direct Marketing and Tadeo E-Commerce; how can either party "
    "terminate the agreement?",
]


def legal_demo_page():
    console = ('<form id="demo-form" class="demo-form">'
               '<div class="field"><label for="demo-code">Invite code</label>'
               '<input id="demo-code" name="code" autocomplete="off" spellcheck="false" placeholder="ABCD-EFGH-JKLM" required></div>'
               '<div><button class="action" type="submit">Start a session</button></div></form>'
               '<p id="demo-status" class="demo-status" role="status" aria-live="polite"></p>'
               '<div class="links-row"><a id="demo-open" class="action" target="_blank" rel="noopener noreferrer" hidden>Open Legal RAG <span aria-hidden="true">→</span></a>'
               '<button id="demo-end" class="text-link demo-end" type="button" hidden>End the session</button></div>')
    examples = ("<p>A question that begins by naming a contract, as in the examples below, is searched within that "
                "contract; other questions are searched across the whole collection.</p><ul>"
                + "".join(f"<li>{esc(q)}</li>" for q in LEGAL_EXAMPLES) + "</ul>") if LEGAL_EXAMPLES else ""
    return (mast("Try Legal RAG",
                 "Each session runs Legal RAG with Gemma 4 31B on a dedicated NVIDIA L40S GPU, so no request goes to an external "
                 "model provider. A session lasts at most 20 minutes (5 without activity), and access requires an invite code.")
            + feature("Start a session", console)
            + feature("Documents",
                      "<p>The collection contains 1,115 contracts from CUAD (Hendrycks et al., 2021) and ContractNLI "
                      "(Koreeda and Manning, 2021), both released under the Creative Commons Attribution 4.0 licence.</p>" + examples)
            + feature("Answers and citations",
                      "<p>Search mode returns ranked passages with the matching sentences highlighted. Answer mode returns "
                      "statements, each citing one or more sentences by identifier. The server replaces each identifier with "
                      "the exact sentence from the contract, so the model never writes the quoted text. A separate classifier "
                      "(MiniCheck) checks each statement against its cited sentences and marks the statements it does not support.</p>"
                      "<p>The answers are research output and are not legal advice. The evaluation report gives the "
                      "results on LegalBench-RAG.</p>"
                      '<div class="links-row">' + link("Legal RAG", "../products/legal-rag.html") + link("Evaluation report", "../research/" + S9_REPORT) + "</div>")
            + LEGAL_SCRIPT % json.dumps(LEGAL_BROKER))


def legal_results() -> str:
    """Two sentences of full-scale LegalBench-RAG results for the product page, from the public data file of its report."""
    d = s9_data()
    if not d:
        return "<p>Results are reported in the evaluation report.</p>"
    t, s, p = d["test"], d["splits"], d["mini776"]["paired"]
    tp = t["pipeline"]
    below = all(p[k]["f1"]["interval_95"][1] < 0 for k in ("pipeline-agent-studio", "pipeline-mini-swe-agent"))
    valid = ("every citation resolved to a real sentence" if tp["valid_citations"] == tp["checked_citations"] else
             f"{tp['valid_citations']:,} of {tp['checked_citations']:,} citations resolved to a real sentence")
    return (f"<p>On {s['test']['questions']:,} held-out test questions, Legal RAG reached a character-level F1 of "
            f"{tp['f1']:.3f} (95% CI {tp['interval_95']['f1'][0]:.3f} to {tp['interval_95']['f1'][1]:.3f}), against "
            f"{t['bm25']['f1']:.3f} for BM25, and {valid}. "
            + (f"On the {s['mini776']['questions']} questions shared with the legal evidence retrieval study, its F1 "
               "was below both agent harnesses of that study, which cited more precisely.</p>" if below else
               "The evaluation also compares it with the agent harnesses of the legal evidence retrieval study on "
               f"{s['mini776']['questions']} shared questions.</p>"))


def legal_rag_page():
    design = ("<ul>"
              "<li>Every sentence keeps its identifier and exact character offsets.</li>"
              "<li>A router matches the document named in the question; when the match is confident, search is limited to that document.</li>"
              "<li>Keyword (BM25) and dense rankings are fused, and a second model reranks the passages.</li>"
              "<li>The answer cites sentence identifiers, which the server resolves, so the model never writes the quoted text.</li>"
              "<li>A separate classifier (MiniCheck) checks each statement against its cited sentences and marks the ones it does not support.</li>"
              "</ul><p>The generator is Gemma 4 31B, served with llama.cpp on a dedicated GPU.</p>")
    evaluation = ("<ul>"
                  "<li>All questions and documents of LegalBench-RAG (Pipitone and Houir Alami, 2024), split by document into a development set and a held-out test set.</li>"
                  "<li>The configuration was fixed on the development set before the test run.</li>"
                  "<li>Measures: character-level precision and recall, document-routing accuracy, citation validity and unsupported statements, compared with BM25 and the two agent harnesses of the legal evidence retrieval study.</li>"
                  "</ul>" + legal_results() + link("Evaluation report", "../research/" + S9_REPORT))
    corpus = ("<p>The hosted demonstration indexes 1,115 contracts from CUAD and ContractNLI, both released under the "
              "Creative Commons Attribution 4.0 licence. Access requires an invite code.</p>" + link("Try Legal RAG", "../demo/legal-rag.html"))
    return (hero_split("Legal RAG", "Legal RAG retrieves passages from legal documents and answers questions about them, citing a source sentence for each statement.",
                       link("Try it", "../demo/legal-rag.html", True) + link("Evaluation", "../research/" + S9_REPORT), "legal-rag-art.svg",
                       kicker="Legal search", sand=True)
            + feature("How it works", design) + feature("Evaluation", evaluation) + feature("Demonstration documents", corpus)
            + supporting_research([
                ("Sentence-cited retrieval over the full LegalBench-RAG", "../research/" + S9_REPORT,
                 "A held-out evaluation of Legal RAG against BM25 and two agent harnesses."),
                ("Fine-tuning an open-weight model for legal evidence selection", "../research/" + S8_REPORT,
                 "Fine-tuned Gemma 4 31B compared with the base model and Claude Sonnet 5.5 inside Legal RAG."),
                ("Harness effect on legal evidence retrieval", "../products/legal-benchmark.html",
                 "Agent Studio compared with mini-swe-agent on LegalBench-RAG-mini.")]))


def about_page():
    profiles ="".join(f'<article class="person"><img src="../{esc(photo)}" alt="{esc(name)}" loading="lazy">'
                       f'<h3>{esc(name)}</h3><p>{esc(role)}</p>{link("LinkedIn profile", url)}</article>'
                       for name, role, photo, url in TEAM)
    return (mast("About Local AI Lab", "We develop open-source software for code editing and document analysis. We evaluate how the choice of tools and agent harness affects each system’s performance.")
            + f'<section id="people"><div class="w"><h2>Team</h2><div class="people">{profiles}</div></div></section>'
            + feature("Acknowledgments", '<p>The Knight-Hennessy Scholars program and the Startup Garage course at Stanford Graduate School of Business support this work. We use Stanford FarmShare for computation in our self-hosted experiments.</p><div class="links-row">'
                      + link("Knight-Hennessy Scholars", "https://knight-hennessy.stanford.edu/")
                      + link("Startup Garage", "https://www.gsb.stanford.edu/experience/learning/entrepreneurship/courses/startup-garage") + "</div>", "supporters"))


def join_page():
    return (mast("Join us", "We welcome research collaborations and contributions to our open-source systems.")
            + feature("Research collaboration", '<p>We study the effects of agent design on code editing and document analysis. To propose a collaboration, contact a team member through a public profile. Include the research question, the tasks or dataset, and the contribution under consideration.</p>'
                      + link("Contact a team member", "../about/#people"))
            + feature("Software contributions", '<p>Contributions may address tool use, evaluation, documentation or the product interfaces. Identify the relevant product and describe the change in a pull request to the project repository.</p><div class="links-row">'
                      + link("Local Coder source", CODER_CODE) + link("Project repository", REPO) + '</div>'))


def build():
    pages = [
        ("index.html", "Local AI Lab", "", "Open-source products for code editing and document analysis.", home_page()),
        ("products/index.html", "Products", "products", "Local Coder and Legal RAG, with documentation, source code and evaluations.",
         mast("Products", "Two open-source systems that show the evidence behind each result: the tests run on an edit, or the sentence cited for a statement.") + product_cards("../", True)),
        ("products/legal-rag.html", "Legal RAG", "products", "A retrieval system for legal documents with sentence-level citations.", legal_rag_page()),
        ("products/local-coder.html", "Local Coder", "products", "A coding agent for locally served language models.", coder_page()),
        ("demo/index.html", "Try Local Coder", "products", "A hosted Local Coder session on a dedicated GPU, by invite code.", demo_page()),
        ("demo/legal-rag.html", "Try Legal RAG", "products", "A hosted Legal RAG session on a dedicated GPU, by invite code.", legal_demo_page()),
        ("research/index.html", "Research", "research", "Controlled comparisons of agent harnesses for code editing and document analysis.", research_page()),
        ("about/index.html", "About", "about", "The team behind Local Coder and Legal RAG.", about_page()),
        ("join/index.html", "Join us", "join", "Research collaboration and open-source contributions at Local AI Lab.", join_page()),
    ]
    for path, title, active, description, body in pages:
        prefix = "../" if "/" in path else ""
        document_title = title if not active else f"{title} · Local AI Lab"
        page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(document_title)}</title><meta name="description" content="{esc(description)}">
<link rel="stylesheet" href="{prefix}lab.css">{stylesheet(prefix)}</head>
<body id="top"><a class="skip" href="#content">Skip to content</a>{navigation(prefix, active)}
<main id="content">{body}</main>
{footer(prefix)}</body></html>
'''
        target = DOCS / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hide-harness-search", action="store_true",
                    help="build without the in-progress harness search entry on the research index and the Local Coder page")
    SHOW_HARNESS_SEARCH = not ap.parse_args().hide_harness_search
    build()
