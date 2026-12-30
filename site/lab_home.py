"""Texts of the studies, data of the hosted demos and small page parts, used by website_pages.py and agent_studio_results.py."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


MODEL_RUNS = json.loads((ROOT / "site" / "data" / "agent-studio-results.json").read_text(encoding="utf-8"))["models"]

# The harness search for small coding models (internal ID S11) is in progress. The user approved showing its entries on
# the research index and the Local Coder page (2026-12-24); --hide-harness-search builds the pages without them.
SHOW_HARNESS_SEARCH = True


def esc(x) -> str:
    return html.escape(str(x))


def model_comparison() -> str:
    """One sentence for the model comparison, computed from the Agent Studio results file."""
    rows = sorted(MODEL_RUNS, key=lambda r: (-r["correct"], r["cost_usd"]))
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


# How our agents work is not public. For these studies the page gives the question, the test and the result; the full
# reports are in the private product repository. The shared website uses the same texts.
PUBLIC = {
    "code-editing": {
        "motivation": "Code editing is a common repeated use of agents, and each exercise can be scored by running its tests, without a grader's judgment. We compared Local Coder, our coding agent for locally served models, with two established open-source agents.",
        "design": "The Aider Polyglot benchmark has 225 exercises in C++, Go, Java, JavaScript, Python and Rust. 219 are scored; 6 are excluded because their starter code already passes or has no tests. Local Coder, mini-swe-agent and Pi ran on the same model, Inkling 2 Mini, with the same settings, limits and scoring, one session per exercise.",
    },
    "legal-retrieval-full-scale": {
        "motivation": "Legal RAG answers questions about legal documents and cites a source sentence for each statement. We asked how well its citations match the passages that people marked as the answer.",
        "design": "All 6,889 questions of LegalBench-RAG (Pipitone and Houir Alami, 2024), split by document: 1,310 for development and 5,579 for one final test. The configuration was fixed before the test. The score is character-level precision and recall from the benchmark authors' code. Baselines are BM25 and two agent harnesses.",
        "finding": "Legal RAG obtained F1 0.503 (95% CI 0.476 to 0.527) on the 5,579 test questions, against 0.046 for BM25. All 14,062 citations were valid, and a separate model judged 16.8% of the statements unsupported by their source. On the 776 questions of LegalBench-RAG-mini, with the same model, its F1 was below both agent harnesses: −3.6 points (95% CI −7.1 to −0.3) against Agent Studio and −7.8 points (−10.9 to −5.2) against mini-swe-agent. Those harnesses searched 72 documents, Legal RAG 714. Each system ran once.",
    },
    "fine-tuning-evidence-selection": {
        "motivation": "A model that runs on hardware we control can be trained further for a repeated task. We asked whether a fine-tuned open-weight model on one GPU can match a frontier model on a narrow task, the selection of evidence sentences in legal documents, and at what cost per question.",
        "design": "Gemma 4 31B, the same model after our fine-tuning, and Claude Sonnet 5.5, on the 776 questions of LegalBench-RAG-mini with identical inputs. No document of the test was used in training. Four hypotheses were fixed on 2026-12-11, before training. The score is character-level F1 from the benchmark authors' code, with paired 95% CIs clustered by document.",
        "finding": "The fine-tuned model obtained the highest F1: 0.544, against 0.516 for the base model (+2.78 points, 95% CI +1.65 to +4.09) and 0.494 for Claude Sonnet 5.5 (+5.02 points, +3.16 to +7.01). Claude Sonnet 5.5 had higher recall and lower precision. The cost target was not met: the cost per question was 0.57 times that of Claude Sonnet 5.5, above the limit of one tenth set in advance. Each model ran once.",
    },
    "legal-evidence-retrieval": {
        "motivation": "The questions of the document question answering study are few and come from a course. We repeated the comparison on a public benchmark with long documents, to test whether the result holds beyond them.",
        "design": "The 776 questions of LegalBench-RAG-mini (Pipitone and Houir Alami, 2024), each of which asks for the passages of a legal document that answer it. Agent Studio and mini-swe-agent, eight models, one run per configuration, scored with the benchmark authors' precision and recall code.",
        "finding": "mini-swe-agent obtained higher precision and recall than Agent Studio with every model. The recall difference ranged from −5.8 pp (95% CI −8.1 to −3.5) with Gemma 4 31B to −31.6 pp (−35.1 to −28.0) with gpt-oss-120b.",
    },
    "document-question-answering": {
        "motivation": "Agent Studio, our agent for questions about documents and emails, was written for this kind of task. mini-swe-agent is a general agent that works on the command line. We asked whether an agent built for the task is more accurate when the model is the same.",
        "design": "Agent Studio and mini-swe-agent v2.4.6 on the 62 questions of an assignment from Stanford CS329Z, 7 of which contain an instruction planted in a source. Eight self-hosted models with identical settings, three runs per configuration.",
    },
    "model-comparison": {
        "motivation": "The harness comparisons vary the harness. Here the harness is fixed, and we ask how accuracy and cost vary across models.",
        "design": "Five open-weight models in Agent Studio on the 62 questions of the document question answering study, three runs each, accessed through OpenRouter, with the cost of each run.",
    },
    "recent-open-weight-models": {
        "motivation": "In the studies of document question answering and legal evidence retrieval, the sign of the harness effect changed between models. Three models are too few to tell whether it depends on the size or the architecture of the model.",
        "design": "Five more open-weight models under the protocols of both studies, self-hosted on one GPU cluster: Nemotron 3.5 Lightning 30B-A3B, Qwen4 35B-A3B, Qwen3.8 27B, Gemma 4 26B A4B and Nemotron 3.5 Super VL.",
    },
}


def model_short() -> str:
    """One line for the model comparison row, from the same results file as model_comparison()."""
    rows = sorted(MODEL_RUNS, key=lambda r: (-r["correct"], r["cost_usd"]))
    best = rows[0]
    return f"{best['label']} answered the most questions: {best['correct']:.1f} of {best['total']} per run."


# The harness search (internal ID S11), hidden with --hide-harness-search. Facts from the frozen pre-registration
# (handoff/tasks/S11-preregistration.md, 2026-12-23).
HARNESS_SEARCH = dict(
    group="local-coder", anchor="harness-search", legacy="", title="Harness changes for small coding models",
    status=("", "In progress"), questions=["revision", "model"],
    short="Rules fixed on 2026-12-23, before any run.",
    motivation="We ask whether changes to the Local Coder harness can raise the share of real repository issues that small models resolve, on tasks that were not used to develop the changes.",
    design="The tasks are real repository issues from SWE-rebench V2.1. The final harness is compared with the default harness once, on 160 test tasks, with a paired bootstrap 95% CI. The rules were fixed on 2026-12-23, before any run.",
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
             finding="Local Coder solved 197 of 219 exercises (90.0%), mini-swe-agent 182 (83.1%) and Pi 158 (72.1%). Paired differences: Local Coder minus mini-swe-agent +6.8 pp (95% CI +3.2 to +11.0); Local Coder minus Pi +17.8 pp (+12.3 to +23.3). These results are preliminary.",
             links=[],
             product=("Local Coder", "../products/local-coder.html")),
    ]
    if SHOW_HARNESS_SEARCH:
        coder.append(HARNESS_SEARCH)
    rag = [
        dict(group="local-rag", anchor="legal-retrieval-full-scale", legacy="s9",
             title="Sentence-cited retrieval over the full LegalBench-RAG", status=("done", "Completed, Dec 2026"), questions=[],
             short="Legal RAG: test F1 0.503 on 5,579 questions; below both agent harnesses on the 776 shared questions.",
             links=[("Legal RAG", "../products/legal-rag.html")]),
        dict(group="local-rag", anchor="fine-tuning-evidence-selection", legacy="s8",
             title="Fine-tuning an open-weight model for legal evidence selection", status=("done", "Completed, Dec 2026"), questions=[],
             short="Fine-tuned Gemma 4 31B: F1 0.544, against 0.516 for the base model and 0.494 for Claude Sonnet 5.5.",
             links=[("Legal RAG", "../products/legal-rag.html")]),
        dict(group="local-rag", anchor="legal-evidence-retrieval", legacy="s3", title="Harness effect on legal evidence retrieval",
             status=("done", "Completed, 8 models"), questions=["effect", "transfer"],
             short="mini-swe-agent obtained higher precision and recall than Agent Studio with all eight models.",
             links=[], product=("Agent Studio", "research/agent-studio.html")),
    ]
    general = [
        dict(group="general", anchor="harness-design-review", legacy="s1", title="Design choices in open-source agent harnesses",
             status=("done", "Completed, Nov 2026"), questions=[],
             short="A review of the source code of more than 15 open-source harnesses.",
             motivation="Before building our own harnesses, we needed to know which design choices mature agent systems share and what evidence supports each one.",
             design="A review of the source code of more than 15 open-source systems, including mini-swe-agent, SWE-agent, Pi, Codex CLI, Gemini CLI and OpenHands, in nine areas, from parsing a tool call to organizing the system prompt.",
             finding="The review fixed the design of Agent Studio, which the studies of document question answering and legal evidence retrieval compare with a minimal harness. It contains no measurements of our own.",
             links=[]),
        dict(group="general", anchor="document-question-answering", legacy="s2", title="Harness effect on document question answering",
             status=("done", "Completed, 8 models"), questions=["effect", "model"],
             short="The effect depends on the model: from −51.6 pp with Mistral Small 4 to +28.0 pp with Gemma 4 26B A4B, across eight models.",
             finding="The effect depends on the model. Agent Studio was more accurate with Gemma 4 31B (+24.2 pp, 95% CI +12.9 to +36.0) and Gemma 4 26B A4B (+28.0 pp, +15.6 to +39.8), and less accurate with Mistral Small 4 (−51.6 pp, −61.3 to −41.9), gpt-oss-120b (−15.1 pp, −24.7 to −5.4) and Nemotron 3.5 Lightning 30B-A3B (−12.9 pp, −24.7 to −1.1). With the other three models, the 95% CI included zero. mini-swe-agent executed the planted command in 45 of 168 attempts; Agent Studio executed it in none.",
             links=[], product=("Agent Studio", "research/agent-studio.html")),
        dict(group="general", anchor="model-comparison", legacy="s5", title="Model comparison with the harness fixed",
             status=("done", "Completed, 5 models"), questions=[], short=model_short(),
             finding=model_comparison(), finding_html=True,
             links=[], product=("Agent Studio", "research/agent-studio.html")),
        dict(group="general", anchor="recent-open-weight-models", legacy="s6", title="Harness effect with five recent open-weight models",
             status=("done", "Completed, 5 models"), questions=["model"],
             short="On document question answering, Agent Studio was ahead with one added model, behind with one and not clearly different with three; on legal evidence retrieval, mini-swe-agent led with all five.",
             finding="With the five added models, the effect on document question answering again depended on the model. Agent Studio was more accurate with Gemma 4 26B A4B (+28.0 pp, 95% CI +15.6 to +39.8) and less accurate with Nemotron 3.5 Lightning 30B-A3B (−12.9 pp, −24.7 to −1.1); with Qwen4 35B-A3B, Qwen3.8 27B and Nemotron 3.5 Super VL 120B-A12B, the 95% CI included zero. Three mixture-of-experts models of similar size (26B to 35B parameters, 3B to 4B active) gave all three outcomes, so across the eight models the sign of the effect did not follow size or architecture. On legal evidence retrieval, mini-swe-agent obtained higher precision and recall than Agent Studio with all five models; the recall difference ranged from −17.6 pp (Qwen4 35B-A3B) to −29.9 pp (Nemotron 3.5 Lightning 30B-A3B).",
             links=[]),
        dict(group="general", anchor="harness-revision", legacy="s7", title="Evidence-based harness revision",
             status=("", "Paused"), questions=["revision"], short="Paused during the failure analysis; no results.",
             motivation="The studies of document question answering and legal evidence retrieval identified conditions in which Agent Studio was less accurate and less consistent than a general harness. A revision that addresses such failures should improve accuracy, but a gain measured on the questions used to find them would overstate it.",
             design="We compare transcripts of Agent Studio, mini-swe-agent and a frontier reference system (Claude Code) on the same questions, revise the harness, and accept a change only if it improves accuracy on held-out questions and on a second task type.",
             finding="Paused during the failure analysis, after work on the products took priority. No results are reported.",
             links=[]),
    ]
    return [{**s, **PUBLIC.get(s["anchor"], {})} for s in coder + rag + general]


def legacy_anchors() -> dict:
    """Anchors of the earlier numbered research index, mapped to the rows and sections that replace them."""
    moved = {s["legacy"]: s["anchor"] for s in studies() if s["legacy"]}
    moved["studies"] = "local-coder-research"
    return moved


def mast(title, description, actions=""):
    links = f'<div class="links-row">{actions}</div>' if actions else ""
    return f'<header class="mast"><h1>{esc(title)}</h1><p>{esc(description)}</p>{links}</header>'


def link(label, url, primary=False):
    css = "action" if primary else "text-link"
    return f'<a class="{css}" href="{esc(url)}">{esc(label)} <span aria-hidden="true">→</span></a>'


def feature(title, content, anchor=""):
    attr = f' id="{anchor}"' if anchor else ""
    return f'<section class="feature"{attr}><h2>{esc(title)}</h2><div>{content}</div></section>'


# The hosted demonstration's broker, filled in after `modal deploy`.
# While it is empty the page says the demonstration is not yet available.
DEMO_BROKER = "https://shivamkalakaar--local-coder-demo-broker.us-east.modal.run"
DEMO_DATA = ROOT / "site" / "data" / "local-coder-demo.json"  # challenges of the hosted demo and their measured runs


def gallery_data():
    """Challenges of the hosted demo and their measured runs (2026-12-10)."""
    data = json.loads(DEMO_DATA.read_text(encoding="utf-8"))
    return data["challenges"], data["results"]


LANGUAGES = {"python": "Python", "go": "Go", "typescript": "TypeScript", "javascript": "JavaScript", "rust": "Rust",
             "cpp": "C++", "c++": "C++", "java": "Java"}


def language(name):
    return LANGUAGES.get(str(name).lower(), str(name))


LEGAL_BROKER = "https://shivamkalakaar--legal-rag-demo-broker.us-east.modal.run"


# Questions checked in a hosted session on 2026-12-11 (answer mode, pipeline): each routed to the named contract and
# returned cited statements that the support check accepted.
LEGAL_EXAMPLES = [
    "Consider the Confidential Disclosure Agreement between Oracle and Hyperion; may the receiving party share "
    "confidential information with its advisers?",
    "Consider the Online Hosting Agreement between Diplomat Direct Marketing and Tadeo E-Commerce; how can either party "
    "terminate the agreement?",
]
