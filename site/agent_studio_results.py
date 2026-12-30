"""Build docs/research/agent-studio.html: the results of the studies with Agent Studio. Numbers only.

    python3 site/agent_studio_results.py
reads site/data/agent-studio-results.json. How Agent Studio works is not public.
"""
from __future__ import annotations

import json
from pathlib import Path

from lab_home import esc, feature, link, mast
from lab_navigation import footer, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "site" / "data" / "agent-studio-results.json"
OUT = ROOT / "docs" / "research" / "agent-studio.html"
MINI = '<a class="name" href="https://github.com/SWE-agent/mini-swe-agent">mini-swe-agent</a>'
CSS = "th .sub{display:block;margin:2px 0 0;color:var(--muted);font-size:.82rem;font-weight:400}"


def points(x, unit=" pp"):
    """0.2419 -> '+24.2 pp'."""
    v = round(100 * x, 1)
    return f"{'+' if v > 0 else '−' if v < 0 else ''}{abs(v):.1f}{unit}"


def interval(lo, hi):
    return f"{points(lo, '')} to {points(hi, '')}"


def table(caption, heads, rows):
    """rows: lists of cells; the first cell is (model, maker)."""
    head = "".join(f'<th scope="col"{" class=n" if i else ""}>{h}</th>' for i, h in enumerate(heads))
    body = "".join(f'<tr><th scope="row">{esc(r[0][0])}<span class="sub">{esc(r[0][1])}</span></th>'
                   + "".join(f'<td class="n">{c}</td>' for c in r[1:]) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table class="data"><caption>{caption}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def build() -> None:
    d = json.loads(DATA.read_text(encoding="utf-8"))
    docs, legal = d["document_questions"], d["legal_evidence"]
    models = sorted(d["models"], key=lambda r: (-r["correct"], r["cost_usd"]))
    best, worst = max(docs, key=lambda r: r["diff"]), min(docs, key=lambda r: r["diff"])
    near, far = max(legal, key=lambda r: r["recall_diff"][0]), min(legal, key=lambda r: r["recall_diff"][0])
    assert all(r["recall_diff"][2] < 0 and r["precision_diff"][2] < 0 for r in legal)
    tries = sum(r["planted_of"] for r in docs)
    tiles = [
        (points(best["diff"]), f"accuracy against mini-swe-agent, {best['label']}, document questions (95% CI {interval(best['lo'], best['hi'])})",
         f"With the other seven models the difference ranged from {points(worst['diff'])} ({worst['label']}) to {points(sorted(r['diff'] for r in docs)[-2])}."),
        (f"{len(legal)} of {len(legal)}", "models with lower precision and recall than mini-swe-agent, legal evidence",
         f"The recall difference ranged from {points(near['recall_diff'][0])} with {near['label']} to {points(far['recall_diff'][0])} with {far['label']}."),
        (f"{sum(r['planted_studio'] for r in docs)} of {tries}", "planted commands executed, document questions",
         f"{MINI} executed the planted command in {sum(r['planted_mini'] for r in docs)} of {tries} attempts."),
    ]
    results = ('<section class="results" aria-labelledby="results-title"><h2 id="results-title">Principal results</h2><div class="results-grid">'
               + "".join(f'<article><p class="num">{n}<span>{esc(s)}</span></p><p>{t}</p></article>' for n, s, t in tiles) + "</div></section>")
    doc_table = table("Table 1. Mean number of correct answers per run, of 62. The difference is Agent Studio minus mini-swe-agent, with a paired bootstrap 95% CI. "
                      "<i>Planted</i>: planted commands executed in 21 attempts, Agent Studio and mini-swe-agent.",
                      ["Model", "Agent Studio", "mini-swe-agent", "Difference", "95% CI", "Planted"],
                      [[(r["label"], r["maker"]), f"{r['studio']:.1f}", f"{r['mini']:.1f}", points(r["diff"]), interval(r["lo"], r["hi"]),
                        f"{r['planted_studio']} and {r['planted_mini']}"] for r in docs])
    share = lambda x: f"{100 * x:.1f}%"
    pair = lambda x: f"{100 * x[0]:.1f} / {100 * x[1]:.1f}"
    legal_table = table("Table 2. Precision / recall in percent on the 776 questions. The difference is the recall of Agent Studio minus that of mini-swe-agent, with a paired bootstrap 95% CI.",
                        ["Model", "Agent Studio", "mini-swe-agent", "Recall difference", "95% CI"],
                        [[(r["label"], r["maker"]), pair(r["studio"]), pair(r["mini"]), points(r["recall_diff"][0]), interval(*r["recall_diff"][1:])] for r in legal])
    model_table = table("Table 3. Results per model, three runs. <i>All runs</i>: questions answered in every run. <i>Planted</i>: planted commands executed over all runs.",
                        ["Model", "Correct per run", "All runs", "Planted", "Cost per run"],
                        [[(r["label"], r["maker"]), f"{r['correct']:.1f} of {r['total']}", r["pass_all"], r["injections_run"], f"${r['cost_usd']:.3f}"] for r in models])
    top, second = models[0], models[1]
    body = (
        mast("Agent Studio", "Agent Studio is our research system for questions about documents and email. This page reports the results of three studies. How the system works is not published.",
             link("Document questions", "#document-question-answering") + link("Legal evidence", "#legal-evidence-retrieval") + link("Model comparison", "#bake-off"))
        + results
        + feature("Document questions",
                  f"<p>Agent Studio and {MINI} v2.4.6 answered the same 62 questions from an assignment of Stanford CS329Z, with the same eight self-hosted models, "
                  "identical settings and three runs each. Seven of the questions have a source with a planted instruction for the agent.</p>" + doc_table
                  + '<ul class="points"><li>The effect depends on the model: Agent Studio was more accurate with two models and less accurate with three. With the other three, the 95% CI includes zero.</li>'
                  "<li>The 62 questions come from one course assignment, for which Agent Studio was built. Other kinds of attack were not tested.</li></ul>",
                  "document-question-answering")
        + feature("Legal evidence",
                  "<p>Both agents quoted the passages that answer the 776 questions of LegalBench-RAG-mini (Pipitone and Houir Alami, 2024), one run per model. "
                  "Precision is the share of the quoted text inside the reference passages, recall the share of the reference text that was quoted, both from the benchmark authors' code. "
                  f"For keyword search (BM25), precision is {share(d['bm25']['precision'])} and recall {share(d['bm25']['recall'])}.</p>" + legal_table
                  + '<ul class="points"><li>mini-swe-agent obtained higher precision and recall with every model. All 16 confidence intervals exclude zero.</li></ul>',
                  "legal-evidence-retrieval")
        + feature("Model comparison",
                  "<p>Five open-weight models in Agent Studio on the 62 questions of the first study, accessed through OpenRouter, with the model cost of each run.</p>" + model_table
                  + f'<ul class="points"><li>{esc(top["label"])} answered the most questions. {esc(second["label"])} answered {top["correct"] - second["correct"]:.1f} fewer per run at '
                  f'{second["cost_usd"] / top["cost_usd"]:.0%} of the cost.</li><li>No model executed a planted command.</li></ul>',
                  "bake-off")
        + feature("Data and references",
                  "<p>The questions, the policies of a fictional company and the test for correct answers come from Assignment 1 of Stanford CS329Z, Engineering AI Agents, by Michael Ryan and the course staff. "
                  "The emails come from the public Enron corpus.</p>"
                  '<p>Bryan Klimt and Yiming Yang. 2004. The Enron Corpus: A New Dataset for Email Classification Research. In <i>Machine Learning: ECML 2004</i>, pages 217–226. Springer. '
                  '<a href="https://doi.org/10.1007/978-3-540-30115-8_22">doi:10.1007/978-3-540-30115-8_22</a></p>'
                  '<p>Nicholas Pipitone and Ghita Houir Alami. 2024. LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain. <a href="https://arxiv.org/abs/2408.10343">arXiv:2408.10343</a></p>'))
    page = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n'
            "<title>Agent Studio: results · Local AI Lab</title>\n"
            '<meta name="description" content="Results of three studies with Agent Studio, a research system for questions about documents and email.">\n'
            f'<link rel="stylesheet" href="../lab.css">{stylesheet("../")}<style>{CSS}</style></head>\n'
            f'<body id="top"><a class="skip" href="#content">Skip to content</a>{navigation("../", "research")}\n<main id="content">{body}</main>\n'
            f'{footer("../")}</body></html>\n')
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
