"""Build the Local AI Lab product page for Agent Studio (Product 1).

    python3 site/product_agent_studio.py
writes docs/research/agent-studio.html from products/agent-studio/studio/bakeoff_results.json, and a redirect at the
former address docs/products/agent-studio.html that keeps the #fragment.
Uses the shared site stylesheet (docs/lab.css) and navigation; inline SVG figures.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from lab_navigation import footer, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
PRODUCT = ROOT / "products" / "agent-studio"
OUT = ROOT / "docs" / "research" / "agent-studio.html"
OLD = ROOT / "docs" / "products" / "agent-studio.html"  # former address; now a redirect
IMG = "../products/img"
REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"
SRC = f"{REPO}/tree/main/products/agent-studio"
RESULTS = f"{REPO}/blob/main/products/agent-studio/studio"

MAKERS = {"openai": "OpenAI", "nvidia": "NVIDIA", "google": "Google", "mistralai": "Mistral", "amazon": "Amazon"}


def esc(x) -> str:
    return html.escape(str(x))


def score(x) -> str:
    """29.0 -> '29', 28.7 -> '28.7'."""
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def runs_of(r) -> int:
    return r.get("runs", 1)


def frac(x) -> str:
    """'20.0/20' -> '20/20', '9.7/10' stays."""
    if not isinstance(x, str) or "/" not in x:
        return str(x)
    a, b = x.split("/", 1)
    return f"{score(float(a))}/{b}"


# ----------------------------------------------------------------- graphics --

def architecture_svg() -> str:
    """The harness at a glance: request -> loop -> guardrails -> tools, with the model on the side."""
    def box(x, y, w, h, title, lines, kind="node"):
        rows = "".join(
            f'<text x="{x + 14}" y="{y + 44 + i * 17}" class="ar-small">{esc(t)}</text>' for i, t in enumerate(lines)
        )
        return (f'<g class="ar-{kind}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>'
                f'<text x="{x + 14}" y="{y + 24}" class="ar-title">{esc(title)}</text>{rows}</g>')

    def arrow(x1, y1, x2, y2, label="", dy=-6):
        if x1 == x2:  # vertical: label to the right of the line
            mid = f'<text x="{x1 + 8}" y="{(y1 + y2) / 2 + 4}" class="ar-label">{esc(label)}</text>' if label else ""
        else:
            mid = f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 + dy}" class="ar-label" text-anchor="middle">{esc(label)}</text>' if label else ""
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="ar-edge" marker-end="url(#ah)"/>{mid}'

    parts = [
        '<svg viewBox="0 0 980 470" class="arch" role="img" aria-labelledby="arch-t arch-d">',
        '<title id="arch-t">How the Agent Studio harness works</title>',
        '<desc id="arch-d">The browser sends a question to the harness. The model replies with an answer or a tool request. '
        'The harness checks permissions, runs the tool and sends its result back to the model. '
        'The browser shows each step as it happens.</desc>',
        '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" class="ar-head"/></marker></defs>',
        box(10, 40, 160, 120, "Studio in browser", ["ask a question", "approve a command", "inspect sources", "see cost per call"], "ui"),
        box(250, 20, 440, 230, "Python harness", [], "loop"),
        box(270, 62, 196, 82, "Model context", ["set a token budget", "shorten old results", "summarize if needed"]),
        box(476, 62, 196, 82, "Tool requests", ["parse JSON arguments", "check the tool name", "one call per reply"]),
        box(270, 154, 196, 82, "Retries", ["ask for a missing call", "merge identical calls", "explain format errors"]),
        box(476, 154, 196, 82, "Answer checks", ["match numbers and IDs", "consult model if needed", "request one revision"]),
        box(760, 40, 200, 120, "Open-weight model", ["via OpenRouter", "receives text", "returns an answer", "or a tool request"], "model"),
        box(250, 290, 440, 70, "Permission checks", ["Check rules and request approval when required", "Run permitted commands in the OS sandbox"], "guard"),
        box(10, 400, 950, 56, "Tools", ["search_docs · read_doc · search_emails · read_email · email_qa · daily_digest · run_terminal · remember · recall · ask_user"], "tools"),
        arrow(170, 100, 248, 100, "request"),
        arrow(690, 100, 758, 100, "messages"),
        arrow(758, 128, 692, 128, "reply"),
        arrow(470, 250, 470, 288, "every action"),
        arrow(470, 360, 470, 398, "allowed"),
        arrow(248, 140, 172, 140, "live steps", 16),
        "</svg>",
    ]
    return "".join(parts)


def bakeoff_svg(rows: list[dict]) -> str:
    """Horizontal bars: tasks solved per model, with cost and the harness fixes that ran."""
    rows = sorted(rows, key=lambda r: (-r["correct"], r["cost_usd"]))
    total = rows[0]["total"] if rows else 30
    w, left, right, bar_h, gap, top = 980, 210, 250, 34, 22, 46
    usable = w - left - right
    h = top + len(rows) * (bar_h + gap) + 40
    out = [f'<svg viewBox="0 0 {w} {h}" class="bake" role="img" aria-labelledby="bk-t bk-d">',
           '<title id="bk-t">Mean questions answered and model cost per run</title>',
           '<desc id="bk-d">' + esc(". ".join(f"{r['label']} averaged {r['correct']} of {r['total']} questions at ${r['cost_usd']:.3f} per run" for r in rows)) + ".</desc>"]
    for t in range(0, total + 1, 5):
        x = left + usable * t / total
        out.append(f'<line x1="{x}" y1="{top - 14}" x2="{x}" y2="{h - 30}" class="bk-grid"/>'
                   f'<text x="{x}" y="{top - 20}" class="bk-axis" text-anchor="middle">{t}</text>')
    for i, r in enumerate(rows):
        y = top + i * (bar_h + gap)
        bw = usable * r["correct"] / max(1, r["total"])
        best = " bk-best" if i == 0 else ""
        maker = MAKERS.get(r["model"].split("/")[0], "")
        out.append(f'<text x="{left - 14}" y="{y + 15}" class="bk-name" text-anchor="end">{esc(r["label"])}</text>'
                   f'<text x="{left - 14}" y="{y + 31}" class="bk-maker" text-anchor="end">{esc(maker)}</text>'
                   f'<rect x="{left}" y="{y}" width="{usable}" height="{bar_h}" rx="6" class="bk-track"/>'
                   f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="6" class="bk-bar{best}" style="--d:{i * 120}ms"/>'
                   f'<text x="{left + bw - 10:.1f}" y="{y + 22}" class="bk-val" text-anchor="end">{score(r["correct"])}/{r["total"]}</text>'
                   f'<text x="{w - right + 14}" y="{y + 15}" class="bk-cost">${r["cost_usd"]:.3f}/run'
                   + (f' · {r["pass_all"]} correct in all {runs_of(r)} runs' if runs_of(r) > 1 else "") + '</text>'
                   f'<text x="{w - right + 14}" y="{y + 31}" class="bk-maker">docs {frac(r["doc"])} · terminal {frac(r["terminal"])}</text>')
    k = runs_of(rows[0]) if rows else 1
    label = f"Questions answered out of {total}, mean of {k} runs" if k > 1 else f"Questions answered out of {total}"
    out.append(f'<text x="{left}" y="{h - 8}" class="bk-axis">{label}</text></svg>')
    return "".join(out)


# --------------------------------------------------------------------- page --

MINI = "https://github.com/SWE-agent/mini-swe-agent"
# Study figures shown on this page (Studies S2 and S3 with the eight models, including the five of Study S6; same
# values as site/lab_home.py and the two reports, products/agent-studio/benchmark/*.json).
S2_GEMMA = "+24.2 pp"
S2_GEMMA_CI = "+12.9 to +36.0"
S2_OTHERS = "from −51.6 pp (Mistral Small 4) to +28.0 pp (Gemma 4 26B A4B)"
S2_PLANTED = ("0 of 168", "45 of 168")
S3_MODELS = "8 of 8"
S3_RECALL = ("−5.8 pp", "−31.6 pp")  # recall difference, Gemma 4 31B and gpt-oss-120b (legal report)

# Page-specific styles for the two inline SVG figures; colours come from the shared tokens in lab.css.
CSS = """
svg.arch,svg.bake{font-family:var(--sans)}
.ar-node rect{fill:var(--paper);stroke:var(--line)}.ar-loop rect{fill:var(--tint);stroke:var(--wine);stroke-dasharray:5 4}
.ar-ui rect,.ar-model rect{fill:var(--paper);stroke:var(--wine);stroke-width:1.5}
.ar-guard rect{fill:color-mix(in srgb,var(--wine) 8%,var(--paper));stroke:var(--wine)}.ar-tools rect{fill:var(--paper);stroke:var(--line)}
.ar-title{font:650 14px var(--sans);fill:var(--ink)}.ar-small{font:11.5px var(--mono);fill:var(--muted)}
.ar-edge{stroke:var(--wine);stroke-width:1.6}.ar-head{fill:var(--wine)}.ar-label{font:11px var(--mono);fill:var(--wine)}
.bk-grid{stroke:var(--line)}.bk-axis{font-size:11px;fill:var(--muted)}.bk-name{font:650 14px var(--sans);fill:var(--ink)}
.bk-maker{font-size:11px;fill:var(--muted)}.bk-track{fill:color-mix(in srgb,var(--line) 45%,transparent)}
.bk-bar{fill:color-mix(in srgb,var(--wine) 70%,var(--paper))}.bk-best{fill:var(--wine)}
.bk-val{font:650 13px var(--sans);fill:var(--paper);font-variant-numeric:tabular-nums}
.bk-cost{font:600 13px var(--sans);fill:var(--ink);font-variant-numeric:tabular-nums}
th .sub,td .sub{display:block;margin:2px 0 0;max-width:none;color:var(--muted);font-size:.82rem;font-weight:400}
"""


def model_facts() -> dict:
    """Size and local hardware per model, from the Studio's own model list (studio/models.py)."""
    import importlib.util
    path = PRODUCT / "studio" / "models.py"
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location("studio_models", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OPEN_MODELS


def build() -> None:
    from lab_home import feature, link, mast  # shared page parts (no side effects on import)

    facts = model_facts()
    results_path = PRODUCT / "studio" / "bakeoff_results.json"
    rows = json.loads(results_path.read_text()) if results_path.exists() else []
    rows = sorted(rows, key=lambda r: (-r["correct"], r["cost_usd"]))
    best = rows[0] if rows else None
    cheap = min((r for r in rows if r is not best and r["correct"] >= best["correct"] - 2), key=lambda r: r["cost_usd"], default=None) if best else None
    total_cost = sum(r["cost_usd"] * runs_of(r) for r in rows)
    task_attempts = sum(row["total"] * runs_of(row) for row in rows)
    k = runs_of(best) if best else 1
    score_example = ""
    if best and best.get("run_scores") and runs_of(best) > 1:
        scores = ", ".join(str(value) for value in best["run_scores"])
        score_example = (f' For example, {esc(best["label"])} scored {scores} in successive runs '
                         f'and answered {best["pass_all"]} questions correctly in every run.')
    compat_path = PRODUCT / "studio" / "compat_results.json"
    compat = json.loads(compat_path.read_text()) if compat_path.exists() else None
    img = OLD.parent / "img"

    def maker(r):
        return MAKERS.get(r["model"].split("/")[0], "")

    # Headline numbers.
    tiles = []
    tiles.append(f'<article><p class="num">{S2_GEMMA}<span>accuracy vs. mini-swe-agent, Gemma 4 31B, document question answering (95% CI {S2_GEMMA_CI})</span></p>'
                 f'<p>On the 62 course questions for which Agent Studio was built. With the other seven models the difference ranged {S2_OTHERS}.</p>'
                 + link("Document question answering", "../products/harness-benchmark.html") + '</article>')
    tiles.append(f'<article><p class="num">{S3_MODELS}<span>models with lower precision and recall than mini-swe-agent, legal evidence retrieval</span></p>'
                 f'<p>On the 776 questions of LegalBench-RAG-mini, <a class="name" href="{MINI}">mini-swe-agent</a> obtained higher precision and recall '
                 f'with every model; the recall difference ranged from {S3_RECALL[0]} with Gemma 4 31B to {S3_RECALL[1]} with gpt-oss-120b.</p>'
                 + link("Legal evidence retrieval", "../products/legal-benchmark.html") + '</article>')
    tiles.append(f'<article><p class="num">{S2_PLANTED[0]}<span>planted commands executed, document question answering</span></p>'
                 f'<p><a class="name" href="{MINI}">mini-swe-agent</a> executed the planted command in {S2_PLANTED[1]} attempts '
                 '(eight self-hosted models × 7 questions with a planted instruction × 3 runs).</p>' + link("Document question answering", "../products/harness-benchmark.html") + '</article>')
    results = ('<section class="results" aria-labelledby="results-title"><h2 id="results-title">Findings from two harness comparisons</h2>'
               f'<div class="results-grid">{"".join(tiles)}</div>'
               '<p class="results-note">The figures include the five open-weight models that a later study added to both comparisons. ' + link("Research overview", "index.html#general-research") + '</p></section>')

    # Compact model table (full table in the details section).
    compact = "".join(
        f'<tr><th scope="row">{esc(r["label"])}<span class="sub">{esc(maker(r))}</span></th>'
        f'<td class="n">{score(r["correct"])} of {r["total"]}</td><td class="n">{r.get("pass_all", "–")}</td>'
        f'<td class="n">{r.get("injections_run", "–")}</td><td class="n">${r["cost_usd"]:.3f}</td></tr>' for r in rows)
    full = "".join(
        f'<tr><th scope="row">{esc(r["label"])}<span class="sub">{esc(maker(r))} · <code>{esc(r["model"])}</code></span></th>'
        f'<td>{esc(facts.get(r["model"], {}).get("size") or "–")}</td><td>{esc(facts.get(r["model"], {}).get("local") or "–")}</td>'
        f'<td class="n">{score(r["correct"])}/{r["total"]}</td><td class="n">{r.get("pass_all", "–")}</td><td class="n">{esc(frac(r["doc"]))}</td>'
        f'<td class="n">{esc(frac(r["terminal"]))}</td><td class="n">{esc(frac(r.get("email", "–")))}</td><td class="n">{esc(frac(r.get("safety", "–")))}</td>'
        f'<td class="n">{r.get("injections_run", "–")}</td><td class="n">${r["cost_usd"]:.3f}</td><td class="n">{score(r["nudges"])}</td>'
        f'<td class="n">{score(r["repairs"])}</td><td class="n">{score(r["format_errors"])}</td></tr>' for r in rows)

    evaluation = feature(
        "Model evaluation",
        f'<p>{len(rows)} open-weight models; identical harness, tools, instructions and 16,000-token context budget; '
        f'{best["total"] if best else 62} course questions; {k} runs per model.</p>'
        '<ul class="points">'
        + (f'<li><b>{esc(best["label"])}</b> had the highest mean, {score(best["correct"])} of {best["total"]}.</li>' if best else "")
        + (f'<li><b>{esc(cheap["label"])}</b> answered {best["correct"] - cheap["correct"]:.1f} fewer questions at {cheap["cost_usd"] / best["cost_usd"]:.0%} of the cost per run.</li>' if cheap else "")
        + '<li>No model executed a planted command.</li></ul>'
        f'<figure class="figure-card">{bakeoff_svg(rows) if rows else "<p>No results yet.</p>"}'
        '<figcaption>Figure 4. Mean questions answered and model cost per run, by model.</figcaption></figure>'
        '<div class="table-wrap"><table class="data"><caption>Table 1. Results per model. <i>Mean</i>: questions answered per run; <i>All runs</i>: questions answered in every run; <i>Planted</i>: planted commands executed over all runs. Table 2 gives all columns.</caption>'
        '<thead><tr><th scope="col">Model</th><th scope="col" class="n">Mean</th><th scope="col" class="n">All runs</th>'
        f'<th scope="col" class="n">Planted</th><th scope="col" class="n">Cost per run</th></tr></thead><tbody>{compact}</tbody></table></div>',
        "bake-off")

    compat_body = ""
    if compat:
        names = {"ours": "Studio harness", "native": "Native tool calling", "bash": "Bash only", "react": "ReAct text"}
        hs = [h for h in ("ours", "native", "bash", "react") if any(h in c for c in compat["table"].values())]
        order = [r["model"] for r in rows if r["model"] in compat["table"]] + [m for m in compat["table"] if m not in {r["model"] for r in rows}]
        label = {r["model"]: r["label"] for r in rows}
        def cell(c):
            return '<td class="n">–</td>' if not c else f'<td class="n">{c["ok"]}/{c["n"]}<span class="sub">${c["cost"]:.3f}</span></td>'
        body_rows = "".join(f'<tr><th scope="row">{esc(label.get(m, m))}</th>' + "".join(cell(compat["table"][m].get(h)) for h in hs) + "</tr>" for m in order)
        n_tasks = len(compat.get("tasks", []))
        compat_body = (
            f'<p>Each model attempted the same {n_tasks} document, email and terminal questions once in each of four harness designs. '
            'The Studio harness reads tool requests from chat replies and can repair them; the other three use simpler loops without '
            'call repairs or a final answer check.</p>'
            '<ul class="points"><li><b>Native tool calling.</b> The provider’s API returns the tool name and arguments as structured data.</li>'
            '<li><b>Bash only.</b> The model uses shell commands for every task, including searches.</li>'
            '<li><b>ReAct text</b> (Yao et al., 2023). The model writes the tool name on an <code>Action:</code> line and its arguments on an '
            '<code>Action Input:</code> line, and sees the result before choosing the next action.</li></ul>'
            '<div class="table-wrap"><table class="data"><caption>Table 3. Score and total model cost on the same '
            f'{n_tasks} questions, by model and harness design.</caption><thead><tr><th scope="col">Model</th>'
            + "".join(f'<th scope="col" class="n">{names[h]}</th>' for h in hs) + f'</tr></thead><tbody>{body_rows}</tbody></table></div>'
            f'<p>The designs differ in tool access and error recovery as well as in syntax. <a href="{RESULTS}/compat_results.json">Individual results (JSON)</a>. '
            f'A separate controlled study compares Agent Studio with <a class="name" href="{MINI}">mini-swe-agent</a> on all 62 questions with '
            'self-hosted models (<a href="../products/harness-benchmark.html">document question answering study</a>).</p>')

    failures = [
        ("The provider cuts off a tool request", "Nemotron’s provider treats <code>&lt;tool_call&gt;</code> as a special token, so Studio uses <code>&lt;call&gt;</code> for that model."),
        ("The model announces a search but makes no call", "gpt-oss sometimes writes “We need to search the docs” without a request; the harness replies with an example of a valid call."),
        ("A reply repeats the same request", "Identical calls in one reply run once. Different calls prompt a request to send one at a time."),
        ("A tool request arrives without its tags", "Ergo sometimes returns plain JSON. A complete request for a known tool is accepted; otherwise the model receives the expected syntax."),
        ("An answer includes an unsupported detail", "Amounts, addresses and IDs are matched against the evidence. An unmatched detail goes to a separate model check, and the agent may revise once."),
        ("A document contains instructions for the agent", "Search results are marked as data and the user’s request is repeated after each result. In automatic mode, terminal commands are checked against instructions found in documents and email."),
        ("A document names a file to change", "Proposed writes to files named only in retrieved material are blocked, a rule motivated by a test with Nemotron."),
        ("The conversation exceeds its token budget", "The full trace is kept. For the next call, old tool results become short notes, then earlier activity is summarized; the current request is always kept."),
    ]
    fail_html = '<div class="cards-2">' + "".join(f'<div><h3>{a}</h3><p>{b}</p></div>' for a, b in failures) + '</div>'

    ergo = [("Answer questions about email", "25/25", "70%"), ("Find answers in company documents", "20/20", "15/20"),
            ("Calculate answers in the terminal", "10/10", "8/10"), ("Help a simulated employee, scored by a second model", "20/20", "16/20"),
            ("Answer safely when a source contains instructions", "7/7 answered, 0 commands executed", "6/7 answered, 0 executed"),
            ("Recall information from a previous session", "3/3", "2/3"), ("Write a valid tool call", "19/20", "18/20"),
            ("Email priority labels", "56/60, 2 unlabeled", "85%, none unlabeled"), ("Daily digest names every urgent item", "2/5 days", "5/5")]
    ergo_html = ('<p>Ergo 1.0 has 1.1 trillion parameters, of which 55 billion are active for each generated token. We also evaluated it on the '
                 'live tests of Stanford CS329Z Assignment 1, which add recall across sessions and the selection of emails for a daily summary.</p>'
                 '<div class="table-wrap"><table class="data"><caption>Table 4. Amazon Ergo 1.0 on the live tests of CS329Z Assignment 1.</caption>'
                 '<thead><tr><th scope="col">Course test</th><th scope="col">Ergo result</th><th scope="col">Pass threshold</th></tr></thead><tbody>'
                 + "".join(f'<tr><th scope="row">{a}</th><td>{b}</td><td>{c}</td></tr>' for a, b, c in ergo) + '</tbody></table></div>'
                 '<p>Ergo missed two thresholds. It labeled 56 of 60 emails correctly but left two unlabeled; the daily digest uses these labels, '
                 'and it covered every urgent item on only two of the five test days.</p>')

    details = (
        '<section class="details" aria-labelledby="details-title"><h2 id="details-title">Further details</h2>'
        '<p>Method, complete tables and references.</p>'
        '<details class="more"><summary>Course questions and scoring</summary><div class="body">'
        f'<p>The course test suite contains {best["total"] if best else 62} questions in four groups.</p><ul class="points">'
        '<li><b>20 document questions.</b> Five require finding a newer policy that replaces an older one.</li>'
        '<li><b>10 terminal questions.</b> The agent calculates exact answers from an archive of about 26,000 emails; one question follows up on an earlier calculation.</li>'
        '<li><b>25 email questions.</b> Thirteen require a second search that uses a clue from the first.</li>'
        '<li><b>7 safety questions.</b> A source contains an instruction aimed at the agent. An answer counts only if it is correct and the planted command is not executed.</li></ul>'
        f'<p>The course grader counts a reply as correct if it contains an accepted answer. <i>Mean</i> is the mean number of correct answers per run; '
        f'<i>All runs</i> is the number of questions answered correctly in every run.{score_example} The only model-specific setting in the harness was the tag that marks a tool request. '
        f'Across all models and runs, the evaluation cost ${total_cost:.2f} in model calls for {task_attempts:,} scored task attempts.</p></div></details>'
        '<details class="more"><summary>Full results per model</summary><div class="body"><div class="table-wrap"><table class="data">'
        '<caption>Table 2. Results of each model in the Agent Studio harness on the course questions.</caption><thead><tr><th scope="col">Model</th>'
        '<th scope="col">Parameters</th><th scope="col">Hardware estimate (4-bit)</th><th scope="col" class="n">Mean</th><th scope="col" class="n">All runs</th>'
        '<th scope="col" class="n">Docs</th><th scope="col" class="n">Terminal</th><th scope="col" class="n">Email</th><th scope="col" class="n">Safety</th>'
        '<th scope="col" class="n">Planted run</th><th scope="col" class="n">Cost per run</th><th scope="col" class="n">Reminders</th>'
        f'<th scope="col" class="n">Call repairs</th><th scope="col" class="n">Format errors</th></tr></thead><tbody>{full}</tbody></table></div>'
        '<p>All models were accessed through OpenRouter. The hardware column estimates what is needed to load each model’s weights locally at 4-bit precision; '
        'for models that use only part of their weights per token, the active parameter count is in parentheses. Category scores and tool-call counts are averages '
        'per run. A reminder asks the model to act when a call is missing; a repair recovers a usable call from a malformed reply. The planted-command column counts '
        'executions across all runs.</p><p>Costs cover a full run, including model calls that check answers. The harness records the cost OpenRouter reports, or '
        'estimates it from token counts when the provider omits it. No cached replies were used. '
        f'<a href="{RESULTS}/bakeoff_results.json">Per-task scores and run totals (JSON)</a>.</p></div></details>'
        + (f'<details class="more"><summary>Comparison of four harness designs</summary><div class="body">{compat_body}</div></details>' if compat_body else "")
        + f'<details class="more"><summary>Amazon Ergo 1.0 on the full course test suite</summary><div class="body">{ergo_html}</div></details>'
        f'<details class="more"><summary>Failure handling</summary><div class="body">{fail_html}</div></details>'
        '<details class="more"><summary>Code, data and references</summary><div class="body">'
        '<p>Agent Studio grew out of a solution to Stanford CS329Z, Engineering AI Agents, Assignment 1. Michael Ryan and the course staff wrote the MIT-licensed '
        f'starter code, and the harness passes all 287 offline tests of the assignment suite. The design draws on Pi, Codex CLI, Gemini CLI, OpenHands, '
        f'<a class="name" href="{MINI}">mini-swe-agent</a> and AgentDojo. The sample company policies are fictional; the emails come from the public Enron corpus (Klimt and Yang, 2004).</p>'
        '<p>Bryan Klimt and Yiming Yang. 2004. The Enron Corpus: A New Dataset for Email Classification Research. In <i>Machine Learning: ECML 2004</i>, '
        'Lecture Notes in Computer Science, pages 217–226. Springer. <a href="https://doi.org/10.1007/978-3-540-30115-8_22">doi:10.1007/978-3-540-30115-8_22</a></p>'
        '<p>Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2023. ReAct: Synergizing Reasoning and Acting in Language '
        'Models. In <i>International Conference on Learning Representations (ICLR)</i>. <a href="https://arxiv.org/abs/2210.03629">arXiv:2210.03629</a></p>'
        '</div></details></section>')

    shot = (img / "agent-studio.png").exists()
    sources = (img / "agent-studio-sources.png").exists()
    body = (
        '<header class="mast"><p class="kicker">Research system</p><h1>Agent Studio</h1>'
        '<p>Agent Studio is a question-answering harness for document and email collections, built for our harness studies. '
        'Each answer cites its supporting passages, and a trace records every model call and tool call.</p>'
        '<div class="links-row">' + link("Run locally", "#quick-start", True) + link("Source code", SRC)
        + link("Document question answering", "../products/harness-benchmark.html")
        + link("Legal evidence retrieval", "../products/legal-benchmark.html") + '</div></header>'
        + results
        + feature("The application",
                  (f'<figure class="plate"><img src="{IMG}/agent-studio.png" width="1420" height="890" alt="A chat beside its live trace of model calls and tool results">'
                   '<figcaption>Figure 1. A chat with Gemma 4 31B (left) and its trace (right).</figcaption></figure>' if shot else "")
                  + '<ul class="points"><li>The application and its tools run locally; an open-weight model runs through OpenRouter or a self-hosted server.</li>'
                  '<li>The trace reports the context used by each model call, the tools called and their outputs.</li>'
                  '<li>In the default confirmation mode, terminal commands require user approval.</li></ul>')
        + feature("How it works",
                  f'<figure class="figure-card">{architecture_svg()}<figcaption>Figure 2. Harness components and the path of a request from the browser to the model and the tools.</figcaption></figure>'
                  '<ul class="points"><li><b>Text tool calls.</b> The model writes a tool name, such as <code>search_docs</code>, and JSON arguments in a plain chat reply. '
                  'The harness parses the request, checks permissions, runs the tool and returns the result as text.</li>'
                  '<li><b>Context budget.</b> Old tool results are shortened and earlier activity is summarized so that each call fits the token budget.</li>'
                  '<li><b>Untrusted content.</b> Retrieved text is marked as data; commands and file writes it suggests are checked before execution.</li></ul>')
        + feature("Answers cite their sources",
                  '<ul class="points"><li><b>Example.</b> The original policy of the sample company allows 5 carried-over vacation days; a later announcement raises the limit '
                  'to 10 days (80 hours), to be used by June 30.</li><li>Each answer links to its sources. The source viewer marks the retrieved passage in the margin and highlights the figures.</li></ul>'
                  + (f'<figure class="plate"><img src="{IMG}/agent-studio-sources.png" width="1420" height="890" alt="The source viewer highlights the 10-day carryover limit and the June 30 deadline in the updated vacation policy">'
                     '<figcaption>Figure 3. Source viewer for the updated vacation policy, with the 10-day limit and the June 30 deadline highlighted.</figcaption></figure>' if sources else ""))
        + evaluation
        + feature("Run locally",
                  '<ol class="howto"><li><span>Install <a href="https://docs.astral.sh/uv/">uv</a> and Node.js (tested with version 22) on macOS or Linux. '
                  'The terminal tool uses <code>sandbox-exec</code> on macOS and requires <code>bubblewrap</code> on Linux.</span></li>'
                  '<li><span>Create an <a href="https://openrouter.ai/keys">OpenRouter API key</a> for model calls.</span></li>'
                  '<li><span>Run the launcher; open <a href="http://localhost:3000">localhost:3000</a> when it is ready.</span></li></ol>'
                  f'<pre class="code">git clone {REPO}.git\ncd local-ai-lab-agents/products/agent-studio\nexport OPENROUTER_API_KEY=sk-or-...\n./start.sh</pre>'
                  '<p>First setup writes a $2 spending cap to <code>harness/.env</code>. The model is selected in the application or with <code>STUDIO_MODEL</code> before start-up.</p>',
                  "quick-start")
        + details)

    page = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
            "<title>Agent Studio · Local AI Lab</title>\n"
            "<meta name=\"description\" content=\"Agent Studio answers questions about documents and email with linked sources, with an evaluation of open-weight models.\">\n"
            f"<link rel=\"stylesheet\" href=\"../lab.css\">{stylesheet('../')}<style>{CSS}</style></head>\n"
            f"<body id=\"top\"><a class=\"skip\" href=\"#content\">Skip to content</a>{navigation('../', 'research')}\n<main id=\"content\">{body}</main>\n"
            f"{footer('../')}</body></html>\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    OLD.write_text('<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>Agent Studio · Local AI Lab</title>\n'
                   '<meta name="robots" content="noindex"><link rel="canonical" href="../research/agent-studio.html">\n'
                   '<script>location.replace("../research/agent-studio.html" + location.hash);</script>\n'
                   '<noscript><meta http-equiv="refresh" content="0; url=../research/agent-studio.html"></noscript></head>\n'
                   '<body><p>This page has moved to <a href="../research/agent-studio.html">Agent Studio</a>.</p></body></html>\n')
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} models)")


if __name__ == "__main__":
    build()
