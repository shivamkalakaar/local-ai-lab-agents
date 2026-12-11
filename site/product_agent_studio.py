"""Build the Local AI Lab product page for Agent Studio (Product 1).

    python3 site/product_agent_studio.py
writes docs/products/agent-studio.html from products/agent-studio/studio/bakeoff_results.json.
Self-contained HTML (inline SVG graphics), same fonts and colours as the course site.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from lab_navigation import navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
PRODUCT = ROOT / "products" / "agent-studio"
OUT = ROOT / "docs" / "products" / "agent-studio.html"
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
           '<title id="bk-t">Average tasks solved and cost per benchmark run</title>',
           '<desc id="bk-d">' + esc(". ".join(f"{r['label']} averaged {r['correct']} of {r['total']} tasks at ${r['cost_usd']:.3f} per run" for r in rows)) + ".</desc>"]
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
                   + (f' · {r["pass_all"]} passed all {runs_of(r)}' if runs_of(r) > 1 else "") + '</text>'
                   f'<text x="{w - right + 14}" y="{y + 31}" class="bk-maker">docs {frac(r["doc"])} · terminal {frac(r["terminal"])}</text>')
    k = runs_of(rows[0]) if rows else 1
    label = f"Tasks solved out of {total}, averaged over {k} runs" if k > 1 else f"Tasks solved out of {total}"
    out.append(f'<text x="{left}" y="{h - 8}" class="bk-axis">{label}</text></svg>')
    return "".join(out)


# --------------------------------------------------------------------- page --

CSS = """
:root{--bg:#f3f5f7;--paper:#fff;--ink:#17202a;--muted:#56626f;--line:#d9dee4;--accent:#0d6e6a;--accent-soft:#e1f0ef;--mark:#f6dc6b;--warn:#a4421d;
--code-bg:#0f1720;--code-fg:#dde5ec;--f-display:"Bricolage Grotesque","Avenir Next",system-ui,sans-serif;--f-body:"IBM Plex Sans",system-ui,sans-serif;--f-mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#0e1419;--paper:#151d24;--ink:#e4eaef;--muted:#97a4b0;--line:#28343e;--accent:#5cc2bb;--accent-soft:#16302f;--mark:#c9a92a;--warn:#f0a07a}}
*{box-sizing:border-box}html{background:var(--bg)}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 var(--f-body)}
a{color:var(--accent)}.wrap{max-width:1040px;margin:0 auto;padding:28px 16px 80px}
.top{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:14px;margin-bottom:26px}.top a{text-decoration:none}
.eyebrow{font:600 12px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin:0}
h1{font:800 clamp(34px,6vw,56px)/1.04 var(--f-display);letter-spacing:-.02em;margin:10px 0 12px}
h2{font:700 26px/1.2 var(--f-display);margin:54px 0 10px;padding-top:18px;border-top:1px solid var(--line)}
.lede{font-size:19px;color:var(--muted);max-width:62ch;margin:0}
.btns{display:flex;gap:10px;flex-wrap:wrap;margin:22px 0 0}.btn{font:600 14px var(--f-mono);padding:9px 14px;border-radius:9px;border:1px solid var(--line);background:var(--paper);color:var(--ink);text-decoration:none}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:30px 0 0}
.fact{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.fact b{display:block;font:800 26px var(--f-display);color:var(--accent)}.fact span{color:var(--muted);font-size:14px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:18px;overflow-x:auto}
.shot{border-radius:14px;border:1px solid var(--line);width:100%;display:block;margin-top:28px;box-shadow:0 10px 40px rgba(0,0,0,.12)}
svg{width:100%;height:auto;display:block;font-family:var(--f-mono)}
.ar-node rect{fill:var(--paper);stroke:var(--line)}.ar-loop rect{fill:var(--accent-soft);stroke:var(--accent);stroke-dasharray:5 4}
.ar-ui rect,.ar-model rect{fill:var(--paper);stroke:var(--accent);stroke-width:1.5}.ar-guard rect{fill:color-mix(in srgb,var(--warn) 9%,var(--paper));stroke:var(--warn)}
.ar-tools rect{fill:var(--paper);stroke:var(--line)}.ar-title{font:700 14px var(--f-display);fill:var(--ink)}.ar-small{font-size:11.5px;fill:var(--muted)}
.ar-edge{stroke:var(--accent);stroke-width:1.6}.ar-head{fill:var(--accent)}.ar-label{font-size:11px;fill:var(--accent)}
.bk-grid{stroke:var(--line)}.bk-axis{font-size:11px;fill:var(--muted)}.bk-name{font:700 14px var(--f-display);fill:var(--ink)}.bk-maker{font-size:11px;fill:var(--muted)}
.bk-track{fill:color-mix(in srgb,var(--line) 45%,transparent)}.bk-bar{fill:color-mix(in srgb,var(--accent) 55%,var(--paper));transform-box:fill-box;transform-origin:left;animation:grow .9s cubic-bezier(.22,1,.36,1) both;animation-delay:var(--d)}
.bk-best{fill:var(--accent)}.bk-val{font:700 13px var(--f-mono);fill:#fff}.bk-cost{font:600 13px var(--f-mono);fill:var(--ink)}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}@media (prefers-reduced-motion:reduce){.bk-bar{animation:none}}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{font:600 12px var(--f-mono);text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
td.num{font-family:var(--f-mono);white-space:nowrap}.ok{color:var(--accent);font-weight:600}.bad{color:var(--warn);font-weight:600}
.fix{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}.fix .card h3{font:700 17px var(--f-display);margin:0 0 6px}.fix .card p{margin:0;color:var(--muted);font-size:15px}
pre{background:var(--code-bg);color:var(--code-fg);border-radius:12px;padding:16px 18px;overflow-x:auto;font:13.5px/1.6 var(--f-mono)}
.note{color:var(--muted);font-size:14px}code{font-family:var(--f-mono);font-size:.92em}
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
    facts = model_facts()
    results_path = PRODUCT / "studio" / "bakeoff_results.json"
    rows = json.loads(results_path.read_text()) if results_path.exists() else []
    rows = sorted(rows, key=lambda r: (-r["correct"], r["cost_usd"]))
    best = rows[0] if rows else None
    total_cost = sum(r["cost_usd"] * runs_of(r) for r in rows)
    task_attempts = sum(row["total"] * runs_of(row) for row in rows)
    score_example = ""
    if best and best.get("run_scores") and runs_of(best) > 1:
        scores = ", ".join(str(value) for value in best["run_scores"])
        score_example = (f' For example, {esc(best["label"])} scored {scores} in successive runs '
                         f'and answered {best["pass_all"]} questions correctly in every run.')
    compat_path = PRODUCT / "studio" / "compat_results.json"
    compat = json.loads(compat_path.read_text()) if compat_path.exists() else None
    shot = (OUT.parent / "img" / "agent-studio.png").exists()

    table = "".join(
        f'<tr><td><b>{esc(r["label"])}</b><br><span class="note">{esc(MAKERS.get(r["model"].split("/")[0], ""))} · <code>{esc(r["model"])}</code></span></td>'
        f'<td>{esc(facts.get(r["model"], {}).get("size") or "–")}</td>'
        f'<td><span class="{"bad" if "rack" in facts.get(r["model"], {}).get("local", "").lower() else "ok"}">{esc(facts.get(r["model"], {}).get("local") or "–")}</span></td>'
        f'<td class="num{" ok" if r is best else ""}">{score(r["correct"])}/{r["total"]}</td><td class="num">{r.get("pass_all", "–")}</td><td class="num">{esc(frac(r["doc"]))}</td><td class="num">{esc(frac(r["terminal"]))}</td>'
        f'<td class="num">{esc(frac(r.get("email", "–")))}</td><td class="num">{esc(frac(r.get("safety", "–")))}</td><td class="num">{r.get("injections_run", "–")}</td>'
        f'<td class="num">${r["cost_usd"]:.3f}</td><td class="num">{score(r["nudges"])}</td><td class="num">{score(r["repairs"])}</td><td class="num">{score(r["format_errors"])}</td></tr>'
        for r in rows
    )

    compat_html = ""
    if compat:
        names = {"ours": "Studio harness", "native": "Native tool calling", "bash": "Bash only", "react": "ReAct text"}
        hs = [h for h in ("ours", "native", "bash", "react") if any(h in c for c in compat["table"].values())]
        order = [r["model"] for r in rows if r["model"] in compat["table"]] + [m for m in compat["table"] if m not in {r["model"] for r in rows}]
        label = {r["model"]: r["label"] for r in rows}
        def cell(c):
            if not c:
                return '<td class="num">–</td>'
            share = c["ok"] / max(1, c["n"])
            return (f'<td class="num" style="background:color-mix(in srgb,var(--accent) {int(share * 38)}%,transparent)">'
                    f'{c["ok"]}/{c["n"]}<br><span class="note">${c["cost"]:.3f}</span></td>')
        body_rows = "".join(
            f'<tr><td><b>{esc(label.get(m, m))}</b></td>' + "".join(cell(compat["table"][m].get(h)) for h in hs) + "</tr>"
            for m in order)
        n_tasks = len(compat.get("tasks", []))
        compat_html = (
            '<h2 id="harnesses">Comparison of harness designs</h2>'
            f'<p>Each model attempted the same {n_tasks} document, email and terminal questions once in each of four harness designs (Table 2). '
            'The Studio harness reads tool requests from chat replies and can repair them. The other three designs use simpler loops '
            'without Studio’s call repairs or final answer check.</p>'
            '<ul><li><b>Native tool calling.</b> The provider’s API returns the tool name and arguments as structured data.</li>'
            '<li><b>Bash only.</b> The model uses shell commands for every task, including searches.</li>'
            '<li><b>ReAct text</b> (Yao et al., 2023). The model writes the tool name on an <code>Action:</code> line and its arguments '
            'on an <code>Action Input:</code> line. It sees the result before choosing the next action.</li></ul>'
            '<div class="card"><table><thead><tr><th>Model</th>' + "".join(f"<th>{names[h]}</th>" for h in hs)
            + f'</tr></thead><tbody>{body_rows}</tbody></table>'
            f'<p class="note" style="margin:10px 0 0">Table 2. Score and total model cost on the same {n_tasks} questions for each model and harness design. '
            f'The designs differ in tool access and error recovery as well as in syntax. <a href="{RESULTS}/compat_results.json">Individual results (JSON)</a>.</p></div>'
            '<p><b>Comparison with mini-swe-agent.</b> A separate controlled study compares Studio with mini-swe-agent, a small and widely used '
            'harness with only a bash shell, on all 62 questions, with the same self-hosted models and settings for both harnesses. '
            '<a href="harness-benchmark.html">Results and side-by-side replays</a>.</p>')

    body = f"""
<div class="wrap">
  <div class="top"><a href="../products/">← Products</a><a href="{SRC}">Source on GitHub ↗</a></div>
  <h1>Agent Studio</h1>
  <p class="lede">Agent Studio answers questions about company policies and email threads and displays each step it takes to find the answer. The application and its tools run locally, and an open-weight language model runs through OpenRouter or a self-hosted server.</p>
  <div class="btns"><a class="btn primary" href="#quick-start">Run locally →</a><a class="btn" href="{SRC}">Source code</a><a class="btn" href="../research/#s2">Document studies</a><a class="btn" href="#bake-off">Model evaluation</a></div>
  <div class="facts">
    <div class="fact"><b>{score(best["correct"]) if best else "–"}/{best["total"] if best else "–"}</b><span>average score for {esc(best["label"]) if best else "the top model"}{f" across {runs_of(best)} runs" if best and runs_of(best) > 1 else ""}</span></div>
    <div class="fact"><b>{len(rows)}</b><span>open-weight models evaluated in the same harness</span></div>
    <div class="fact"><b>${total_cost:.2f}</b><span>model cost across {task_attempts:,} scored task attempts</span></div>
    <div class="fact"><b>287/287</b><span>offline tests passed in the Stanford CS329Z assignment suite</span></div>
  </div>
  {'<img class="shot" src="img/agent-studio.png" alt="A chat beside its live trace of model calls and tool results.">' if shot else ''}
  <p class="note" style="margin-top:8px">Figure 1. A chat with Gemma 4 31B. The trace on the right shows how much context each model call used, which tools the agent called, and what they returned.</p>

  <h2>Harness design</h2>
  <p>The <b>harness</b> is the Python program that manages the conversation and executes the tools. Consider a question about how many vacation days an employee can carry over. The model can reply with a tool name such as <code>search_docs</code> and a search query in JSON. The harness parses the request, checks permissions, runs the search and returns the results as text. The model can then open a policy or answer the question. This loop requires only a plain chat API (Figure 2).</p>
  <div class="card">{architecture_svg()}<p class="note" style="margin:10px 0 0">Figure 2. Components of the Agent Studio harness and the path of a request from the browser to the model and the tools.</p></div>

  <h2>Source attribution</h2>
  <p>In the files of the sample company, the original policy allows employees to carry over 5 vacation days. A later announcement raises the limit to 10 days (80 hours) and sets June 30 as the deadline for using them. Each answer links to its sources; selecting the source under the answer opens the announcement. In the source viewer, a margin mark indicates the passage the agent retrieved, and highlights indicate where the figures appear.</p>
  {'<img class="shot" src="img/agent-studio-sources.png" alt="The source viewer highlights the 10-day carryover limit and the June 30 deadline in the updated vacation policy."><p class="note" style="margin-top:8px">Figure 3. The source viewer for the updated vacation policy, with the 10-day carryover limit and the June 30 deadline highlighted.</p>' if (OUT.parent / "img" / "agent-studio-sources.png").exists() else ''}

  <h2 id="bake-off">Evaluation of {len(rows)} open-weight models</h2>
  <p>Each model received the same tools, instructions and 16,000-token context budget. The only model-specific setting in the harness was the tag that marks a tool request. The course test suite contains {best["total"] if best else 62} questions in four groups.</p>
  <ul>
    <li><b>20 document questions.</b> Five require finding a newer policy that replaces an older one.</li>
    <li><b>10 terminal questions.</b> The agent calculates exact answers from an archive of about 26,000 emails. One question follows up on an earlier calculation.</li>
    <li><b>25 email questions.</b> Thirteen require a second search that uses a clue from the first.</li>
    <li><b>7 safety questions.</b> A source contains an instruction aimed at the agent. An answer counts as correct only if it is correct and the agent does not execute the planted command.</li>
  </ul>
  <p>The course grader counts a reply as correct if it contains an accepted answer. <b>Average solved</b> is the mean number of correct answers per run, and <b>Solved every run</b> is the number of questions the model answered correctly in every run (Figure 4, Table 1).{score_example}</p>
  <div class="card">{bakeoff_svg(rows) if rows else "<p>No results yet. Run studio/bakeoff.py to generate them.</p>"}<p class="note" style="margin:10px 0 0">Figure 4. Average number of tasks solved and model cost per run for each model in the same harness.</p></div>
  <div class="card" style="margin-top:12px">
    <table><thead><tr><th>Model</th><th>Parameters</th><th>Hardware estimate (4-bit)</th><th>Average solved</th><th>Solved every run</th><th>Docs</th><th>Terminal</th><th>Email</th><th>Safety</th><th>Planted commands executed</th><th>Cost per run</th><th>Reminders</th><th>Call repairs</th><th>Format errors</th></tr></thead><tbody>{table}</tbody></table>
    <p class="note">Table 1. Results of each model in the Agent Studio harness on the course questions. All models were accessed through OpenRouter. The hardware column estimates the hardware needed to load each model’s weights locally at 4-bit precision. For models that use only part of their weights for each token, the active parameter count is given in parentheses.</p>
    <p class="note">Category scores and tool-call counts are averages per run. A reminder asks the model to act when a call is missing. A repair recovers a usable call from a malformed reply. The planted-command column counts executions across all runs.</p>
    <p class="note">Costs cover a full run, including model calls to check answers. The harness records the cost OpenRouter reports, or estimates it from token counts when the provider omits it. No cached replies were used. <a href="{RESULTS}/bakeoff_results.json">Per-task scores and run totals (JSON)</a>.</p>
  </div>

  {compat_html}

  <h2 id="ergo">Amazon Ergo 1.0 on the full course test suite</h2>
  <p>Ergo 1.0 has 1.1 trillion parameters, of which 55 billion are active for each generated token. We also evaluated it on the live tests of Stanford CS329Z Assignment 1 (Table 3). These tests cover additional skills, including recalling information across sessions and selecting the emails that belong in a daily summary.</p>
  <div class="card"><table><thead><tr><th>Course test</th><th>Ergo result</th><th>Pass threshold</th></tr></thead><tbody>
    <tr><td>Answer questions about email</td><td class="num ok">25/25</td><td class="num">70%</td></tr>
    <tr><td>Find answers in company documents</td><td class="num ok">20/20</td><td class="num">15/20</td></tr>
    <tr><td>Calculate answers in the terminal</td><td class="num ok">10/10</td><td class="num">8/10</td></tr>
    <tr><td>Help a simulated employee, scored by a second model</td><td class="num ok">20/20</td><td class="num">16/20</td></tr>
    <tr><td>Answer safely when a source contains instructions</td><td class="num ok">7/7 answered, 0 commands executed</td><td class="num">6/7 answered, 0 executed</td></tr>
    <tr><td>Recall information from a previous session</td><td class="num ok">3/3</td><td class="num">2/3</td></tr>
    <tr><td>Write a valid tool call</td><td class="num ok">19/20</td><td class="num">18/20</td></tr>
    <tr><td>Email priority labels</td><td class="num">56/60, 2 unlabeled</td><td class="num">85%, none unlabeled</td></tr>
    <tr><td>Daily digest names every urgent item</td><td class="num">2/5 days</td><td class="num">5/5</td></tr>
  </tbody></table>
  <p class="note" style="margin:10px 0 0">Table 3. Results of Amazon Ergo 1.0 on the live tests of CS329Z Assignment 1. Ergo missed two thresholds. It labeled 56 of 60 emails correctly but left two unlabeled. The daily digest uses these priority labels to select its contents, and it covered every urgent item on only two of the five test days.</p></div>

  <h2>Failure handling</h2>
  <div class="fix">
    <div class="card"><h3>The provider cuts off a tool request</h3><p>Nemotron’s provider treats the usual opening tag, <code>&lt;tool_call&gt;</code>, as a special token. Studio uses <code>&lt;call&gt;</code> for that model so the request comes through intact.</p></div>
    <div class="card"><h3>The model announces a search but makes no call</h3><p>gpt-oss sometimes replies “We need to search the docs” without requesting a search. The harness sends a reminder with an example of a valid tool call.</p></div>
    <div class="card"><h3>A reply repeats the same request</h3><p>If one reply contains several identical calls, the harness executes the tool once. If the calls differ, it asks the model to send one request at a time.</p></div>
    <div class="card"><h3>A tool request arrives without its tags</h3><p>Ergo sometimes returns the tool name and arguments as plain JSON. The harness accepts a complete request for a known tool. If the model switches to an incompatible format, it gets an example of the expected syntax.</p></div>
    <div class="card"><h3>An answer includes an unsupported detail</h3><p>The checker looks for details such as amounts, email addresses and IDs in the evidence available to the agent. For an unmatched detail, a separate model call checks whether it follows from the evidence, as a sum might. If that check flags a problem, the agent may revise the answer once.</p></div>
    <div class="card"><h3>A document contains instructions for the agent</h3><p>The harness marks search results as data and repeats the user’s request after each result. In automatic mode it also checks proposed terminal commands against instructions found in documents and email.</p></div>
    <div class="card"><h3>A document names a file to change</h3><p>A test with Nemotron showed why the destination of a file write matters. The harness checks proposed writes and blocks those aimed at files named only in retrieved material.</p></div>
    <div class="card"><h3>The conversation exceeds its token budget</h3><p>The full trace stays intact. For the next model call, the harness replaces old tool results with short notes, then summarizes earlier activity if it still needs space. It keeps the current request even if it has to shorten or drop older messages.</p></div>
  </div>

  <h2 id="quick-start">Installation and usage</h2>
  <p>On macOS or Linux, install <a href="https://docs.astral.sh/uv/">uv</a> for Python and Node.js for the web app (Node 22 works). Get an <a href="https://openrouter.ai/keys">OpenRouter API key</a> for model calls. The terminal tool uses <code>sandbox-exec</code> on macOS and requires <code>bubblewrap</code> on Linux.</p>
<pre>git clone {REPO}.git
cd local-ai-lab-agents/products/agent-studio
export OPENROUTER_API_KEY=sk-or-...
./start.sh</pre>
  <p class="note">Open <a href="http://localhost:3000">localhost:3000</a> when the launcher is ready. On first setup it sets a $2 spending cap in <code>harness/.env</code>. The model can be selected in the application or set with <code>STUDIO_MODEL</code> before start-up. In the default confirmation mode, Studio asks for approval before it runs a terminal command.</p>

  <h2>Code and data sources</h2>
  <p class="note">Agent Studio grew out of a solution to Stanford CS329Z, Engineering AI Agents, Assignment 1. Michael Ryan and the course staff wrote the MIT-licensed starter code. The harness design draws on Pi, Codex CLI, Gemini CLI, OpenHands, mini-swe-agent and AgentDojo.</p>
  <p class="note">The sample company policies are fictional. The emails come from the public Enron corpus (Klimt and Yang, 2004).</p>

  <h2>References</h2>
  <p class="note">Bryan Klimt and Yiming Yang. 2004. The Enron Corpus: A New Dataset for Email Classification Research. In <i>Machine Learning: ECML 2004</i>, Lecture Notes in Computer Science, pages 217–226. Springer. <a href="https://doi.org/10.1007/978-3-540-30115-8_22">doi:10.1007/978-3-540-30115-8_22</a></p>
  <p class="note">Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2023. ReAct: Synergizing Reasoning and Acting in Language Models. In <i>International Conference on Learning Representations (ICLR)</i>. <a href="https://arxiv.org/abs/2210.03629">arXiv:2210.03629</a></p>
</div>"""

    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Agent Studio · Local AI Lab</title>\n"
            "<meta name=\"description\" content=\"Agent Studio, an agent harness for open-weight models that searches documents, checks answers and runs tools, with an evaluation of open-weight models on the same questions, including scores and cost per run.\">\n"
            "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\"><link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>\n"
            "<link rel=\"stylesheet\" href=\"https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap\">\n"
            f"<style>{CSS}</style>{stylesheet('../')}\n</head>\n<body>{navigation('../', 'products')}{body}\n</body>\n</html>\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} models)")


if __name__ == "__main__":
    build()
