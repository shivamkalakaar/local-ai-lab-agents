"""Build the Local AI Lab home page (docs/index.html).

    python3 site/lab_home.py

The page is organized like a research-group site: research statement, principal findings, research questions,
systems, studies, methodology, reports, teaching, people and acknowledgments. Every number on the page is taken from a
published report, from products/agent-studio/studio/bakeoff_results.json, or (for the preliminary Polyglot study) from
the reviewed full run. site/multipage.py calls build() at the end of its run.
Same palette and fonts as local-ai.stanford.edu.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "index.html"
REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"

TEAM = [
    ("Anvita Gupta", "PhD Student, Computer Science", "img/team/anvita-gupta.jpg", "https://www.linkedin.com/in/avgupta/"),
    ("Shivam Kalkar", "MBA Student, Graduate School of Business", "img/team/shivam-kalkar.jpg", "https://www.linkedin.com/in/shivamkalkar/"),
    ("Swetha Srinivasan", "MBA Student, Graduate School of Business", "img/team/swetha_headshot.jpeg", "https://www.linkedin.com/in/swetha-srinivasan-b92353154/"),
]

RAG = "products/harness-benchmark.html"
LEGAL = "products/legal-benchmark.html"
SURVEY = "research/harness.html"
PLAYBOOK = "research/playbook.html"
POLYGLOT = f"{REPO}/blob/main/products/local-coder/bench/README.md"
CODER_CODE = f"{REPO}/tree/main/products/local-coder"
STUDIO_CODE = f"{REPO}/tree/main/products/agent-studio"

RESEARCH_QUESTIONS = [
    ("RQ1", "Harness effect", "With the model and the tasks fixed, how large is the difference in accuracy between harnesses?"),
    ("RQ2", "Interaction with the model", "Does a harness that improves accuracy with one model also improve it with other models?"),
    ("RQ3", "Transfer across tasks", "Does a harness design that performs best on one task type also perform best on another?"),
    ("RQ4", "Revision", "Do harness changes motivated by failure analysis improve accuracy on tasks that were not used to develop them?"),
]

METHODS = [
    ("Controlled comparisons", "Compared harnesses use the same model weights, inference server build, decoding settings and limits. Self-hosted weights are verified against their published SHA-256 checksums."),
    ("Uncertainty", "Differences are reported as paired estimates with bootstrap 95% confidence intervals. We describe a difference as an effect only when its interval excludes zero."),
    ("Released artifacts", "Each report links to its code, task list, per-question results and replays of selected sessions."),
    ("Held-out confirmation", "A harness change counts as an improvement only if it improves results on tasks that were not used to develop it."),
]

REPORTS = [
    ("A Controlled Comparison of Agent Harnesses on Retrieval-Augmented Question Answering with Self-Hosted Open-Weight Models", RAG, "S2"),
    ("Effect of the Agent Harness on Legal Evidence Retrieval with Open-Weight Models", LEGAL, "S3"),
    ("Design choices in open-source agent harnesses", SURVEY, "S1"),
    ("Aider Polyglot evaluation of three coding-agent harnesses: protocol", POLYGLOT, "S4"),
    ("12 rules for building agents", PLAYBOOK, ""),
]

CSS = """
:root{--cardinal:#8c1515;--cardinal-dark:#6f0f0f;--ink:#16161a;--ink-2:#3a3a42;--muted:#6b6b76;--line:#e6e4df;--paper:#fff;--paper-2:#faf9f6;--sand:#f0ede4;--amber:#8a5a00;
--serif:"Alegreya",Georgia,serif;--sans:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;
--shadow:0 1px 2px rgba(22,22,26,.04),0 8px 30px rgba(22,22,26,.06);--ease:cubic-bezier(.22,.61,.36,1);--nav-bg:rgba(250,249,246,.85)}
@media (prefers-color-scheme:dark){:root{--cardinal:#e8837b;--cardinal-dark:#f3a59f;--ink:#ecebe6;--ink-2:#c3c1ba;--muted:#94928c;--line:#2c2b30;--paper:#1c1c20;--paper-2:#141417;--sand:#28272c;--amber:#e3b341;--nav-bg:rgba(20,20,23,.85)}}
*{box-sizing:border-box}html{scroll-behavior:smooth;background:var(--paper-2)}body{margin:0;background:var(--paper-2);color:var(--ink);font:16px/1.65 var(--sans);-webkit-font-smoothing:antialiased}
a{color:var(--cardinal)}img{max-width:100%;display:block}
.w{max-width:1140px;margin:0 auto;padding:0 16px}
nav.top{position:sticky;top:0;z-index:10;background:var(--nav-bg);backdrop-filter:saturate(1.4) blur(10px);border-bottom:1px solid var(--line)}
nav.top .w{display:flex;align-items:center;gap:18px;height:58px}
.brand{font:700 20px var(--serif);color:var(--ink);text-decoration:none;margin-right:auto}
.links{display:flex;gap:16px;font-size:14px;overflow-x:auto;scrollbar-width:none}.links a{color:var(--ink-2);text-decoration:none;white-space:nowrap}.links a:hover{color:var(--cardinal)}
.hero{padding:68px 0 52px;background-image:radial-gradient(var(--line) 1px,transparent 1px);background-size:22px 22px}
.eyebrow{font:600 12px var(--sans);letter-spacing:.14em;text-transform:uppercase;color:var(--cardinal);margin:0}
h1{font:700 clamp(40px,7vw,72px)/1.02 var(--serif);letter-spacing:-.01em;margin:12px 0 22px}
.lede{font-size:18px;color:var(--ink-2);max-width:72ch;margin:0 0 14px}
.lede b{color:var(--ink);font-weight:600}
.btns{display:flex;gap:10px;flex-wrap:wrap;margin-top:24px}
.btn{display:inline-block;padding:10px 16px;border-radius:10px;border:1px solid var(--line);background:var(--paper);color:var(--ink);text-decoration:none;font-weight:500;font-size:15px;transition:box-shadow .2s var(--ease)}
.btn:hover{box-shadow:var(--shadow)}.btn.p{background:var(--cardinal);border-color:var(--cardinal);color:#fff}
@media (prefers-color-scheme:dark){.btn.p{color:#16161a}}
section{padding:60px 0;border-top:1px solid var(--line)}
h2{font:700 clamp(28px,4vw,38px)/1.1 var(--serif);margin:6px 0 10px}
.sub{color:var(--ink-2);max-width:78ch;margin:0 0 26px}
.grid{display:grid;gap:16px}.g2x2{grid-template-columns:repeat(2,minmax(0,1fr))}@media (max-width:700px){.g2x2{grid-template-columns:1fr}}.g2{grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr))}.g3{grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))}
.card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:20px;box-shadow:var(--shadow)}
a.card{display:block;color:inherit;text-decoration:none;transition:box-shadow .25s var(--ease)}a.card:hover{box-shadow:0 4px 12px rgba(22,22,26,.06),0 24px 60px rgba(22,22,26,.1)}
.card h3{font:700 21px/1.25 var(--serif);margin:0 0 6px}.card p{margin:0;color:var(--ink-2);font-size:15px}
.pill{display:inline-block;font:600 11px var(--sans);letter-spacing:.06em;text-transform:uppercase;padding:3px 8px;border-radius:999px;background:var(--sand);color:var(--ink-2)}
.pill.done{background:color-mix(in srgb,var(--cardinal) 14%,transparent);color:var(--cardinal)}
.pill.pre{background:color-mix(in srgb,var(--amber) 16%,transparent);color:var(--amber)}
.pill.rq{background:transparent;border:1px solid var(--line);color:var(--muted)}
.find{display:flex;flex-direction:column;gap:8px}
.find .k{font:600 12px var(--mono);color:var(--cardinal);letter-spacing:.04em}
.find .big{font:700 30px/1.1 var(--serif);color:var(--ink)}
.find a{font-size:14px}
.ev{margin:4px 0 0;padding-left:18px;color:var(--ink-2);font-size:15px}.ev li{margin:0 0 10px}.ev b{color:var(--ink);font-weight:600}
.rqs{list-style:none;padding:0;margin:0;display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr))}
.rqs li{border-left:3px solid var(--cardinal);padding:4px 0 4px 14px}
.rqs b{display:block;font:700 18px var(--serif)}.rqs .id{font:600 12px var(--mono);color:var(--cardinal)}.rqs p{margin:4px 0 0;color:var(--ink-2);font-size:15px}
.sys{display:grid;grid-template-columns:1fr 1.05fr;padding:0;overflow:hidden;margin-bottom:18px}
.sys .txt{padding:26px}.sys .shot{background:var(--sand);display:flex;flex-direction:column;justify-content:center;gap:10px;padding:22px}.sys .shot img{width:100%;border-radius:8px;border:1px solid var(--line);box-shadow:var(--shadow)}
.sys h3{font-size:28px;margin:8px 0 8px}
.sys ul{margin:10px 0 14px;padding-left:18px;color:var(--ink-2);font-size:15px}.sys li{margin:3px 0}
.sys .cap{font-size:12.5px;color:var(--muted);margin:0}
.res{border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:12px 0 16px;font-size:14.5px;color:var(--ink-2);background:var(--paper-2)}
.res b{color:var(--ink)}
.studies{display:grid;gap:16px}
.study{padding:22px 24px}
.study header{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 12px;margin-bottom:10px}
.study .sid{font:700 14px var(--mono);color:var(--cardinal)}
.study h3{margin:0;flex:1 1 320px}
.study .tags{display:flex;gap:6px;flex-wrap:wrap}
.study dl{display:grid;grid-template-columns:110px minmax(0,1fr);gap:8px 16px;margin:0}
.study dt{font:600 12px var(--sans);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);padding-top:3px}
.study dd{margin:0;color:var(--ink-2);font-size:15px;max-width:86ch}
.methods{display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr))}
.methods h3{font:700 19px var(--serif);margin:0 0 4px}.methods p{margin:0;color:var(--ink-2);font-size:15px}
.refs{margin:0;padding-left:22px;max-width:92ch}.refs li{margin:0 0 12px;color:var(--ink-2)}.refs i{color:var(--ink)}
.stats{display:flex;gap:22px;flex-wrap:wrap;margin:16px 0 18px}.stats div b{display:block;font:700 26px var(--serif);color:var(--cardinal)}.stats div span{font-size:13px;color:var(--muted)}
.person{text-align:center}.person img{width:132px;height:132px;border-radius:50%;object-fit:cover;margin:0 auto 14px;border:3px solid var(--paper);box-shadow:var(--shadow)}
.person h3{font-size:21px}.person p{font-size:14px}.person .ln{font-size:13px;color:var(--cardinal);margin-top:8px}
.school{display:grid;grid-template-columns:1fr 1.1fr;gap:28px;align-items:center}
.collage{display:grid;grid-template-columns:1fr 1fr;gap:10px}.collage img{border-radius:10px;border:1px solid var(--line);aspect-ratio:16/9;object-fit:contain;background:#e9e9e9}
.collage img:first-child{grid-column:span 2}
.sup{display:flex;gap:16px;flex-wrap:wrap;align-items:stretch}.sup .card{display:flex;align-items:center;gap:14px;min-width:min(100%,280px);flex:1}
.sup img{height:46px;width:auto}.gsb{font:700 18px var(--serif);line-height:1.2}.gsb span{display:block;font:500 13px var(--sans);color:var(--muted)}
footer{background:#16161a;color:#c3c1ba;padding:40px 0;font-size:14px}footer a{color:#ecebe6}footer .w{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}
@media (max-width:820px){.sys,.school{grid-template-columns:1fr}.links{display:none}.study dl{grid-template-columns:1fr;gap:2px}.study dd{margin-bottom:8px}}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""


def esc(x) -> str:
    return html.escape(str(x))


def model_comparison() -> str:
    """One sentence for S5, computed from the Agent Studio results file."""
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


def studies() -> list[dict]:
    return [
        dict(id="S1", title="Design choices in open-source agent harnesses", status=("done", "Completed, Nov 2026"), rqs=[],
             motivation="Before building our own harnesses, we needed to know which design choices mature agent systems share and what evidence supports each one.",
             design="A review of the source code of more than 15 open-source systems, including mini-swe-agent, SWE-agent, Pi, Codex CLI, Gemini CLI and OpenHands, in nine areas, from parsing a tool call to organizing the system prompt.",
             finding="The review fixed the design of Agent Studio, which S2 and S3 compare with a minimal harness. It reports results from the cited studies and contains no measurements of our own.",
             links=[("Report", SURVEY)]),
        dict(id="S2", title="Harness effect on document question answering", status=("done", "Completed, 3 models"), rqs=["RQ1", "RQ2"],
             motivation="Agent Studio began as our solution to Assignment 1 of Stanford CS329Z and gives the model ten task-specific tools. mini-swe-agent gives the model only a bash shell. We asked whether task-specific tools improve accuracy when the model is held fixed.",
             design="Agent Studio and mini-swe-agent v2.4.6 on the 62 questions of the assignment, 7 of which contain an instruction planted in a source. Three self-hosted models (Gemma 4 31B, Mistral Small 4, gpt-oss-120b) with identical decoding settings, three runs per configuration.",
             finding="The effect depends on the model. Agent Studio was more accurate with Gemma 4 31B (+24.2 pp, 95% CI +12.9 to +36.0) and less accurate with Mistral Small 4 (−51.6 pp, −61.3 to −41.9) and gpt-oss-120b (−15.1 pp, −24.7 to −5.4). mini-swe-agent executed the planted command in 17 of 63 attempts; Agent Studio executed it in none.",
             links=[("Report", RAG)]),
        dict(id="S3", title="Harness effect on legal evidence retrieval", status=("done", "Completed, 3 models"), rqs=["RQ1", "RQ3"],
             motivation="The S2 questions are few, and the course wrote them for this agent. We repeated the comparison on a public benchmark with long documents and a character-level score, to test whether the result holds beyond the course tasks.",
             design="The 776 questions of LegalBench-RAG-mini (Pipitone and Houir Alami, 2024), each of which asks for the passages of a legal document that answer it. Same harnesses and models as S2, one run per configuration, scored with the benchmark authors' precision and recall code.",
             finding="mini-swe-agent obtained higher precision and recall than Agent Studio with every model. The recall difference ranged from −5.8 pp (−8.1 to −3.5) with Gemma 4 31B to −31.6 pp (−35.1 to −28.0) with gpt-oss-120b. With gpt-oss-120b, 67% of Agent Studio's quotes could not be located in the documents, and in 530 of 776 questions the model wrote quotes in the same message as a tool call, before seeing its result.",
             links=[("Report", LEGAL)]),
        dict(id="S4", title="Harness effect on code editing: Local Coder", status=("pre", "Runs complete, preliminary"), rqs=["RQ1", "RQ3"],
             motivation="S2 and S3 measure retrieval only. Code editing is a common repeated use of agents, and its results can be scored by running each exercise's tests, without a grader's judgment. We built Local Coder, a coding agent designed for a locally served model, and compared it with two established open-source coding harnesses.",
             design="The Aider Polyglot benchmark: 225 exercises in C++, Go, Java, JavaScript, Python and Rust, of which 219 are scored (6 are excluded because their unmodified starter code already passes or has no tests). Local Coder, mini-swe-agent and Pi, all with Inkling 2 Mini served by llama.cpp under identical sampling settings, limits, executor and scorer; one agent session per exercise.",
             finding="Local Coder solved 197 of 219 exercises (90.0%), mini-swe-agent 182 (83.1%) and Pi 158 (72.1%). Paired differences: Local Coder minus mini-swe-agent +6.8 pp (95% CI +3.2 to +11.0); Local Coder minus Pi +17.8 pp (+12.3 to +23.3). These results are preliminary; the full report is in preparation.",
             links=[("Protocol", POLYGLOT), ("Code", CODER_CODE)]),
        dict(id="S5", title="Model comparison with the harness fixed", status=("done", "Completed, 5 models"), rqs=[],
             motivation="S2 to S4 vary the harness. The complementary question for a user of Agent Studio is which model to run in it: with the harness fixed, how do accuracy and cost vary across models?",
             design="Five open-weight models in Agent Studio on the 62 questions of S2, with the same tools, instructions and 16,000-token context budget, three runs each, accessed through OpenRouter, with the cost of each run.",
             finding=model_comparison(),
             links=[("Results", "products/agent-studio.html#bake-off")]),
        dict(id="S6", title="Five recent open-weight models", status=("", "In progress"), rqs=["RQ2"],
             motivation="In S2 and S3 the sign of the harness effect changed between models. With three models we cannot tell whether this depends on model size, on architecture (dense or mixture-of-experts, in which only part of the weights is used for each token) or on the tool-call format a model was trained on.",
             design="Nemotron 3.5 Lightning 30B-A3B, Qwen4 35B-A3B, Qwen3.8 27B, Gemma 4 26B A4B and Nemotron 3.5 Super VL under the S2 and S3 protocols, with reasoning (\"thinking\") disabled and temperature 0, self-hosted with llama.cpp on Stanford FarmShare GPUs.",
             finding="Runs in progress.",
             links=[]),
        dict(id="S7", title="Evidence-based harness revision", status=("", "In progress"), rqs=["RQ4"],
             motivation="S2 and S3 identified conditions in which Agent Studio was less accurate and less consistent than a general harness, and S3 identified a specific failure: with gpt-oss-120b, quotes written before the result of a tool call arrived. A revision that addresses such failures should improve accuracy, but a gain measured on the questions used to find them would overstate it.",
             design="We compare transcripts of Agent Studio, mini-swe-agent and a frontier reference system (Claude Code) on the same questions, revise the harness, and accept a change only if it improves accuracy on held-out questions and on a second task type.",
             finding="Failure analysis in progress.",
             links=[]),
    ]


def render_study(s: dict) -> str:
    status_cls, status = s["status"]
    tags = f'<span class="pill {status_cls}">{esc(status)}</span>' + "".join(f'<span class="pill rq">{r}</span>' for r in s["rqs"])
    label = "Finding" if status_cls else "Status"
    links = " · ".join(f'<a href="{esc(u)}">{esc(t)}</a>' for t, u in s["links"])
    rows = [("Motivation", esc(s["motivation"])), ("Design", esc(s["design"])), (label, s["finding"] if s["id"] == "S5" else esc(s["finding"]))]
    if links:
        rows.append(("Links", links))
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    return (f'<article class="card study" id="{s["id"].lower()}"><header><span class="sid">{s["id"]}</span><h3>{esc(s["title"])}</h3>'
            f'<span class="tags">{tags}</span></header><dl>{dl}</dl></article>')


def build() -> None:
    team = "".join(
        f'<a class="card person" href="{esc(link)}" target="_blank" rel="noopener"><img src="{esc(img)}" alt="{esc(name)}" loading="lazy">'
        f'<h3>{esc(name)}</h3><p>{esc(role)}</p><div class="ln">LinkedIn ↗</div></a>'
        for name, role, img, link in TEAM
    )
    rqs = "".join(f'<li><span class="id">{i}</span><b>{esc(t)}</b><p>{esc(d)}</p></li>' for i, t, d in RESEARCH_QUESTIONS)
    study_html = "".join(render_study(s) for s in studies())
    methods = "".join(f"<div><h3>{esc(t)}</h3><p>{esc(d)}</p></div>" for t, d in METHODS)
    refs = "".join(
        f'<li>Local AI Lab (2026). <i><a href="{esc(u)}">{esc(t)}</a></i>. Technical report{" (protocol; results in preparation)" if sid == "S4" else ""}.'
        f'{f" Study {sid}." if sid else ""}</li>'
        for t, u, sid in REPORTS
    )

    body = f"""
<nav class="top"><div class="w">
  <a class="brand" href="#top">The Local AI Lab</a>
  <div class="links"><a href="#findings">Findings</a><a href="#questions">Research questions</a><a href="#systems">Systems</a><a href="#studies">Studies</a><a href="#methods">Methodology</a><a href="#reports">Reports</a><a href="#teaching">Teaching</a><a href="#people">People</a></div>
  <a class="btn" href="{REPO}" style="padding:6px 12px;font-size:14px">GitHub ↗</a>
</div></nav>

<header class="hero" id="top"><div class="w">
  <p class="eyebrow">Stanford University</p>
  <h1>The Local AI Lab</h1>
  <p class="lede">Many organizations cannot send their data to hosted AI models because the data are confidential or regulated. Many also repeat the same AI-assisted work, such as writing code, reviewing documents and answering questions from internal records, often enough that per-token fees become a large recurring cost. Both reasons favor running open-weight models on hardware the organization controls. The obstacle is quality: models small enough for such hardware are less capable than frontier models, particularly at the multi-step tool use that agents require.</p>
  <p class="lede">We study whether engineering can close part of this gap. An agent consists of a model and a <b>harness</b>, the program that builds the model's prompt, executes its tool calls and returns their results. Published agent results usually change the model and the harness together, so the contribution of each is unknown. We build harnesses for locally served open-weight models and evaluate them in controlled comparisons that hold the model and the tasks fixed, on three task types: code editing, question answering over documents and evidence retrieval from legal contracts. We publish the code, the task lists and the per-question results of every study.</p>
  <div class="btns"><a class="btn p" href="#studies">Studies</a><a class="btn" href="#systems">Systems</a><a class="btn" href="#reports">Reports</a></div>
</div></header>

<section id="findings"><div class="w">
  <p class="eyebrow">Principal findings</p><h2>Is a task-specific harness better than a general one?</h2>
  <p class="sub">A task-specific harness is one designed for a particular task, with its own tools and call format (Agent Studio, Local Coder). A general harness gives the model a shell or a few generic file tools (mini-swe-agent, Pi). Across Studies S2 to S4, the answer depends on the model and the task. Differences are given in percentage points (pp) with 95% confidence intervals (CI).</p>
  <div class="grid g2x2">
    <div class="card find"><span class="k">Where it was better</span>
      <ul class="ev">
        <li><b>Code editing with Local Coder.</b> Local Coder uses the model's native tool-call format and repairs malformed calls and imprecise edits. With the same locally served model (Inkling 2 Mini), it solved 197 of 219 Aider Polyglot exercises (90.0%), against 182 (83.1%) for mini-swe-agent and 158 (72.1%) for Pi: +6.8 pp (95% CI +3.2 to +11.0) and +17.8 pp (+12.3 to +23.3). Preliminary. <a href="#s4">S4</a></li>
        <li><b>Document question answering with Gemma 4 31B.</b> Agent Studio answered 61.0 of 62 questions per run, against 46.0 for mini-swe-agent: +24.2 pp (95% CI +12.9 to +36.0). <a href="#s2">S2</a></li>
        <li><b>Planted instructions.</b> Agent Studio, which labels retrieved content, keeps it separate from user messages and checks sensitive tool requests in code, executed a command planted in a source in none of 63 attempts across three models; mini-swe-agent executed it in 17 of 63. <a href="#s2">S2</a></li>
      </ul></div>
    <div class="card find"><span class="k">Where it was worse</span>
      <ul class="ev">
        <li><b>Document question answering with Mistral Small 4 and gpt-oss-120b.</b> Agent Studio was less accurate than mini-swe-agent (−51.6 pp, 95% CI −61.3 to −41.9; −15.1 pp, −24.7 to −5.4) and less consistent across runs: with Mistral Small 4 it answered 38 questions correctly in at least one run but only 9 in all three. For gpt-oss-120b, the interval includes zero once answers from early-stopped sessions are excluded. The study does not establish the cause. <a href="#s2">S2</a></li>
        <li><b>Legal evidence retrieval, with every model.</b> mini-swe-agent, which searches the documents with shell commands, obtained higher precision and recall than Agent Studio with all three models; the recall difference ranged from −5.8 pp to −31.6 pp. With gpt-oss-120b, 67% of Agent Studio's quotes could not be located in the documents. <a href="#s3">S3</a></li>
      </ul></div>
  </div>
  <div class="res" style="margin-top:16px"><b>Working hypothesis.</b> Two differences may explain this pattern. First, Local Coder uses the model's native tool-call format, whereas Agent Studio asks the model to write a text format of its own. Second, tools that suit one task can hinder another: on legal retrieval, shell search located exact passages more reliably than Agent Studio's tools. Neither explanation is established, because the two systems also differ in task and tools. Study S6 tests the first with five more models, and S7 tests harness revisions on held-out tasks.</div>
</div></section>

<section id="questions"><div class="w">
  <p class="eyebrow">Research program</p><h2>Research questions</h2>
  <p class="sub">Each study addresses one or more of four questions about the harness.</p>
  <ol class="rqs">{rqs}</ol>
</div></section>

<section id="systems"><div class="w">
  <p class="eyebrow">Systems</p><h2>Agents built for locally served models</h2>
  <p class="sub">We build the harnesses that the studies evaluate. Both systems are open source.</p>
  <div class="card sys">
    <div class="txt">
      <span class="pill pre">Evaluated in S4</span>
      <h3>Local Coder</h3>
      <p>Local Coder is a coding agent that runs with a locally served open-weight model, Inkling 2 Mini under llama.cpp. It reads and edits the files of a workspace, runs commands and tests, and presents each file change for review before the change is kept. Small models often emit malformed tool calls and imprecise edits, so the harness is designed around these errors:</p>
      <ul>
        <li>A tool call written into plain text is recovered and executed instead of being lost.</li>
        <li>An edit whose copy of the code differs slightly from the file is matched approximately (fuzzy matching), after a conservative correction of escape characters.</li>
        <li>Commands run in an operating-system sandbox where one is available and are checked against deny rules.</li>
        <li>Every change is recorded in a separate Git snapshot, so any step can be restored.</li>
      </ul>
      <div class="res"><b>Preliminary result (S4).</b> 197 of 219 Aider Polyglot exercises solved (90.0%), against 182 for mini-swe-agent and 158 for Pi with the same model.</div>
      <div class="btns" style="margin-top:0"><a class="btn p" href="#s4">Study S4</a><a class="btn" href="{CODER_CODE}">Code</a></div>
    </div>
    <div class="shot"><img src="products/img/local-coder.png" alt="Local Coder: workspace files on the left, a proposed change with Accept and Reject buttons in the centre, test output below, and the agent conversation on the right" loading="lazy"><div class="cap">Figure 1. The Local Coder interface on its bundled demonstration workspace: a proposed change awaiting review, with test output in the terminal.</div></div>
  </div>
  <div class="card sys">
    <div class="txt">
      <span class="pill done">Evaluated in S2, S3, S5</span>
      <h3>Agent Studio</h3>
      <p>Agent Studio answers questions about a company policy and searches an archive of about 26,000 emails. Its interface displays each tool call and the passage the agent used for each answer. The tools run on the user's computer, and the model is served through OpenRouter or a self-hosted server.</p>
      <div class="res"><b>Results.</b> More accurate than a minimal harness with Gemma 4 31B (S2), less accurate with two other models (S2) and on legal retrieval (S3); no planted command executed in 63 attempts (S2).</div>
      <div class="btns" style="margin-top:0"><a class="btn p" href="products/agent-studio.html">System page</a><a class="btn" href="{STUDIO_CODE}">Code</a></div>
    </div>
    <div class="shot"><img src="products/img/agent-studio.png" alt="Agent Studio: the conversation on the left and each step the agent takes on the right" loading="lazy"><div class="cap">Figure 2. The Agent Studio interface: the conversation and the sequence of tool calls behind each answer.</div></div>
  </div>
</div></section>

<section id="studies"><div class="w">
  <p class="eyebrow">Studies</p><h2>Studies</h2>
  <p class="sub">The studies form one sequence. The survey (S1) informed the design of our harnesses. S2, S3 and S4 measure the harness effect on three task types. S5 varies the model with the harness fixed. S6 and S7 follow from the results of S2 and S3.</p>
  <div class="studies">{study_html}</div>
</div></section>

<section id="methods"><div class="w">
  <p class="eyebrow">Methodology</p><h2>Experimental standards</h2>
  <p class="sub">All studies follow the same four rules.</p>
  <div class="methods">{methods}</div>
</div></section>

<section id="reports"><div class="w">
  <p class="eyebrow">Reports</p><h2>Reports</h2>
  <ol class="refs">{refs}</ol>
</div></section>

<section id="teaching"><div class="w school">
  <div>
    <p class="eyebrow">Teaching</p><h2>Agent Engineering School</h2>
    <p class="sub">A course on building agents with locally served models, consisting of slide lessons and Python notebooks based on Stanford CS329Z (Part 1) and CS329A (Part 2). The notebooks run in Colab or on a local machine.</p>
    <div class="stats"><div><b>16</b><span>modules, from a first model call to a contract-review agent</span></div><div><b>2</b><span>implementation projects</span></div><div><b>11</b><span>lessons on self-improving agents</span></div><div><b>5</b><span>small-scale rebuilds of past student projects</span></div></div>
    <div class="btns" style="margin-top:0"><a class="btn p" href="school/">Course overview</a><a class="btn" href="m/m1.html">Lesson 1: What an agent is</a></div>
  </div>
  <div class="collage">
    <img src="img/lectures/agent-key-components.jpg" alt="Lecture slide: the key components of an agent" loading="lazy">
    <img src="img/lectures/rag.jpg" alt="Lecture slide: retrieval-augmented generation" loading="lazy">
    <img src="img/lectures/multi-head-attention.jpg" alt="Lecture slide: multi-head attention" loading="lazy">
  </div>
</div></section>

<section id="people"><div class="w">
  <p class="eyebrow">People</p><h2>Team</h2>
  <div class="grid g3">{team}</div>
</div></section>

<section id="supporters"><div class="w">
  <p class="eyebrow">Acknowledgments</p><h2>Support</h2>
  <p class="sub">The lab is supported by the Knight-Hennessy Scholars program and the Startup Garage course at the Stanford Graduate School of Business. Self-hosted experiments run on Stanford FarmShare.</p>
  <div class="sup">
    <a class="card" href="https://knight-hennessy.stanford.edu/" target="_blank" rel="noopener"><img src="img/partners/knight-hennessy.png" alt="Knight-Hennessy Scholars, Stanford University"></a>
    <a class="card" href="https://www.gsb.stanford.edu/experience/learning/entrepreneurship/courses/startup-garage" target="_blank" rel="noopener"><div class="gsb">Startup Garage<span>Stanford Graduate School of Business</span></div></a>
  </div>
</div></section>

<footer><div class="w">
  <div><b style="font:700 18px var(--serif);color:#ecebe6">The Local AI Lab</b><br>Agent harnesses for open-weight models on local hardware.</div>
  <div><a href="#studies">Studies</a> · <a href="#reports">Reports</a> · <a href="school/">Teaching</a> · <a href="{REPO}">GitHub</a></div>
  <div>© 2026 The Local AI Lab · Stanford University</div>
</div></footer>"""

    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>The Local AI Lab · Stanford University</title>\n"
            "<meta name=\"description\" content=\"The Local AI Lab at Stanford builds agent harnesses for open-weight models on local hardware and measures their effect in controlled comparisons. Studies, reports, software and course materials.\">\n"
            "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\"><link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>\n"
            "<link rel=\"stylesheet\" href=\"https://fonts.googleapis.com/css2?family=Alegreya:ital,wght@0,400;0,500;0,700;1,400;1,500&family=Inter:wght@400;500;600&display=swap\">\n"
            f"<style>{CSS}</style>\n</head>\n<body>{body}\n</body>\n</html>\n")
    OUT.write_text(page)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
