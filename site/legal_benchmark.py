"""Build the results page for the legal harness benchmark (Agent Studio compared with mini-swe-agent
on LegalBench-RAG-mini).

    python3 site/legal_benchmark.py [--data PATH] [--out PATH]

Reads the compact file written by the benchmark's build_legal_demo.py (default:
products/agent-studio/benchmark/legal_benchmark.json) and writes a self-contained page (default:
docs/products/legal-benchmark.html): results per model with the BM25 reference, the paired
difference in words, method, a per-question explorer, side-by-side replays of a fixed sample, and
limitations. Models marked pending in the data are shown as "run not done yet".
"""
from __future__ import annotations

import argparse
import getpass
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_URL = "https://github.com/shivamkalakaar/local-ai-lab-agents/tree/main/products/agent-studio/benchmark"
DATA = ROOT / "products" / "agent-studio" / "benchmark" / "legal_benchmark.json"
OUT = ROOT / "docs" / "products" / "legal-benchmark.html"
PAPER = "https://arxiv.org/abs/2408.10343"
UPSTREAM = "https://github.com/zeroentropy-ai/legalbenchrag"
# The Gemma run of 2026-12-08: the first job for shard 8 ran out of memory (that folder is not used).
SHARD_NOTE = ("<li>We ran Gemma 4 31B's questions in eight parts, as separate cluster jobs. The first try at part 8 stopped "
              "when the job ran out of memory, so we ran that part again with the same settings and more memory. "
              "Only the second try counts.</li>")
USER_PATH = re.compile(r"(?<![\w.-])/(?:Users|home/users|scratch/users)/[A-Za-z0-9._-]+")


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


def meta_line(m) -> str:
    parts = [m.get("maker") or "", m.get("size") or ""]
    return " · ".join(p for p in parts if p and p not in m["label"])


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
            groups.append(f'<div class="cgroup">{label}<div class="cbars"><span class="note">Run not done yet</span></div></div>')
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
                   f"Gave a placed quote on {s['answered']:,} of {data['questions_total']:,} questions")
            bars.append(f'<div class="brow {cls[h["key"]]}" tabindex="0" data-tip="{esc(tip)}" '
                        f'aria-label="{esc(h["short"])}: {metric} {pc(v)}">'
                        f'<div class="track" style="background:{grid}"><span class="mark" style="width:{max(0.6, 100 * v / scale):.2f}%"></span>{ref}</div>'
                        f'<span class="val">{pc(v)}</span></div>')
        groups.append(f'<div class="cgroup">{label}<div class="cbars">{"".join(bars)}</div></div>')
    return (f'<div class="chart"><p class="sr">{metric.title()} for each model. The dashed line is the BM25 reference.</p>'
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
        return '<p class="note">The run is not finished yet. Results will appear here when it is.</p>'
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
        body.append(f'<tr class="ref"><td><span class="sw bm25"></span>BM25 reference (no model)</td><td class="num">{pc(b["precision"])}</td>'
                    f'<td class="num">{pc(b["recall"])}</td><td class="num">{(b.get("answered") or total):,} of {total:,}</td>'
                    f'{source_cells(b["by_source"], sources)}</tr>')
    return f'<div class="tbl"><table class="res">{head}{"".join(body)}</table></div>'


def model_note(data, m) -> str:
    total = data["questions_total"]
    notes = []
    if m["status"] == "partial":
        notes.append(f"Partial: {m['ran']:,} of {total:,} questions have run so far. Questions not yet run count as zero.")
    if m["status"] != "pending" and not m.get("scored"):
        notes.append("Not scored yet: run legal_score.py on its output folders.")
    if m.get("scores_stale"):
        notes.append("The scores do not cover every output folder of this model yet.")
    if m["status"] != "pending":
        notes.append(f"Served by: {esc(m.get('served_by'))}. Run {m.get('run', 1)}, from "
                     f"{plural(len(m.get('folders', [])), 'output folder')}.")
    return f'<p class="note">{" ".join(notes)}</p>' if notes else ""


def diff_sentences(data, m) -> str:
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    what = {"recall": ("found more of the reference text", "Recall"),
            "precision": ("placed a larger share of its quoted text inside the reference", "Precision")}
    items = []
    for d in sorted(m.get("diffs", []), key=lambda x: (x["a"], x["b"], x["metric"] != "recall")):
        a, b = short.get(d["a"], d["a"]), short.get(d["b"], d["b"])
        if d["diff"] is None or d["lo"] is None:
            continue
        head = (f"<b>{what[d['metric']][1]}:</b> {esc(a)} minus {esc(b)} is {pp(d['diff'])} percentage points "
                f"(95% interval {pp(d['lo'])} to {pp(d['hi'])}).")
        if d["lo"] > 0:
            tail = f" The whole interval is above zero, so on this set {esc(a)} {what[d['metric']][0]}."
        elif d["hi"] < 0:
            tail = f" The whole interval is below zero, so on this set {esc(b)} {what[d['metric']][0]}."
        else:
            tail = " The interval includes zero, so this run doesn't show a clear difference."
        items.append(f"<li>{head}{tail}</li>")
    return "<ul class='diffs'>" + "".join(items) + "</ul>" if items else ""


def words(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def findings(data) -> str:
    """The headline in plain words, read from the data: who scored higher with each finished model."""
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
            items.append(f"<li>With {esc(m['label'])}, <b>{esc(short[w])} scored higher than {esc(short[l])} on both measures</b>: "
                         f"precision {pc(hs[w]['precision'])} against {pc(hs[l]['precision'])}, and recall "
                         f"{pc(hs[w]['recall'])} against {pc(hs[l]['recall'])}.</li>")
        else:
            items.append(f"<li>With {esc(m['label'])}, precision was {pc(o['precision'])} for {esc(short['ours'])} and "
                         f"{pc(i['precision'])} for {esc(short['mini'])}. Recall was {pc(o['recall'])} and {pc(i['recall'])}.</li>")
        ds = [d for d in m.get("diffs", []) if d["a"] == "ours" and d["b"] == "mini" and d["lo"] is not None]
        below = [d["metric"] for d in ds if d["hi"] < 0]
        above = [d["metric"] for d in ds if d["lo"] > 0]
        for side, ms in (("mini", below), ("ours", above)):
            if ms and not (below and above):
                gaps = "For both gaps" if len(ms) == 2 else f"For the {ms[0]} gap"
                items.append(f"<li>{gaps}, the whole 95% interval favors {esc(short[side])}.</li>")
        items += unplaced_finding(m, short)
    # "Above" BM25 means at least one percentage point higher; a smaller gap is reported as a match.
    scored = [(m["label"], k, s) for m in data["models"] if m["status"] != "pending" for k, s in (m.get("harnesses") or {}).items()
              if k in ("ours", "mini") and s["precision"] is not None and s["recall"] is not None]
    near = [(label, k, metric, s[metric]) for label, k, s in scored for metric in ("recall", "precision")
            if base and s[metric] - base[metric] < 0.01]
    if base and items and not near:
        every = "With every model, both harnesses" if len(scored) > 2 else "Both"
        items.append(f"<li>{every} scored above the BM25 keyword search, which uses no model "
                     f"(recall {pc(base['recall'])}, precision {pc(base['precision'])}).</li>")
    elif base and items:
        how = words(f"{esc(short[k])} with {esc(label)}, which {'matched' if v > base[metric] - 0.01 else 'fell below'} it "
                    f"on {metric} ({pc(v)} against {pc(base[metric])})" for label, k, metric, v in near)
        items.append(f"<li>The BM25 keyword search, which uses no model, scored recall {pc(base['recall'])} and precision "
                     f"{pc(base['precision'])}. Every harness scored above it with every model, except {how}.</li>")
    pending = [m["label"] for m in data["models"] if m["status"] == "pending"]
    if pending:
        items.append(f"<li>{esc(words(pending))} {'are' if len(pending) > 1 else 'is'} still running.</li>")
    if not items:
        return ""
    head = "What we found so far" if pending else "What we found"
    return f'<div class="findings"><p class="eyebrow">{head}</p><ul>{"".join(items)}</ul></div>'


def unplaced_finding(m, short) -> list:
    """A finding when one harness's quotes often could not be found in the documents (30% or more, and at least twice the other's)."""
    hs = m.get("harnesses") or {}
    if "ours" not in hs or "mini" not in hs:
        return []
    share = {k: hs[k]["work"]["unplaced"] / hs[k]["work"]["quotes_total"] for k in ("ours", "mini") if hs[k]["work"].get("quotes_total")}
    out = []
    for k, other in (("ours", "mini"), ("mini", "ours")):
        if k in share and other in share and share[k] >= 0.3 and share[k] >= 2 * share[other]:
            w, o = hs[k]["work"], hs[other]["work"]
            s = (f"<li>With {esc(m['label'])}, {w['unplaced']:,} of {esc(short[k])}'s {w['quotes_total']:,} quotes "
                 f"({share[k]:.0%}) could not be found in the documents, against {o['unplaced']:,} of {o['quotes_total']:,} "
                 f"({share[other]:.0%}) for {esc(short[other])}.")
            qb = w.get("quote_before_result") or {}
            if qb.get("sessions"):
                s += (f" In {qb['sessions']:,} of its {w['ran']:,} questions, {esc(short[k])} wrote a quote in the same message "
                      f"as a tool call, before it saw that call's result. In {qb['final_reused']:,} of them, its final answer "
                      "gave only quotes written that way.")
            out.append(s + "</li>")
    return out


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
        s = f"<li>With {esc(m['label'])}, {total:,} of {reqs:,} model requests got no usable reply ({by})."
        if kinds and set(kinds) <= {"timeout", "late"}:
            s += " Each took longer than the 600 seconds a harness waits for a reply."
            if kinds.get("timeout"):
                s += f" In {kinds['timeout']:,}, the proxy also gave up, at its 900-second limit (HTTP 502)."
            if kinds.get("late"):
                s += f" In {'the other ' if kinds.get('timeout') else ''}{kinds['late']:,}, the reply came after the harness had stopped waiting."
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


def model_notes(data) -> str:
    """Limitations that belong to one model's run: a changed chat template, and answers mini-swe-agent left before its step limit."""
    short = {h["key"]: h["short"] for h in data["harnesses"]}
    items, parts = [], []
    for m in data["models"]:
        if m["status"] == "pending":
            continue
        if "no-role-check" in str(m.get("served_by") or ""):
            items.append(f"<li>{esc(m['label'])} ran with one change to its chat template, the file that turns a conversation "
                         "into the model's input. We removed only its check on the order of messages. That check made the server "
                         f"reject a user message that comes right after tool calls, which {esc(short['mini'])} sends after a format "
                         "error. The rest is the template that ships with the model file, and both harnesses used the same one.</li>")
        perq, hs = m.get("perq") or {}, m.get("harnesses") or {}
        # perq rows: [precision, recall, quotes, placed spans, status]
        hit = {q for q, v in perq.items() if v.get("mini") and v["mini"][4] == "LimitsExceeded" and v["mini"][3]}
        if hit and "ours" in hs:
            p, r = source_mean(perq, "mini", hit)
            still = (f", still above {esc(short['ours'])}" if p > hs["ours"]["precision"] and r > hs["ours"]["recall"] else "")
            parts.append(f"{len(hit):,} with {esc(m['label'])} (scored as zero, {'it' if len(hit) == 1 else 'they'} would put {esc(short['mini'])} at precision "
                         f"{pc(p)} and recall {pc(r)}{still})")
    if parts:
        ours_hit = sum(1 for m in data["models"] if m["status"] != "pending"
                       for v in (m.get("perq") or {}).values() if v.get("ours") and v["ours"][4] != "done" and v["ours"][3])
        ours_s = ("none of those messages had a quote we could place" if not ours_hit
                  else f"{ours_hit:,} of those messages had a quote we could place, and we scored it")
        items.append(f"<li>{esc(short['mini'])} writes its answer to a file. When it hit its step limit after writing the file, "
                     f"we still scored the file: {words(parts)}. {esc(short['ours'])} gives its answer in its last message. "
                     f"When it hits the step limit, that message says where it got to, and {ours_s}.</li>")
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
    head = ("<tr><th>Model</th><th>Harness</th><th>Questions run</th><th>Gave a placed quote</th><th>Quotes per answer</th>"
            "<th>Quotes not found</th><th>Over 2,048 characters</th><th>Model calls per question</th>"
            "<th>Output tokens per question</th><th>Seconds per question</th><th>Format errors</th><th>Requests with identical settings</th></tr>")
    return f'<div class="tbl"><table>{head}{"".join(rows)}</table></div>'


def held_equal(data) -> str:
    ms = [m for m in data["models"] if m["status"] != "pending"]
    m = ms[0] if ms else {}
    f, lim = m.get("forced") or {}, m.get("limits") or {}
    sampling = []
    if "temperature" in f:
        sampling.append(f"temperature {f['temperature']}")
    if "max_tokens" in f:
        sampling.append(f"at most {f['max_tokens']:,} output tokens")
    for k in ("chat_template_kwargs", "reasoning_effort", "reasoning"):
        if f.get(k) is not None:
            sampling.append(f"reasoning setting {json.dumps(f[k])}")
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
        ("Model and weights", "One server per model on a cluster GPU node. Both harnesses send every request to it.", served),
        ("Sampling", "A metering proxy rewrites every request before it reaches the model.", ", ".join(sampling) or "–"),
        ("Question text", "The authors' question inside the same instructions. Only the last line differs: Agent Studio "
                          "gives the quotes as its final answer, and mini-swe-agent writes them to <code>answer.txt</code>.", "Same wording"),
        ("Documents", "The same documents in a read-only <code>corpus/</code> folder. Each job checks them against the release.", docs),
        ("Answer format", "Each quote with the file it comes from, as <code>FILE:</code> and <code>QUOTE:</code> lines.",
         f"At most {data['budget']:,} characters in all, the budget of the BM25 reference"),
        ("Limits", "Set in both harnesses' configuration.", limits),
        ("Isolation", "Each harness runs as its own process in the same container.",
         "The reference passages are never on the machine that runs the harnesses"),
        ("Scoring", "The same quote-matching rules for both harnesses, then the authors' scorer.", "Each source counts a quarter"),
    ]
    body = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{esc(c) if '<' not in c else c}</td></tr>" for a, b, c in rows)
    return f'<div class="tbl"><table><tr><th>Held equal</th><th>How</th><th>Value</th></tr>{body}</table></div>'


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
h1{font:800 clamp(32px,5.5vw,52px)/1.05 var(--f-display);letter-spacing:-.02em;margin:10px 0 12px;max-width:20ch}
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
  if (!m) { box.innerHTML = '<p class="note">No results yet.</p>'; $('#ex-count').textContent = ''; return; }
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
      t += '<tr class="detail"><td colspan="'+cols+'"><div class="detail-inner"><b>'+esc(x.q)+'</b><div class="detail-grid"><div class="refs"><h4>Reference</h4>'+refList(q)+'</div>' +
        hs.map(h => { const v = m.perq[q][h]; const sp = v ? v[3] : [];
          return '<div><h4><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</h4>'+(sp.length ? '<ul class="spanlist">'+sp.map(s => spanItem(s, false)).join('')+'</ul>' : '<p class="note">No quote placed in the documents.</p>')+'</div>'; }).join('') +
        '</div>' + (D.sample.includes(q) ? '<p class="note"><a href="#m='+encodeURIComponent(ex.model)+'&q='+encodeURIComponent(q)+'">Open the replay of this question</a></p>' : '') + '</div></td></tr>';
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
  if (!x) return '<section class="lane"><header><span><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</span></header><p class="note" style="padding:0 14px">Not run for this model yet.</p></section>';
  const calls = x.steps.filter(s => s.k === 'call').length;
  const secs = x.secs != null ? ' · ' + Math.round(x.secs) + ' s' : '';
  const placed = x.spans.length ? '<ul class="spanlist">' + x.spans.map(s => spanItem(s, true)).join('') + '</ul>' : '<p class="note">No quote placed in the documents.</p>';
  const unpl = x.unplaced.length ? '<details><summary>Quotes not found in the documents ('+x.unplaced.length+')</summary><ul class="spanlist">' +
    x.unplaced.map(u => '<li><code>'+esc(u.file || 'no file named')+'</code><blockquote>'+wh(u.t)+'</blockquote></li>').join('') + '</ul></details>' : '';
  return '<section class="lane"><header><span><span class="sw '+CLS[h]+'"></span>'+esc(SHORT[h])+'</span><span class="stat">'+calls+' tool call'+(calls === 1 ? '' : 's')+secs+'</span></header>' +
    '<ol class="steps">'+(x.steps.map(stepHtml).join('') || '<li class="note">The harness stopped before the model replied.</li>')+'</ol>' +
    '<div class="final"><div class="scores">Recall '+pc(x.r)+' · Precision '+pc(x.p)+'</div>' +
    '<div class="note">'+x.quotes+' quote'+(x.quotes === 1 ? '' : 's')+' given, '+x.unplaced.length+' not found · status '+esc(x.status)+(x.over ? ' · over the 2,048-character budget, so cut' : '')+'</div>' +
    '<div class="note">'+n0(x.chars)+' characters placed, '+n0(x.overlap)+' of them inside the reference</div>' + placed + unpl + '</div></section>'; }
function rvMain(){
  const main = $('#rv-main');
  if (!rv.key) { main.innerHTML = '<p class="note">No replays for this choice.</p>'; return; }
  const q = D.questions[rv.key], r = D.replays[rv.model][rv.key];
  main.innerHTML = '<div class="rv-q"><span class="kind">'+esc(SRC[q.s].name)+' · '+esc(rv.key)+'</span><p><b>'+esc(q.q)+'</b></p>' +
    '<div class="refs"><h4>Reference passages</h4>'+refList(rv.key)+'</div></div>' +
    '<div class="rv-cols">' + HK.filter(h => HS.length <= 2 || r[h]).map(h => laneHtml(h, r[h])).join('') + '</div>'; }
function rvInit(){
  if (!RM.length) { $('#rv-main').innerHTML = '<p class="note">No replays yet.</p>'; return; }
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

    banner = ""
    if data.get("test_data"):
        banner = ('<p class="banner"><b>Test data.</b> The numbers below come from a scripted stand-in model that gives '
                  'the same answer to every question, on a small slice of the questions. They show that the page and the '
                  'scoring work. They tell you nothing about either agent. The real runs are queued.</p>')
    pending_li = (f"<li>Results for {esc(' and '.join(m['label'] for m in pending))} will be added when "
                  f"{'their runs finish' if len(pending) > 1 else 'its run finishes'}.</li>" if pending else "")
    legend = ("".join(f'<span><span class="sw {cls[h["key"]]}"></span>{esc(h["name"])}</span>' for h in data["harnesses"])
              + ('<span><span class="sw bm25"></span>BM25 reference</span>' if base else ""))
    per_model = "".join(
        f'<h3>{esc(m["label"])}<span class="meta">{esc(meta_line(m))}</span></h3>{results_table(data, m, cls)}'
        f'{model_note(data, m)}{diff_sentences(data, m)}' for m in models)
    src_items = "".join(
        f"<li><b>{s['questions']} questions on {s['name'].lower()}</b> ({s['dataset']}), over "
        f"{plural(s['documents'], 'document')}.</li>" for s in sources)
    reps = f"{done[0]['label']}" if len(done) == 1 else "each model"
    a, b = (short.get("ours", "Agent Studio"), short.get("mini", "mini-swe-agent"))

    body = f"""
<div class="wrap">
  <div class="top"><a href="../index.html">← The Local AI Lab</a><span><a href="agent-studio.html">Agent Studio</a><a href="harness-benchmark.html">Course-question benchmark</a></span></div>
  <p class="eyebrow">Local AI Lab · Evaluation</p>
  <h1>Agent Studio and mini-swe-agent on a legal benchmark</h1>
  <p class="lede">We compared two agent harnesses on LegalBench-RAG-mini, a published benchmark of {total:,} legal questions. Each question asks for the passages in a contract, merger agreement or privacy policy that answer it. Agent Studio is our harness. mini-swe-agent is a small, widely used harness that works only through a bash shell. Both ran the same open-weight models with the same settings. The benchmark authors' own code scored every answer.</p>
  {banner}
  {findings(data)}
  <div class="facts">
    <div class="fact"><b>{total:,}</b><span>questions, chosen by the benchmark's authors</span></div>
    <div class="fact"><b>{data['documents']}</b><span>legal documents from four public datasets</span></div>
    <div class="fact"><b>{len(models)}</b><span>open-weight model{'s' if len(models) != 1 else ''}{f', {len(pending)} still running' if pending else ''}</span></div>
    <div class="fact"><b>{data['budget']:,}</b><span>characters of quotes allowed per answer</span></div>
  </div>

  <h2 id="why">Why this comparison</h2>
  <p>Our <a href="harness-benchmark.html">first comparison</a> used 62 course questions. This one uses a public benchmark. Its questions and reference passages were picked by its authors, not by us, and anyone can rerun its scorer.</p>
  <p>The question stays the same. With the model held fixed, does the harness change how much of the right text an agent finds? A harness is everything around the model: the prompt, the tools, the loop that runs them, and the checks on the answer.</p>

  <h2 id="results">Results</h2>
  <p><b>Recall</b> is the share of the reference text that an answer's quotes covered. <b>Precision</b> is the share of the quoted text that lies inside the reference. Both count characters. We compute them per question, then average them with each source weighted a quarter, as the paper does. "Answered" means at least one quote could be found in the documents.</p>
  <div class="card"><div class="legend">{legend}</div>
    <div class="panels"><div><h3>Recall</h3>{chart(data, 'recall', cls, scale)}</div><div><h3>Precision</h3>{chart(data, 'precision', cls, scale)}</div></div></div>
  <p class="note">The BM25 reference is a keyword search with no model: it returns the four best 512-character passages, the same 2,048-character budget. Hover over a bar, or focus it with the keyboard, for its numbers.</p>
  {per_model}
  <p class="note">The difference is paired, since both answered the same questions. For the 95% interval we resampled whole documents within each source, 3,000 times (a bootstrap).</p>
  <h3 id="work">Effort per question</h3>
  {work_table(data, cls)}
  <p class="note">"Quotes not found" couldn't be located in any document, even with the small differences the matcher allows. They score zero. The last column comes from the proxy, which logs every model call.</p>

  <h2 id="method">Method</h2>
  <h3>Questions and documents</h3>
  <ul>{src_items}</ul>
  <p>Each question names its document. It comes with reference passages, given as character ranges in that document. We took the questions and their ranges from the authors' release, in their order, using the published selection of {total:,} questions.</p>
  <h3>What was held equal</h3>
  {held_equal(data)}
  <h3>What differed by design</h3>
  <div class="cols">
    <div class="card"><h3><span class="sw {cls.get('ours', 'h0')}"></span>Agent Studio</h3><p class="note">It keeps its own loop and tool-call format. It repairs malformed tool requests and checks the answer before it replies. Its tools here search the legal documents by keyword (BM25), read a document by line number, and run a sandboxed terminal. We left out what belongs to the course scenario, such as the email tools and memory. The course also caps document-tool output at 5,600 tokens per conversation. That suits 24 short documents. One merger agreement here runs to 810,000 characters, so we lifted the cap.</p></div>
    <div class="card"><h3><span class="sw {cls.get('mini', 'h1')}"></span>mini-swe-agent</h3><p class="note">Its unmodified default configuration, written for software tasks. One tool: a bash shell, so it searches with commands such as <code>grep</code> and <code>sed</code>. It keeps the full conversation and sends a format reminder when a reply has no valid tool call. It writes its quotes to <code>answer.txt</code> and then submits.</p></div>
  </div>
  <h3>Scoring</h3>
  <p>An answer is a list of quotes, each with its file. One shared set of rules turns every quote into a character range, for both agents. Small differences in spacing and punctuation are accepted, and so is a change of case. A quote with an ellipsis is split into its parts. If the named file doesn't hold the quote, we search the other files and keep the quote only when exactly one file holds it. Ranges past {data['budget']:,} characters are cut. The authors' unmodified scoring code then computes precision and recall{f" (commit <code>{esc(str(data.get('upstream_commit'))[:7])}</code>)" if data.get('upstream_commit') else ''}. Run on the BM25 passages, the same pipeline gives exactly the published baseline.</p>

  <h2 id="questions">Per-question results</h2>
  <p>Here is every question a model has run, with each agent's recall and precision and how many quotes it gave. Select a row to compare the reference ranges with the ranges each one placed. We show document text only for {esc(text_names)}.</p>
  <div class="rv-controls">
    <select id="ex-model" aria-label="Model"></select>
    <div class="chips" id="ex-chips" role="group" aria-label="Source"></div>
    <select id="ex-sort" aria-label="Sort order"></select>
    <span class="note" id="ex-count"></span>
  </div>
  <div id="ex-table"></div>

  <h2 id="replays">Side-by-side replays</h2>
  <p>These are the steps each agent took on a fixed sample of {sample_n} questions, up to {rule.get('per_source', 6)} per source, drawn at random with seed {rule.get('seed', 174)}. The same questions are shown for {reps}. Long outputs are shortened, and long step lists scroll. Text from {esc(hidden_names)} documents is replaced by a dashed marker (see <a href="#licenses">sources and licenses</a>).</p>
  <div class="rv-controls">
    <select id="rv-model" aria-label="Model"></select>
    <div class="chips" id="rv-chips" role="group" aria-label="Source"></div>
    <span class="note" id="rv-count"></span>
  </div>
  <div class="rv"><nav class="rv-list" id="rv-list" aria-label="Questions"></nav><div class="rv-main" id="rv-main"></div></div>

  <h2 id="limitations">Limitations</h2>
  <ul>
    <li>One run per model (the course-question benchmark used three). Even at temperature 0, replies vary a little between runs because the server batches requests.</li>
    <li>mini-swe-agent was used as released. Its default prompt is written for software tasks, and a prompt tuned for finding evidence might score higher.</li>
    <li>For Agent Studio we chose the tools and lifted the course's cap on document-tool output. Other choices could score differently.</li>
    <li>The models were quantized to fit the available GPUs (8-bit or 4-bit weights). Scores can differ from hosted versions of the same models.</li>
    <li>The scorer counts characters. A correct quote that runs longer than the reference lowers precision. A quote the matcher can't place scores zero.</li>
    <li>The {data['budget']:,}-character budget is the one the BM25 reference uses. A larger budget would raise recall and lower precision for every method.</li>
    <li>The replays show {sample_n} of the {total:,} questions.</li>
    {run_notes(data)}
    {model_notes(data)}
    {SHARD_NOTE if any(m.get("model") == "google/gemma-4-31b-it" and m["status"] != "pending" for m in models) else ""}
    {pending_li}
  </ul>

  <h2 id="reproduce">Reproduce</h2>
  <p class="note">All the benchmark code and this page's data are in <a href="{CODE_URL}">products/agent-studio/benchmark</a>.</p>
  <pre>sbatch farmshare/benchmark_job.sbatch gemma 1 --suite legal --legal-dir LEGAL_DIR --shard 1/8   # and 2/8 to 8/8
python legal_score.py RUN_DIR_1 ... RUN_DIR_8 --out legal_scores.json       # where the reference ranges are
python build_legal_demo.py RUN_DIR_1 ... RUN_DIR_8 --scores legal_scores.json
python3 site/legal_benchmark.py</pre>
  <h3 id="licenses">Sources and licenses</h3>
  <p class="note">LegalBench-RAG is by Nicholas Pipitone and Ghita Houir Alami (<a href="{PAPER}">paper</a>, <a href="{UPSTREAM}">code</a>). It draws on PrivacyQA (Ravichander et al., 2019), ContractNLI (Koreeda and Manning, 2021), MAUD (Wang et al., 2023) and CUAD (Hendrycks et al., 2021). We show document text only for {esc(text_names)}, which are released under CC BY 4.0. For {esc(hidden_names)} we show only file names and character ranges next to the scores. In the replays their text is replaced by a dashed marker. mini-swe-agent is by the SWE-agent team (MIT license). Data generated {esc(data.get('generated', ''))}.</p>
</div>
<div id="tip" role="tooltip"></div>"""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Legal Benchmark · Local AI Lab</title>\n"
            f"<meta name=\"description\" content=\"Agent Studio and mini-swe-agent evaluated on LegalBench-RAG-mini ({total} questions) "
            "with the same open-weight models: precision and recall from the authors' scorer, per-question results and side-by-side replays.\">\n"
            "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\"><link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>\n"
            "<link rel=\"stylesheet\" href=\"https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap\">\n"
            f"<style>{CSS}</style>\n</head>\n<body>{body}\n"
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
