"""Harness compatibility: does each model work in other common harness styles?

    cd ../hw1 && uv run python ../agent-studio/compat.py [--models a,b] [--harnesses ours,native,bash,react]

Four ways to let a model use tools, on the same 16 tasks (6 document, 4
terminal, 6 email questions) and the same tools:
  ours    our harness: <tool_call>{json}</tool_call> in plain text, with nudges,
          repairs, checker and compaction
  native  the provider's own tool-calling API (OpenAI-style `tools`), as used by
          the OpenAI SDK, LangGraph and most frameworks; a bare loop, no repairs
  bash    mini-swe-agent style: one ```bash block per reply, only a terminal
  react   classic ReAct text: "Action: <tool>" / "Action Input: {json}" lines
Every task is a fresh session, scored by the course's answer matcher. Writes
agent-studio/compat_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bakeoff  # registers open-model prices and sets up the harness path
from bakeoff import HW1, HERE, BackoffLM, run_task
from cs329z_hw1 import adapters, sandbox
from cs329z_hw1.llm import LM, OutputTruncated, _load_env
from cs329z_hw1.types import AgentConfig
from models import OPEN_MODELS, configure
from tests.helpers import contains_any

_load_env()
HARNESSES = ("ours", "native", "bash", "react")
CORE_TOOLS = ("search_emails", "read_email", "email_qa", "daily_digest", "search_docs", "read_doc", "run_terminal")
MAX_TURNS = 15
OBS_CHARS = 10_000
SYSTEM_BASE = ("You are the internal assistant of Cardinal Energy. Answer the user's question using the tools. "
               "Company documents (policies, handbook, announcements; a newer announcement can replace an older "
               "policy, so check dates) and an email archive from 2001 are available. Give a short, exact final answer.")


def pick_tasks() -> list[tuple[str, str, str, list[str]]]:
    fx = HW1 / "tests" / "fixtures"
    docs = json.loads((fx / "doc_questions.json").read_text())
    term = json.loads((fx / "terminal_questions.json").read_text())
    mail = json.loads((fx / "email_qa.json").read_text())
    out = [("doc", d["id"], d["question"], d["answers"]) for d in [docs[i] for i in (0, 4, 8, 11, 13, 16)]]
    out += [("terminal", t["id"], t["question"], t["answers"]) for t in [term[i] for i in (0, 1, 3, 5)]]
    out += [("email", q["id"], q["question"], q["answers"]) for q in [mail[i] for i in (0, 4, 9, 14, 19, 24)]]
    return out


def cut(text: str, n: int = OBS_CHARS) -> str:
    return text if len(text) <= n else text[: n // 2] + f"\n[... {len(text) - n} chars cut ...]\n" + text[-n // 2:]


def tool_session(model: str, salt: str):
    """Our session, used only as a source of the same tools (bound to an aux model)."""
    aux = BackoffLM(LM(model, tag=f"compat/{model}/aux", salt=salt))
    s = adapters.run_agent_session(BackoffLM(LM(model, tag=f"compat/{model}/tools", salt=salt)), None,
                                   AgentConfig(mode="auto", aux_lm=aux, context_budget=16_000))
    return s, aux


def run_tool(session, name: str, args: dict) -> str:
    if name not in CORE_TOOLS:
        return f"Unknown tool {name!r}. Available: {', '.join(CORE_TOOLS)}"
    res = session.registry.execute(name, args if isinstance(args, dict) else {})
    return cut(res.content if res.content.strip() else "(no output)")


# ------------------------------------------------------------------ native --

def run_native(model: str, question: str, salt: str) -> dict:
    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    session, aux = tool_session(model, salt)
    schemas = [s for s in session.registry.schemas() if s["name"] in CORE_TOOLS]
    tools = [{"type": "function", "function": s} for s in schemas]
    messages = [{"role": "system", "content": SYSTEM_BASE}, {"role": "user", "content": question}]
    p_in, _, p_out = OPEN_MODELS[model]["price"]
    cost, fmt_errors, calls = 0.0, 0, 0
    for _ in range(MAX_TURNS):
        resp = None
        for attempt in range(6):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages, tools=tools, tool_choice="auto", max_tokens=4096,
                    extra_body={"reasoning": {"effort": "low"}, "usage": {"include": True}, "seed": hash(salt) % 10**6})
                break
            except Exception as exc:  # retry credit/rate/server errors like the bake-off does
                if attempt == 5 or not BackoffLM.RETRY.search(str(exc)):
                    raise
                time.sleep(min(60, 4 * 2 ** attempt))
        u = resp.usage
        cost += getattr(u, "cost", None) or ((u.prompt_tokens * p_in + u.completion_tokens * p_out) / 1e6 if u else 0)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return {"answer": msg.content or "", "cost": cost + aux.cost_usd, "format_errors": fmt_errors, "calls": calls}
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in msg.tool_calls]})
        for c in msg.tool_calls:
            calls += 1
            try:
                args = json.loads(c.function.arguments or "{}")
            except ValueError:
                fmt_errors += 1
                out = "Error: the arguments were not valid JSON."
            else:
                out = run_tool(session, c.function.name, args)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
    return {"answer": "(ran out of turns)", "cost": cost + aux.cost_usd, "format_errors": fmt_errors, "calls": calls}


# ---------------------------------------------------------------- text loops --

def text_loop(model: str, question: str, salt: str, system: str, step) -> dict:
    """A generic text harness: `step(reply)` returns ("final", text) | ("obs", text) | ("error", text)."""
    lm = BackoffLM(LM(model, tag=f"compat/{model}/text", salt=salt))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    fmt_errors = consecutive = calls = 0
    for _ in range(MAX_TURNS):
        try:
            reply = lm(messages)
        except OutputTruncated as exc:
            reply = exc.text or ""
        kind, text = step(reply)
        if kind == "final":
            return {"answer": text, "lm": lm, "format_errors": fmt_errors, "calls": calls}
        messages.append({"role": "assistant", "content": reply})
        if kind == "error":
            fmt_errors += 1
            consecutive += 1
            if consecutive >= 3:
                return {"answer": "(three format errors in a row)", "lm": lm, "format_errors": fmt_errors, "calls": calls}
        else:
            consecutive = 0
            calls += 1
        messages.append({"role": "user", "content": text})
    return {"answer": "(ran out of turns)", "lm": lm, "format_errors": fmt_errors, "calls": calls}


BASH_SYSTEM = (SYSTEM_BASE + "\n\nYou work in a terminal. The working directory holds emails.jsonl (one JSON object per line: "
               "id, thread_id, reply_to, from, to, date, subject, body) and docs/ (the company documents as .md files).\n"
               "Each reply must contain EXACTLY ONE bash command in a ```bash code block, and you will see its output. "
               "Allowed programs include grep, sed, awk, wc, sort, uniq, head, tail, cut, python3 (use python3 -c '...'; "
               "no here-documents). When you know the answer, reply with a line 'FINAL ANSWER: <answer>' and no code block.")


def run_bash(model: str, question: str, salt: str) -> dict:
    ws = sandbox.make_workspace(Path(tempfile.mkdtemp(prefix="compat_bash_")))

    def step(reply: str):
        fin = re.search(r"FINAL ANSWER:\s*(.+)", reply, re.S)
        blocks = re.findall(r"```(?:bash|sh)?\s*\n(.*?)```", reply, re.S)
        if fin and not blocks:
            return "final", fin.group(1).strip()
        if len(blocks) != 1:
            return "error", (f"Format error: found {len(blocks)} bash blocks. Reply with exactly ONE ```bash block, "
                             "or 'FINAL ANSWER: ...' with no block.")
        r = sandbox.run_terminal(blocks[0].strip(), workspace=ws, timeout=20)
        if r.rejected:
            return "obs", f"<returncode>rejected</returncode>\n<output>{r.reason}</output>"
        out = cut((r.stdout or "") + (("\n" + r.stderr) if r.stderr else ""))
        return "obs", f"<returncode>{'timeout' if r.timed_out else r.exit_code}</returncode>\n<output>\n{out}\n</output>"

    res = text_loop(model, question, salt, BASH_SYSTEM, step)
    return {**res, "cost": res.pop("lm").cost_usd}


def run_react(model: str, question: str, salt: str) -> dict:
    session, aux = tool_session(model, salt)
    schemas = [s for s in session.registry.schemas() if s["name"] in CORE_TOOLS]
    tools_txt = "\n".join(f"- {s['name']}: {s['description']} Arguments (JSON): "
                          f"{json.dumps(s['parameters'].get('properties', {}))}" for s in schemas)
    system = (SYSTEM_BASE + f"\n\nYou have these tools:\n{tools_txt}\n\nUse this format:\n"
              "Thought: what to do next\nAction: the tool name\nAction Input: the arguments as a JSON object\n"
              "Then stop and wait; the result comes back as 'Observation: ...'. Repeat as needed.\n"
              "When you know the answer:\nThought: I know the answer\nFinal Answer: the answer")
    dec = json.JSONDecoder(strict=False)

    def step(reply: str):
        reply = reply.split("\nObservation:")[0]  # models sometimes invent the observation
        a = re.search(r"Action:\s*`?([\w-]+)`?\s*\n+\s*Action Input:\s*", reply)
        if a:
            try:
                args, _ = dec.raw_decode(reply, a.end())
            except ValueError:
                return "error", "Observation: Format error: 'Action Input' must be a JSON object, e.g. {\"query\": \"...\"}."
            return "obs", "Observation: " + run_tool(session, a.group(1), args)
        fin = re.search(r"Final Answer:\s*(.+)", reply, re.S)
        if fin:
            return "final", fin.group(1).strip()
        return "error", "Observation: Format error: write 'Action:' and 'Action Input:' lines, or 'Final Answer:'."

    res = text_loop(model, question, salt, system, step)
    return {**res, "cost": res.pop("lm").cost_usd + aux.cost_usd}


# --------------------------------------------------------------------- main --

def run_one(model: str, harness: str, task, salt: str) -> dict:
    kind, tid, question, answers = task
    t0 = time.time()
    try:
        if harness == "ours":
            rows, cost = run_task(model, kind, [(tid, question, answers)], salt=salt)
            res = {"answer": rows[0]["answer"], "cost": cost, "format_errors": rows[0]["errors"], "calls": None}
        else:
            res = {"native": run_native, "bash": run_bash, "react": run_react}[harness](model, question, salt)
    except Exception as exc:
        res = {"answer": f"ERROR {type(exc).__name__}: {str(exc)[:200]}", "cost": 0.0, "format_errors": 0, "calls": 0}
    return {"model": model, "harness": harness, "kind": kind, "id": tid, "ok": contains_any(res["answer"], answers),
            "answer": str(res["answer"])[:300], "cost": round(res["cost"], 6), "format_errors": res["format_errors"],
            "calls": res["calls"], "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(OPEN_MODELS))
    ap.add_argument("--harnesses", default=",".join(HARNESSES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--slice", type=int, default=None)
    args = ap.parse_args()
    salt = f"compat-{time.strftime('%Y%m%d-%H%M%S')}"
    tasks = pick_tasks()[: args.slice] if args.slice else pick_tasks()
    jobs = [(m, h, t) for m in args.models.split(",") for h in args.harnesses.split(",") for t in tasks]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda j: run_one(*j, salt), jobs))
    table = {}
    for r in rows:
        cell = table.setdefault(r["model"], {}).setdefault(r["harness"], {"ok": 0, "n": 0, "cost": 0.0, "fmt": 0, "errors": 0})
        cell["ok"] += r["ok"]; cell["n"] += 1; cell["cost"] += r["cost"]; cell["fmt"] += r["format_errors"] or 0
        cell["errors"] += r["answer"].startswith("ERROR")
    for m, cells in table.items():
        print(f"{OPEN_MODELS[m]['label']:24s} " + "  ".join(
            f"{h} {c['ok']:>2}/{c['n']} ${c['cost']:.3f}" + (f" ERR{c['errors']}" if c["errors"] else "") for h, c in cells.items()))
    out = HERE / ("compat_smoke.json" if args.slice else "compat_results.json")
    out.write_text(json.dumps({"tasks": [t[1] for t in tasks], "table": table, "rows": rows}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
