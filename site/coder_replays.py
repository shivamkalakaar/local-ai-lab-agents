"""Build the replay page for study S4: three coding-agent harnesses on Aider Polyglot with one model.

    python3 site/coder_replays.py [--summaries DIR] [--raw DIR] [--dataset DIR] [--out PATH]

Inputs (none of them is in this repository):
  --summaries  pairs/r1 folder of the full run: <lang>/<slug>/<harness>.json, one summary per session.
               Its grandparent holds config.json (the frozen protocol) and report-r1.json.
  --raw        local copy of the run folders named in each summary's "logs" field (events.jsonl or
               trajectory.json, proxy.jsonl, spec.json, score.log, score-tree.tar.gz).
  --dataset    checkout of the Aider Polyglot dataset at the run's commit, used to tell whether a
               session left the solution files unchanged.

The exercises are selected from the summaries by a fixed rule (see select()). The page embeds all data
as JSON and needs no network request. Before writing, user names, home and scratch paths are removed
from every string, and the build stops if any user name, user path or access token is left.
"""
from __future__ import annotations

import argparse
import difflib
import getpass
import html
import json
import os
import re
import shlex
import statistics
import tarfile
import time
from pathlib import Path

from lab_navigation import footer, navigation, stylesheet

ROOT = Path(__file__).resolve().parent.parent
SUMMARIES = ROOT.parent / "handoff" / "tasks" / "c1-results" / "views" / "full-all" / "pairs" / "r1"
RAW = Path.home() / "Library" / "Caches" / "Tinkering" / "local-coder-replays" / "raw"
DATASET = Path.home() / "Library" / "Caches" / "Tinkering" / "local-coder-replays" / "dataset"
OUT = ROOT / "docs" / "products" / "local-coder-replays.html"
REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"
PROTOCOL = f"{REPO}/blob/main/products/local-coder/bench/README.md"
GENERATED = ""  # date shown as "Data generated"; set with --generated when rebuilding from unchanged data (else today)

HARNESSES = [("local-coder", "Local Coder"), ("mini-swe-agent", "mini-swe-agent"), ("pi", "Pi")]
HK = [k for k, _ in HARNESSES]
LANGS = {"cpp": "C++", "go": "Go", "java": "Java", "javascript": "JavaScript", "python": "Python", "rust": "Rust"}
GROUPS = [("only", "Only Local Coder passed"), ("lcfail", "Local Coder failed, another harness passed"),
          ("all", "All three passed")]
PREVIEW, CAP, TAIL = 480, 2400, 500  # characters: shown at first, kept for "Show more", of which the end

REFS = {
    "aider2024": ("Aider", "2024", "Aider. 2024. o1 tops aider's new polyglot leaderboard. Blog post, December 21, 2024.",
                  "https://aider.chat/2024/12/21/polyglot.html"),
    "aiderbench": ("Aider-AI", "2024", "Aider-AI. polyglot-benchmark: Coding problems used in aider's polyglot benchmark. "
                   "GitHub repository.", "https://github.com/Aider-AI/polyglot-benchmark"),
    "pi": ("earendil-works", "2026", "earendil-works. pi: AI agent toolkit, including a coding agent CLI. GitHub repository, "
           "MIT license.", "https://github.com/earendil-works/pi"),
    "mini": ("SWE-agent team", "2026", "SWE-agent team. 2026. mini-swe-agent, version 2.4.6. GitHub repository, MIT license.",
             "https://github.com/SWE-agent/mini-swe-agent"),
    "llamacpp": ("ggml-org", "2023", "ggml-org. 2023. llama.cpp: LLM inference in C/C++. GitHub repository.",
                 "https://github.com/ggml-org/llama.cpp"),
}

# ---------------------------------------------------------------- removing user names and paths
# Same rules as the scrubber in agent-studio/harness_benchmark/build_demo.py.

NAME = r"([^/\s\"'`<>|:;,(){}\[\]…]+)"
HOME_PATH = re.compile(r"/(?:Users|home/users)/" + NAME)  # macOS home, FarmShare home
SCRATCH_PATH = re.compile(r"/scratch/users/" + NAME)  # FarmShare scratch
# `ls -l` line: permissions, link count, owner, then group (or size, with ls -o). Also matches `tar -tv`.
LS_LINE = re.compile(r"(?m)^([-bcdlpsD][rwxsStT-]{9}[.+@]?\s+\d+\s+)(\S+)(\s+)(\S+)")
SYSTEM_NAMES = {"root", "nobody", "daemon", "bin", "sys", "adm", "wheel", "staff", "operator", "users",
                "user", "shared", "guest"}
TOKEN = re.compile(r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|"
                   r"github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|ak-[A-Za-z0-9]{20,})")
NAMES: set[str] = set()


def note_name(name: str) -> None:
    if len(name) >= 3 and not name.startswith(("$", "~", "_")) and not name.isdigit() and name.lower() not in SYSTEM_NAMES:
        NAMES.add(name)


def _home(m):
    note_name(m.group(1))
    return "$HOME" if m.group(1) not in SYSTEM_NAMES | {"Shared"} else m.group(0)


def _scratch(m):
    note_name(m.group(1))
    return "$SCRATCH"


def _ls(m):
    owner, group = m.group(2), m.group(4)
    # "use" or "us": an owner that was already replaced by "user" and then cut short by clip()
    if owner.lower() in SYSTEM_NAMES or owner.isdigit() or "user".startswith(owner.lower()):
        return m.group(0)
    note_name(owner)
    return m.group(1) + "user" + m.group(3) + ("user" if group == owner else group)


def scrub_paths(text):
    if not text or not isinstance(text, str):
        return text
    return LS_LINE.sub(_ls, SCRATCH_PATH.sub(_scratch, HOME_PATH.sub(_home, text)))


def name_pattern():
    names = sorted(NAMES, key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9])", re.I)


def scrub(obj, pat):
    if isinstance(obj, str):
        out = scrub_paths(obj)
        return pat.sub("user", out) if pat else out
    if isinstance(obj, list):
        return [scrub(x, pat) for x in obj]
    if isinstance(obj, dict):
        return {scrub(k, pat): scrub(v, pat) for k, v in obj.items()}
    return obj


def collect_names(obj) -> None:
    if isinstance(obj, str):
        scrub_paths(obj)
    elif isinstance(obj, list):
        for x in obj:
            collect_names(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect_names(k)
            collect_names(v)


def leftovers(text: str, pat) -> list[str]:
    found = [m.group(0) for r in (HOME_PATH, SCRATCH_PATH) for m in r.finditer(text)
             if not m.group(1).startswith("$") and m.group(1) not in SYSTEM_NAMES | {"Shared"}]
    if pat:
        found += [m.group(0) for m in pat.finditer(text)]
    found += [m.group(0)[:8] + "…" for m in TOKEN.finditer(text)]
    return found


# ---------------------------------------------------------------- helpers

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def esc(x) -> str:
    return html.escape(str(x))


def clip(text, preview=PREVIEW, cap=CAP, tail=TAIL):
    """(shown text, longer text or None). Paths are scrubbed first, so none is cut in half."""
    text = scrub_paths(ANSI.sub("", str(text or "")).strip())
    if len(text) <= preview + 40:
        return text, None
    short = text[:preview].rstrip() + " …"
    if len(text) <= cap:
        return short, text
    head = cap - tail
    end = text[-tail:].lstrip() if tail else ""
    return short, f"{text[:head].rstrip()}\n\n[… {len(text) - head - tail:,} characters not shown …]" + (f"\n\n{end}" if end else "")


def step(kind, body, label="", **extra):
    t, f = clip(body, **({"preview": 900, "cap": 6000, "tail": 0} if kind == "diff" else {}))
    s = {"k": kind, "t": t}
    if label:
        s["l"] = label
    if f:
        s["f"] = f
    s.update({k: v for k, v in extra.items() if v})
    return s


def proxy_rows(run: Path) -> list[dict]:
    path = run / "proxy.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("status") == 200]


class Replies:
    """Attaches output tokens, duration and the cut-off flag of each model reply (from the proxy log) to the
    first step that the reply produced."""

    def __init__(self, run: Path, max_tokens: int):
        self.rows, self.max_tokens, self.i, self.pending = proxy_rows(run), max_tokens, 0, None

    def start(self):
        row = self.rows[self.i] if self.i < len(self.rows) else None
        self.i += 1
        if row is None:
            self.pending = {"m": "reply interrupted by the session limit"}
            return
        tok = (row.get("usage") or {}).get("completion_tokens") or 0
        cut = row.get("finish_reason") == "length"
        self.pending = {"m": f"{tok:,} output tokens · {row.get('ms', 0) / 1000:.0f} s", "c": 1 if cut else 0}

    def attach(self, s):
        if self.pending:
            s.update({k: v for k, v in self.pending.items() if v})
            self.pending = None
        return s


def unwrap(cmd: str) -> str:
    """Pi's tool extension wraps each shell command as `python -P -m bench.execution <spec> '<cmd>'`."""
    if "bench.execution" in cmd:
        try:
            parts = shlex.split(cmd)
            i = parts.index("bench.execution")
            return parts[i + 2] if len(parts) > i + 2 else cmd
        except ValueError:
            return cmd
    return cmd


def call_text(name, args):
    args = args or {}
    if "cmd" in args and len(args) == 1:
        return args["cmd"]
    if "command" in args:
        return unwrap(str(args["command"]))
    if "content" in args and "path" in args:
        n = str(args["content"]).count("\n") + 1
        return f"{args['path']} ({n} lines)\n\n{args['content']}"
    if set(args) <= {"path", "start", "end", "offset", "limit"} and "path" in args:
        rest = ", ".join(f"{k} {v}" for k, v in args.items() if k != "path")
        return args["path"] + (f" ({rest})" if rest else "")
    return json.dumps(args, ensure_ascii=False, indent=1) if args else "(no arguments)"


def edit_diff(args):
    """Pi's edit tool as a unified diff of each replaced block."""
    out = []
    for e in args.get("edits") or [args]:
        old, new = str(e.get("oldText", e.get("old_text", ""))), str(e.get("newText", e.get("new_text", "")))
        out += list(difflib.unified_diff(old.splitlines(), new.splitlines(), args.get("path", ""), args.get("path", ""), lineterm=""))
    return "\n".join(out)


TIMEOUT_END = "The driver stopped the session at the 900-second limit."


# ---------------------------------------------------------------- one step list per harness

def lc_steps(run: Path, max_tokens: int):
    replies, steps = Replies(run, max_tokens), []
    think, text, last_diff, ended = [], [], None, None
    calls = {}

    def flush():
        nonlocal think, text
        if "".join(think).strip():
            steps.append(replies.attach(step("think", "".join(think), "reasoning")))
        if "".join(text).strip():
            steps.append(replies.attach(step("think", "".join(text), "message")))
        think, text = [], []

    for line in (run / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        t = e.get("type")
        if t == "thinking":
            think.append(e.get("text", ""))
            continue
        if t == "text":
            text.append(e.get("text", ""))
            continue
        if t == "context":
            flush()
            replies.start()
        elif t == "usage":
            flush()
        elif t == "tool_call":
            flush()
            calls[e.get("id")] = e.get("name")
            steps.append(replies.attach(step("call", call_text(e.get("name"), e.get("args")), e.get("name", ""))))
        elif t == "diff":
            last_diff = str(e.get("text") or "")
            steps.append(step("diff", last_diff, e.get("path", "")))
        elif t == "tool_result":
            flush()
            content = str(e.get("content") or "")
            if e.get("status") == "ok" and last_diff is not None and content.strip() == last_diff.strip():
                last_diff = None
                continue  # the diff step above shows the same text
            last_diff = None
            steps.append(replies.attach(step("result", content, f"{e.get('name') or calls.get(e.get('id'), 'tool')} · {e.get('status')}")))
        elif t in ("nudge", "compaction"):
            flush()
            steps.append(step("user", e.get("text") or e.get("content") or "", "harness message" if t == "nudge" else "context compaction"))
        elif t == "repaired":
            steps.append(step("user", f"The harness repaired a malformed call to {e.get('name')}.", "harness repair"))
        elif t == "end":
            flush()
            ended = e
    flush()
    if ended:
        steps.append(step("end", ended.get("text") or "", ended.get("status", "")))
    else:
        steps.append(step("end", TIMEOUT_END, "time limit"))
    return steps, replies


def mini_steps(run: Path, max_tokens: int):
    replies, steps = Replies(run, max_tokens), []
    traj = json.loads((run / "trajectory.json").read_text())
    msgs, ended = traj.get("messages", []), None

    def model_text(reasoning, content):
        if str(reasoning or "").strip():
            steps.append(replies.attach(step("think", reasoning, "reasoning")))
        if str(content or "").strip():
            steps.append(replies.attach(step("think", content, "message")))

    for i, m in enumerate(msgs):
        role, extra = m.get("role"), m.get("extra") or {}
        if role == "system" or (role == "user" and i <= 1):
            continue
        if role == "assistant":
            replies.start()
            model_text(m.get("reasoning_content"), m.get("content"))
            for a in extra.get("actions", []):
                steps.append(replies.attach(step("call", a.get("command", ""), "bash")))
        elif role == "tool":
            out = extra.get("raw_output")
            if out is None:
                out = m.get("content")
            steps.append(step("result", out, f"bash · exit {extra.get('returncode', '?')}"))
        elif role == "user" and extra.get("interrupt_type") == "FormatError":
            replies.start()
            try:
                msg = extra["response"]["choices"][0]["message"]
                model_text(msg.get("reasoning_content"), msg.get("content"))
            except (KeyError, IndexError, TypeError):
                pass
            steps.append(replies.attach(step("user", m.get("content"), "format error")))
        elif role == "user":
            steps.append(step("user", m.get("content"), "harness message"))
        elif role == "exit":
            ended = extra.get("exit_status") or m.get("content")
            steps.append(step("end", extra.get("submission") or "", str(ended)))
    if ended is None:
        steps.append(step("end", TIMEOUT_END, "time limit"))
    return steps, replies


def pi_steps(run: Path, max_tokens: int):
    replies, steps = Replies(run, max_tokens), []
    users, last, ended = 0, None, False
    for line in (run / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        t = e.get("type")
        if t == "message_end":
            msg = e.get("message") or {}
            role = msg.get("role")
            if role == "assistant":
                replies.start()
                last = msg
                cut = msg.get("stopReason") == "length"
                for item in msg.get("content") or []:
                    kind = item.get("type")
                    if kind == "thinking" and str(item.get("thinking") or "").strip():
                        steps.append(replies.attach(step("think", item["thinking"], "reasoning")))
                    elif kind == "text" and str(item.get("text") or "").strip():
                        steps.append(replies.attach(step("think", item["text"], "message")))
                    elif kind == "toolCall":
                        name, args = item.get("name", ""), item.get("arguments") or {}
                        if name == "edit":
                            steps.append(replies.attach(step("call", args.get("path", ""), "edit")))
                            steps.append(step("diff", edit_diff(args), args.get("path", "")))
                        else:
                            steps.append(replies.attach(step("call", call_text(name, args), name)))
                if replies.pending:  # a reply with no content at all
                    steps.append(replies.attach(step("think", "(empty reply)", "reasoning")))
                if cut and steps and steps[-1]["k"] == "think":
                    steps[-1]["c"] = 1
            elif role == "toolResult":
                body = "\n".join(c.get("text", "") for c in msg.get("content") or [] if c.get("type") == "text")
                steps.append(step("result", body, f"{msg.get('toolName', 'tool')} · {'error' if msg.get('isError') else 'ok'}"))
            elif role == "user":
                users += 1
                if users > 1:
                    body = "\n".join(c.get("text", "") for c in msg.get("content") or [] if c.get("type") == "text")
                    steps.append(step("user", body, "harness message"))
        elif t == "agent_end":
            ended = True
    if ended:
        reason = (last or {}).get("stopReason")
        if reason == "length":
            steps.append(step("end", f"The last reply reached the {max_tokens:,}-token output limit without a tool call. "
                                     "Pi ended the session.", "output limit"))
        else:
            steps.append(step("end", "The last reply contained no tool call. Pi ended the session.", "final reply"))
    else:
        steps.append(step("end", TIMEOUT_END, "time limit"))
    return steps, replies


BUILDERS = {"local-coder": lc_steps, "mini-swe-agent": mini_steps, "pi": pi_steps}

# ---------------------------------------------------------------- scoring details

BOILERPLATE = re.compile(r"Deprecated Gradle features|--warning-mode all|For more on this, please refer|actionable task|"
                         r"^\* Try:|Run with --(?:scan|stacktrace|info|debug)|Get more help at|^Snapshots:|^Time:|"
                         r"Ran all test suites|Test results written to|^BUILD (?:FAILED|SUCCESSFUL) in")


def go_text(text: str) -> str:
    out = []
    for line in text.splitlines():
        if line.startswith("{"):
            try:
                out.append(json.loads(line).get("Output", ""))
                continue
            except ValueError:
                pass
        out.append(line + "\n")
    return "".join(out)


def tail_excerpt(lang: str, tail: str, lines=7, width=160, chars=600) -> str:
    text = ANSI.sub("", tail or "")
    if lang == "go":
        text = go_text(text)
    keep = [ln.rstrip() for ln in text.splitlines() if ln.strip() and not BOILERPLATE.search(ln.strip())
            and not re.match(r"\s*=== (?:RUN|PAUSE|CONT|NAME)\b", ln)]
    keep = [ln if len(ln) <= width else ln[: width - 1] + "…" for ln in keep[-lines:]]
    out = "\n".join(keep)
    return out if len(out) <= chars else "…" + out[-chars:]


def tests_passed(lang: str, log: str, ref: int, passed: bool):
    """(tests passed or None if the output does not say, build failed). The total is the reference count."""
    if passed:
        return ref, False
    t = ANSI.sub("", log or "")
    if lang == "python":
        summ = [ln for ln in t.splitlines() if re.search(r"\b\d+ (?:passed|failed|errors?)\b", ln) and " in " in ln]
        if summ:
            p = re.search(r"(\d+) passed", summ[-1])
            return (int(p.group(1)) if p else 0), bool(re.search(r"\berrors?\b", summ[-1]) and not p and "failed" not in summ[-1])
        return 0, True
    if lang == "javascript":
        m = re.findall(r"^Tests:\s+(.*)$", t, re.M)
        if m:
            p = re.search(r"(\d+) passed", m[-1])
            return (int(p.group(1)) if p else 0), False
        return 0, True
    if lang == "java":
        m = re.findall(r"(\d+) tests? completed(?:, (\d+) failed)?", t)
        if m:
            done, failed = m[-1]
            return int(done) - int(failed or 0), False
        return 0, bool(re.search(r"compile\w*Java\b.*FAILED|Compilation failed|error: ", t))
    if lang == "rust":
        m = re.findall(r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed;", t, re.M)
        if m:
            return sum(int(p) for p, _ in m), False
        return 0, "could not compile" in t or "error[" in t
    if lang == "go":
        events = []
        for line in t.splitlines():
            if line.startswith("{"):
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
        if "[build failed]" in t or "[setup failed]" in t:
            return 0, True
        return sum(1 for e in events if e.get("Test") and e.get("Action") == "pass"), False
    if lang == "cpp":  # Catch writes its counts to an XML file, so the log shows only build errors
        if re.search(r"\berror\b", t):
            return 0, True
        return None, False
    return None, False


def solution_unchanged(run: Path, lang: str, slug: str, task: str, dataset: Path):
    m = re.search(r"^Solution files: (.+)\.$", task, re.M)
    tree = run / "score-tree.tar.gz"
    if not m or not tree.exists() or not dataset.exists():
        return None
    files = [f.strip() for f in m.group(1).split(",")]
    with tarfile.open(tree) as tf:
        for f in files:
            try:
                got = tf.extractfile(f"{slug}/{f}").read()
            except (KeyError, AttributeError):
                return False
            orig = dataset / lang / "exercises" / "practice" / slug / f
            if not orig.exists() or orig.read_bytes() != got:
                return False
    return True


def end_text(h: str, s: dict, steps: list) -> str:
    st = s.get("status")
    if s.get("timed_out"):
        return "Stopped by the 900-second session limit."
    if h == "local-coder":
        return {"done": "Finished with a final message.",
                "unverified": "Finished with a final message; the harness had not recorded a test run on the final files.",
                "tests_failed": "Finished with a final message after a failing test run.",
                "length": "Stopped: a reply reached the output limit and was discarded.",
                "malformed": "Stopped after three consecutive malformed replies."}.get(st, f"Ended with status {st}.")
    if h == "mini-swe-agent":
        return {"Submitted": "Submitted with the completion command.",
                "RepeatedFormatError": "Stopped after three consecutive format errors."}.get(st, f"Ended with status {st}.")
    last = steps[-1]["l"] if steps else ""
    return ("Ended: the last reply reached the output limit without a tool call." if last == "output limit"
            else "Ended: the last reply contained no tool call.")


def category(s: dict) -> str:
    if s.get("pass"):
        return "passed"
    if s.get("timed_out"):
        return "timeout"
    if s.get("status") == "RepeatedFormatError":
        return "format"
    return "failed"


# ---------------------------------------------------------------- selection and data

def load(summaries: Path) -> dict:
    rows = {}
    for d in sorted(p for p in summaries.glob("*/*") if p.is_dir()):
        files = {h: d / f"{h}.json" for h in HK}
        if all(f.exists() for f in files.values()):
            rows[f"{d.parent.name}/{d.name}"] = {h: json.loads(f.read_text()) for h, f in files.items()}
    return rows


def pattern(r) -> tuple:
    return tuple(int(bool(r[h]["pass"])) for h in HK)


def select(rows: dict) -> list[tuple[str, str]]:
    """(a) every exercise that only Local Coder passed; (b) every exercise that Local Coder failed and at least one
    other harness passed; (c) three exercises that all three passed, at most one per language, with the shortest
    combined session time of the three harnesses."""
    only = sorted(e for e, r in rows.items() if pattern(r) == (1, 0, 0))
    lcfail = sorted(e for e, r in rows.items() if pattern(r)[0] == 0 and any(pattern(r)[1:]))
    allp, langs = [], set()
    for e in sorted((e for e, r in rows.items() if all(pattern(r))), key=lambda e: (sum(rows[e][h]["wall_s"] for h in HK), e)):
        lang = e.split("/")[0]
        if lang not in langs:
            allp.append(e)
            langs.add(lang)
        if len(allp) == 3:
            break
    return [(e, "only") for e in only] + [(e, "lcfail") for e in lcfail] + [(e, "all") for e in sorted(allp)]


def build_data(rows, selected, raw: Path, dataset: Path, protocol: dict):
    max_tokens = protocol["proxy"]["max_tokens"]
    exercises = []
    for ex, group in selected:
        lang, slug = ex.split("/")
        lanes, task = {}, None
        for h in HK:
            s = rows[ex][h]
            run = raw / s["logs"]
            if not run.exists():
                raise SystemExit(f"missing run folder for {ex} {h}: copy it to {raw} first")
            spec = json.loads((run / "spec.json").read_text())
            if task is None:
                task = spec["task"]
            elif spec["task"] != task:
                raise SystemExit(f"{ex}: the harnesses received different task prompts")
            steps, replies = BUILDERS[h](run, max_tokens)
            log = (run / "score.log").read_text(errors="replace") if (run / "score.log").exists() else s.get("score_tail", "")
            tp, build = tests_passed(lang, log, s["reference_tests"], bool(s["pass"]))
            cut_rows = [r for r in replies.rows if r.get("finish_reason") == "length"]
            lanes[h] = {
                "steps": steps, "pass": bool(s["pass"]), "cat": category(s), "status": s.get("status"),
                "end_text": end_text(h, s, steps), "timed_out": bool(s.get("timed_out")),
                "calls": s["calls"], "wall": round(s["wall_s"]), "malformed": s.get("malformed") or 0,
                "tp": None if tp is None else min(tp, s["reference_tests"]), "tt": s["reference_tests"], "build": build,
                "tail": tail_excerpt(lang, s.get("score_tail", "")),
                "unchanged": solution_unchanged(run, lang, slug, task, dataset),
                "cut": len(cut_rows), "cut_s": round(sum(r.get("ms", 0) for r in cut_rows) / 1000),
                "replies": len(replies.rows),
            }
        exercises.append({"id": ex, "lang": lang, "group": group, "task": task, "lanes": lanes})
    return exercises


# ---------------------------------------------------------------- prose computed from the data

def nword(n) -> str:
    return {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
            9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}.get(n, str(n))


def observations(exs, max_tokens) -> str:
    only = [e for e in exs if e["group"] == "only"]
    lcf = [e for e in exs if e["group"] == "lcfail"]
    n = len(only)
    if not n:
        return ""
    lane = lambda e, h: e["lanes"][h]
    unchanged = {h: sum(1 for e in only if lane(e, h)["unchanged"]) for h in HK}
    hit = {h: sum(1 for e in only if lane(e, h)["cut"]) for h in HK}
    pi_end = sum(1 for e in only if lane(e, "pi")["steps"][-1]["l"] == "output limit")
    mini_fmt = sum(1 for e in only if lane(e, "mini-swe-agent")["cat"] == "format")
    mini_to = sum(1 for e in only if lane(e, "mini-swe-agent")["cat"] == "timeout")
    mini_cut_s = sum(lane(e, "mini-swe-agent")["cut_s"] for e in only)
    mini_wall = sum(lane(e, "mini-swe-agent")["wall"] for e in only)
    nudged = [e for e in only if any(s["k"] == "user" and s["t"].startswith("Stop thinking") for s in lane(e, "local-coder")["steps"])]
    nudged_pass = sum(1 for e in nudged if lane(e, "local-coder")["pass"])
    durations = []
    for e in exs:
        for h in HK:
            for s in lane(e, h)["steps"]:
                if s.get("c") and s.get("m") and " s" in s["m"]:
                    durations.append(float(s["m"].split("·")[-1].strip().rstrip(" s")))
    lo, hi, med = (min(durations), max(durations), statistics.median(durations)) if durations else (0, 0, 0)
    lc_len = [e for e in lcf if lane(e, "local-coder")["status"] == "length"]
    lc_len_unch = sum(1 for e in lc_len if lane(e, "local-coder")["unchanged"])
    lc_to_ex = [e for e in lcf if lane(e, "local-coder")["timed_out"]]
    lc_to = [e["id"] for e in lc_to_ex]
    others = ", ".join(f"<code>{esc(e['id'])}</code>" for e in lcf)
    of = lambda k: f"all {n}" if k == n else f"{k} of the {n}"
    if unchanged["mini-swe-agent"] == unchanged["pi"]:
        both = f"both mini-swe-agent and Pi left the solution files unchanged from the original stub in {of(unchanged['pi'])} sessions"
    else:
        both = (f"mini-swe-agent left the solution files unchanged from the original stub in {of(unchanged['mini-swe-agent'])} "
                f"sessions and Pi in {of(unchanged['pi'])}")
    nudge_res = "all passed" if nudged_pass == len(nudged) else f"{nudged_pass} passed"
    key = ('<ul class="points">'
           f"<li><b>Stub left unchanged.</b> In the {n} exercises that only Local Coder passed, {both}.</li>"
           f"<li><b>Cut-off replies.</b> A reply that reaches the {max_tokens:,}-token output limit before it contains a complete tool call "
           f"is <i>cut off</i>, in most cases during reasoning. At least one occurred in {hit['local-coder']} of the {n} Local Coder sessions, "
           f"{hit['mini-swe-agent']} mini-swe-agent sessions and {hit['pi']} Pi sessions.</li>"
           f"<li><b>Time cost.</b> A cut-off reply took {lo:.0f} to {hi:.0f} s (median {med:.0f} s) of the 900-second session, "
           f"across all sessions on this page.</li></ul>")
    cards = ('<h3 class="sub-h">Response to a cut-off reply</h3><div class="compare">'
             f'<article class="h0"><h3><a href="local-coder.html">Local Coder</a></h3><p>Discards the first cut-off reply, sends '
             f'<q>Stop thinking; take the next action.</q> and continues.</p><ul class="points"><li>Applied in {len(nudged)} of {n} sessions; '
             f'{nudge_res}.</li></ul></article>'
             f'<article class="h1"><h3><a href="{REFS["mini"][3]}">mini-swe-agent</a></h3><p>Replies with a format-error message that requests '
             f'a shorter reply with one tool call; stops after three consecutive format errors.</p><ul class="points">'
             f'<li>{nword(mini_fmt).capitalize()} sessions stopped on format errors; {nword(mini_to)} reached the time limit.</li>'
             f'<li>Cut-off replies took {100 * mini_cut_s / mini_wall:.0f}% of session time.</li></ul></article>'
             f'<article class="h2"><h3><a href="{REFS["pi"][3]}">Pi</a></h3><p>Ends the session when a reply contains no tool call.</p>'
             f'<ul class="points"><li>Ended at the first cut-off reply in {of(pi_end)} sessions.</li></ul></article></div>')
    p3 = ""
    if lcf:
        p3 = (f"<p class=\"obs-note\"><b>Opposite case.</b> Local Coder failed {nword(len(lcf))} exercises that another harness passed ({others}). "
              f"In {nword(len(lc_len))} of them, it ended the session at a cut-off reply that its rule does not retry (a second cut-off reply, "
              f"or one that already contained text or the start of a tool call); the solution files were unchanged in "
              f"{'all ' + nword(lc_len_unch) if lc_len_unch == len(lc_len) else nword(lc_len_unch)} of these sessions."
              + (f" In <code>{esc(lc_to[0])}</code>, Local Coder modified the solution but reached the time limit; its final "
                 f"code passed {lane(lc_to_ex[0], 'local-coder')['tp']} of the {lane(lc_to_ex[0], 'local-coder')['tt']} tests."
                 if len(lc_to) == 1 and lane(lc_to_ex[0], 'local-coder')['tp'] is not None else "")
              + "</p>")
    concl = ("<p class=\"obs-note\"><b>Interpretation.</b> On these exercises, the outcome appears to depend less on the code the model wrote "
             "than on whether it wrote any code before the session ended, which depended on how the harness handled cut-off replies.</p>")
    return key + cards + p3 + concl


def citep(*keys) -> str:
    return "(" + "; ".join(f'<a href="#ref-{k}">{REFS[k][0]}, {REFS[k][1]}</a>' for k in keys) + ")"


def references_html() -> str:
    return ('<ul class="bib">' + "".join(
        f'<li id="ref-{k}">{entry} <a href="{url}">{esc(url)}</a></li>' for k, (_, _, entry, url) in
        sorted(REFS.items(), key=lambda kv: kv[1][2])) + "</ul>")


def cell(h, x) -> str:
    label = {"passed": "Passed", "failed": "Failed", "timeout": "Time limit", "format": "Format errors"}[x["cat"]]
    note = " (at time limit)" if x["cat"] == "passed" and x["timed_out"] else ""
    return (f'<td class="oc-cell" data-h="{h}" data-label="{dict(HARNESSES)[h]}" data-pass="{int(x["pass"])}" data-calls="{x["calls"]}" data-wall="{x["wall"]}">'
            f'<span class="oc {x["cat"]}">{label}{note}</span><span class="oc-sub">{x["calls"]} calls · {x["wall"]} s</span></td>')


def exercise_table(exs) -> str:
    head = ("<thead><tr><th scope=\"col\">Exercise</th><th scope=\"col\">Group</th>"
            + "".join(f'<th scope="col"><span class="sw h{i}"></span>{esc(n)}</th>' for i, (_, n) in enumerate(HARNESSES))
            + "</tr></thead>")
    short = {"only": "Only Local Coder passed", "lcfail": "Local Coder failed", "all": "All passed"}
    body = []
    for e in exs:
        body.append(f'<tr data-ex="{esc(e["id"])}"><th scope="row"><button type="button" class="exbtn" data-ex="{esc(e["id"])}">'
                    f'{esc(e["id"])}</button></th><td class="grp">{short[e["group"]]}</td>'
                    + "".join(cell(h, e["lanes"][h]) for h in HK) + "</tr>")
    return f'<div class="tbl"><table class="ex">{head}<tbody>{"".join(body)}</tbody></table></div>'


def pattern_table(rows, selected) -> str:
    counts = {}
    for r in rows.values():
        counts[pattern(r)] = counts.get(pattern(r), 0) + 1
    chosen = {}
    for e, _ in selected:
        p = pattern(rows[e])
        chosen[p] = chosen.get(p, 0) + 1
    mark = lambda v: "passed" if v else "failed"
    body = "".join(
        f"<tr><td>{mark(p[0])}</td><td>{mark(p[1])}</td><td>{mark(p[2])}</td><td class=\"num\">{c}</td>"
        f"<td class=\"num\">{chosen.get(p, 0)}</td></tr>"
        for p, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    total = sum(counts.values())
    return ('<div class="tbl"><table class="pat"><thead><tr><th scope="col">Local Coder</th><th scope="col">mini-swe-agent</th>'
            '<th scope="col">Pi</th><th scope="col" class="num">Exercises</th><th scope="col" class="num">On this page</th></tr></thead>'
            f'<tbody>{body}<tr class="tot"><td colspan="3">Total</td><td class="num">{total}</td><td class="num">{len(selected)}</td></tr></tbody></table></div>')


# ---------------------------------------------------------------- page

CSS = """
:root{--h0:var(--wine);--h1:#1d6a85;--h2:#8a6100;--ok:#2d6a30;--bad:#a3322b;--warn:#8a5a00;--fmt:#6a3d8f;
--add-bg:#e3f0df;--add-fg:#1f5a22;--del-bg:#f7e2df;--del-fg:#8f2a23;--hunk:#575350;--mono:var(--lab-mono)}
@media (prefers-color-scheme:dark){:root{--h1:#7cc5e0;--h2:#e2b650;--ok:#8fd18f;--bad:#f2a199;--warn:#e8c06a;--fmt:#c9a6ef;
--add-bg:#1a2c1b;--add-fg:#a9dca9;--del-bg:#3a1d1b;--del-fg:#f2b3ad;--hunk:#bcb6b1}}
html{background:var(--paper)}
.rp h2{font-size:var(--fs-section);margin:0 0 14px}
.rp h3{font-size:1.25rem;margin:22px 0 8px}
.rp p{max-width:78ch;margin:0 0 14px}.rp p:last-child{margin-bottom:0}
.rp section>.w{border-top:1px solid var(--line);padding-block:48px}
.mast .links-row{margin-top:20px}
code,pre{font-family:var(--mono)}code{font-size:.9em;overflow-wrap:anywhere}
.caption{font-size:.9rem;color:var(--muted);margin:18px 0 8px;max-width:82ch}.caption b{color:var(--ink)}
.tbl{overflow-x:auto;border:1px solid var(--line);background:var(--surface);margin:8px 0 6px;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
thead th{font:650 .72rem/1.4 var(--sans);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);white-space:nowrap}
tbody tr:last-child>*{border-bottom:0}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.pat{max-width:640px}.pat tr.tot td{font-weight:650;border-top:1px solid var(--line)}
.ex{min-width:700px}.ex tbody tr{cursor:pointer}.ex tbody tr:hover,.ex tbody tr[aria-current="true"]{background:var(--tint)}
.ex th[scope=row]{font-weight:400;white-space:nowrap}
.exbtn{font:600 .9rem var(--mono);color:var(--wine);background:none;border:0;padding:0;cursor:pointer;text-align:left}
.exbtn:focus-visible{outline:2px solid var(--wine);outline-offset:3px}
.ex .grp{color:var(--muted);font-size:.85rem;white-space:nowrap}
.oc-cell .oc-sub{display:block;font-size:.8rem;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.oc{font-weight:650;white-space:nowrap}.oc::before{content:"";display:inline-block;width:.6em;height:.6em;border-radius:50%;margin-right:.4em;vertical-align:.05em;background:currentColor}
.oc.passed{color:var(--ok)}.oc.failed{color:var(--bad)}.oc.timeout{color:var(--warn)}.oc.format{color:var(--fmt)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:0}
.sw.h0{background:var(--h0)}.sw.h1{background:var(--h1)}.sw.h2{background:var(--h2)}
.bib{list-style:none;padding:0;margin:0}.bib li{padding-left:1.6em;text-indent:-1.6em;margin:0 0 8px;font-size:.92rem;max-width:90ch;overflow-wrap:anywhere}
/* viewer */
.rv-bar{display:flex;flex-wrap:wrap;gap:10px 12px;align-items:center;margin:6px 0 14px}
.rv-bar label{font-weight:650;font-size:.9rem}
.rv-bar select{font:inherit;font-size:.95rem;padding:7px 10px;border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:var(--radius);max-width:100%}
.rv-bar button{font:inherit;font-size:.9rem;padding:7px 12px;border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:var(--radius);cursor:pointer}
.rv-bar button:hover{border-color:var(--wine)}.rv-bar button:focus-visible,.rv-bar select:focus-visible{outline:2px solid var(--wine);outline-offset:2px}
.rv-head{background:var(--surface);border:1px solid var(--line);padding:12px 16px;margin-bottom:12px}
.rv-head .kind{font:650 .72rem/1.5 var(--sans);text-transform:uppercase;letter-spacing:.1em;color:var(--wine)}
.rv-head h3{font:600 1.15rem var(--mono);margin:2px 0 6px}
.rv-head details{margin-top:6px;font-size:.9rem}.rv-head summary{cursor:pointer;color:var(--wine)}
.rv-head pre{white-space:pre-wrap;max-height:340px;overflow:auto;font-size:.8rem;line-height:1.5;background:var(--tint);padding:10px 12px;margin:8px 0 0}
.lanes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;align-items:start}
.lane{background:var(--surface);border:1px solid var(--line);border-top:4px solid var(--hc);min-width:0;display:flex;flex-direction:column}
.lane.h0{--hc:var(--h0)}.lane.h1{--hc:var(--h1)}.lane.h2{--hc:var(--h2)}
.lane>header{display:flex;justify-content:space-between;align-items:baseline;gap:8px;padding:10px 12px;border-bottom:1px solid var(--line)}
.lane>header b{font:400 1.2rem var(--serif)}.lane>header .stat{font-size:.78rem;color:var(--muted);text-align:right}
.steps{list-style:none;margin:0;padding:8px;display:flex;flex-direction:column;gap:6px;max-height:660px;overflow:auto;border-bottom:1px solid var(--line)}
.step{border:1px solid var(--line);padding:6px 9px;font-size:.84rem;line-height:1.5;overflow-wrap:anywhere;background:var(--paper)}
.step .lbl{display:flex;flex-wrap:wrap;gap:2px 8px;align-items:baseline;font:650 .68rem/1.5 var(--sans);text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin-bottom:2px}
.step .meta{font-weight:400;text-transform:none;letter-spacing:0;font-variant-numeric:tabular-nums}
.step .cut{font-weight:650;text-transform:none;letter-spacing:0;color:var(--bad)}
.step .txt{white-space:pre-wrap}
.step pre{margin:0;white-space:pre-wrap;word-break:break-word;font-size:.78rem;line-height:1.5}
.step.think{border-left:3px solid var(--hc)}.step.think .txt{color:var(--muted)}
.step.call{background:var(--tint);border-color:transparent}
.step.user{border-style:dashed}
.step.end{border-color:var(--hc);font-weight:500}
.step.iscut{border-left-color:var(--bad)}
.diff span{display:block}.diff .da{background:var(--add-bg);color:var(--add-fg)}.diff .dd{background:var(--del-bg);color:var(--del-fg)}.diff .dh{color:var(--hunk);font-weight:600}
button.more{margin-top:4px;font:inherit;font-size:.78rem;color:var(--wine);background:none;border:0;padding:2px 0;cursor:pointer;text-decoration:underline;text-underline-offset:.2em}
button.more:focus-visible{outline:2px solid var(--wine);outline-offset:2px}
.tp{padding:10px 12px;font-size:.86rem}
.tp h4{margin:0 0 6px;font:650 .72rem/1.5 var(--sans);text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.tp .oc{font-size:1rem}
.tp dl{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;margin:8px 0}.tp dt{color:var(--muted)}.tp dd{margin:0;font-variant-numeric:tabular-nums}
.tp pre{margin:6px 0 0;white-space:pre-wrap;word-break:break-word;font-size:.74rem;line-height:1.45;background:var(--tint);padding:8px 10px;max-height:220px;overflow:auto}
.note{color:var(--muted);font-size:.85rem}
.rp .points{max-width:82ch}.obs-note{margin-top:14px!important}.sub-h{margin-top:26px!important}
.compare article.h1{border-top-color:var(--h1)}.compare article.h2{border-top-color:var(--h2)}
.compare article>p{color:var(--muted);margin:0}
@media(max-width:960px){.lanes{grid-template-columns:1fr}.steps{max-height:520px}}
.pat th{white-space:normal}
@media(max-width:720px){.rp h2{font-size:var(--fs-section)}
.pat th,.pat td{padding:7px 7px}.pat{font-size:.85rem}
.ex{min-width:0}.ex thead{display:none}.ex tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border-bottom:1px solid var(--line)}
.ex tbody tr>*{border-bottom:0;padding:6px 10px}.ex th[scope=row]{grid-column:1/-1;padding-top:10px}.ex .grp{grid-column:1/-1;padding-top:0}
.ex .oc-cell::before{content:attr(data-label);display:block;font:650 .66rem/1.4 var(--sans);text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.ex .oc-cell .oc{white-space:normal}}
"""

# Opens a closed <details> section when a link targets it or an element inside it (citations, "Setup" link).
OPEN_DETAILS = ("function openTarget(){var id=decodeURIComponent(location.hash.slice(1));var el=id&&document.getElementById(id);"
                "if(!el)return;var d=el.closest('details');if(d&&!d.open){d.open=true;el.scrollIntoView();}}"
                "addEventListener('hashchange',openTarget);openTarget();")

JS = r"""
const D = JSON.parse(document.getElementById('replay-data').textContent);
const HS = D.harnesses, HK = HS.map(h => h.key);
const EX = Object.fromEntries(D.exercises.map(e => [e.id, e]));
const IDS = D.exercises.map(e => e.id);
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const CAT = {passed: 'Passed', failed: 'Failed', timeout: 'Time limit', format: 'Stopped on format errors'};
const KIND = {user: 'Harness message', think: 'Model', call: 'Tool call', result: 'Tool result', diff: 'Diff', end: 'Session end'};
const GROUP = Object.fromEntries(D.groups);
let cur = null;
function diffHtml(t){ return t.split('\n').map(l => {
  const c = /^(\+\+\+|---|@@)/.test(l) ? 'dh' : l[0] === '+' ? 'da' : l[0] === '-' ? 'dd' : '';
  return '<span' + (c ? ' class="' + c + '"' : '') + '>' + (esc(l) || ' ') + '</span>'; }).join(''); }
function bodyHtml(s, full){ const t = full && s.f ? s.f : s.t;
  if (s.k === 'diff') return '<pre class="diff">' + diffHtml(t) + '</pre>';
  if (s.k === 'call' || s.k === 'result') return '<pre>' + esc(t) + '</pre>';
  return '<div class="txt">' + esc(t) + '</div>'; }
function stepHtml(s, i){
  const lbl = KIND[s.k] + (s.l ? ' · ' + s.l : '');
  return '<li class="step ' + s.k + (s.c ? ' iscut' : '') + '" data-i="' + i + '"><div class="lbl"><span>' + esc(lbl) + '</span>' +
    (s.m ? '<span class="meta">' + esc(s.m) + '</span>' : '') + (s.c ? '<span class="cut">cut off at the output limit</span>' : '') + '</div>' +
    '<div class="bd">' + bodyHtml(s, false) + '</div>' +
    (s.f ? '<button class="more" type="button" aria-expanded="false">Show more</button>' : '') + '</li>'; }
function panel(x){
  const tests = x.tp == null ? 'not reported in the scorer output' : x.tp + ' of ' + x.tt + (x.build ? ' (build failed)' : '');
  const files = x.unchanged == null ? 'not checked' : x.unchanged ? 'unchanged from the stub' : 'modified';
  return '<div class="tp"><h4>Independent test run</h4><span class="oc ' + x.cat + '">' + CAT[x.cat] + '</span>' +
    (x.cat === 'passed' && x.timed_out ? ' <span class="note">(the session reached the time limit; the files were scored as left)</span>' : '') +
    '<dl><dt>Tests passed</dt><dd>' + tests + '</dd><dt>Time</dt><dd>' + x.wall + ' s</dd><dt>Model calls</dt><dd>' + x.calls +
    (x.cut ? ' (' + x.cut + ' cut off)' : '') + '</dd><dt>Solution files</dt><dd>' + files + '</dd><dt>Session end</dt><dd>' + esc(x.end_text) + '</dd></dl>' +
    (x.tail ? '<pre aria-label="Last lines of the scorer output">' + esc(x.tail) + '</pre>' : '') + '</div>'; }
function laneHtml(h, i, x){
  return '<section class="lane h' + i + '" aria-label="' + esc(h.name) + '"><header><b>' + esc(h.name) + '</b><span class="stat">' +
    x.steps.length + ' steps</span></header><ol class="steps" data-h="' + h.key + '">' + x.steps.map(stepHtml).join('') + '</ol>' + panel(x) + '</section>'; }
function render(id, scroll){
  const e = EX[id]; if (!e) return; cur = id;
  $('#rv-ex').value = id;
  $('#rv-head').innerHTML = '<span class="kind">' + esc(GROUP[e.group]) + ' · ' + esc(D.langs[e.lang]) + '</span><h3>' + esc(e.id) + '</h3>' +
    '<details><summary>Task prompt (identical for the three harnesses)</summary><pre>' + esc(e.task) + '</pre></details>';
  $('#lanes').innerHTML = HS.map((h, i) => laneHtml(h, i, e.lanes[h.key])).join('');
  document.querySelectorAll('.tp pre').forEach(p => { p.scrollTop = p.scrollHeight; });
  document.querySelectorAll('.ex tbody tr').forEach(r => r.setAttribute('aria-current', r.dataset.ex === id));
  const k = IDS.indexOf(id); $('#rv-prev').disabled = k <= 0; $('#rv-next').disabled = k >= IDS.length - 1;
  history.replaceState(null, '', '#ex=' + encodeURIComponent(id));
  if (scroll) document.getElementById('viewer').scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
}
function init(){
  const sel = $('#rv-ex');
  D.groups.forEach(([g, label]) => { const og = document.createElement('optgroup'); og.label = label;
    D.exercises.filter(e => e.group === g).forEach(e => { const o = document.createElement('option'); o.value = e.id; o.textContent = e.id; og.appendChild(o); });
    sel.appendChild(og); });
  sel.onchange = () => render(sel.value, false);
  $('#rv-prev').onclick = () => render(IDS[Math.max(0, IDS.indexOf(cur) - 1)], false);
  $('#rv-next').onclick = () => render(IDS[Math.min(IDS.length - 1, IDS.indexOf(cur) + 1)], false);
  document.querySelectorAll('.ex tbody tr').forEach(r => r.addEventListener('click', ev => { render(r.dataset.ex, true); }));
  $('#lanes').addEventListener('click', ev => {
    const b = ev.target.closest('button.more'); if (!b) return;
    const li = b.closest('.step'), ol = b.closest('.steps');
    const s = EX[cur].lanes[ol.dataset.h].steps[+li.dataset.i];
    const open = b.getAttribute('aria-expanded') !== 'true';
    li.querySelector('.bd').innerHTML = bodyHtml(s, open);
    b.setAttribute('aria-expanded', open); b.textContent = open ? 'Show less' : 'Show more'; });
  const h = new URLSearchParams(location.hash.slice(1)).get('ex');
  render(h && EX[h] ? h : IDS[0], !!(h && EX[h]));
  addEventListener('hashchange', () => { const x = new URLSearchParams(location.hash.slice(1)).get('ex'); if (x && EX[x] && x !== cur) render(x, true); });
}
init();
"""


def build(summaries: Path, raw: Path, dataset: Path, out: Path) -> None:
    for name in [getpass.getuser(), os.environ.get("USER", ""), *os.environ.get("SCRUB_NAMES", "").split(",")]:
        note_name(name.strip())
    root = summaries.parent.parent
    cfg = json.loads((root / "config.json").read_text())
    protocol = cfg["protocol"]
    report = json.loads((root / "report-r1.json").read_text())
    rows = load(summaries)
    selected = select(rows)
    exercises = build_data(rows, selected, raw, dataset, protocol)
    passed = {h: sum(1 for r in rows.values() if r[h]["pass"]) for h in HK}
    n_ex = len(rows)
    groups = {g: sum(1 for _, x in selected if x == g) for g, _ in GROUPS}
    paired = report.get("paired", {})
    prx = protocol["proxy"]
    srv = cfg.get("server", {})
    max_tokens = prx["max_tokens"]
    excluded = len(cfg.get("exceptions") or {})
    stub_ok = sum(1 for v in (cfg.get("exceptions") or {}).values() if "stub: unexpected exit 0" in v)
    exclusion = ("whose test suite already exited without error on the unmodified stub" if stub_ok == excluded
                 else "for which the self-check could not confirm a valid test")
    planned = n_ex + excluded

    def pp(h):
        p = paired.get(h) or {}
        if "difference_pp" not in p:
            return ""
        lo, hi = p["ci95_pp"]
        return f"{p['difference_pp']:+.2f} pp (95% CI {lo:+.2f} to {hi:+.2f})"

    allp = [e["id"] for e in exercises if e["group"] == "all"]
    lede = (f"Complete sessions of three coding-agent harnesses on the same Aider Polyglot exercises with the same model, "
            f"Inkling 2 Mini. Each replay ends with the result of an independent test run. Results are preliminary.")
    pct = {h: 100 * passed[h] / n_ex for h in HK}

    def pp_parts(h):
        q = paired.get(h) or {}
        if "difference_pp" not in q:
            return None
        lo, hi = q["ci95_pp"]
        return f"{q['difference_pp']:+.2f} pp", f"{lo:+.2f} to {hi:+.2f}", q.get("paired", n_ex)

    intro = f"""
  <p>A coding agent consists of a language model and a harness. We use <i>harness</i> to mean the software around the model: the system prompt, the tools, the loop that executes tool calls, and the rules that end a session. Our <a href="../research/#code-editing">code-editing study</a> holds the model and the evaluation conditions fixed and varies only the harness. This page shows, for selected exercises, the complete sessions of the three harnesses next to each other, together with the result of the independent test run.</p>
  <p>The benchmark is Aider Polyglot {citep('aider2024', 'aiderbench')}, {planned} programming exercises from the Exercism tracks for C++, Go, Java, JavaScript, Python and Rust. A model-free self-check excluded {nword(excluded)} exercises {exclusion}, which left {n_ex} scored exercises per harness. Each harness received the same task prompt (the exercise instructions, the names of the solution and test files, the test command, and a request not to change the tests) and one session per exercise. A session could make at most {protocol['calls']} model calls, each shell command could run for {protocol['command_seconds']} s, and the driver stopped the session after {protocol['task_seconds']} s. After the session, the scorer copied the solution files into a clean tree, restored the original tests with every test enabled, and ran them. An exercise counts as passed when the test suite exits without error and runs at least as many tests as the reference solution.</p>
  <p>The model was Inkling 2 Mini in the UD-Q4_K_XL quantization, served by llama.cpp {citep('llamacpp')} (build {esc(protocol['llama_cpp'])}) with {nword(srv.get('parallel', 4))} parallel request slots of {protocol['per_slot_context']:,} tokens each on the Stanford FarmShare cluster. A metering proxy between each harness and the server set the decoding parameters of every request: temperature {prx['temperature']}, top-p {prx['top_p']}, top-k {prx['top_k']}, min-p {prx['min_p']}, at most {max_tokens:,} output tokens per reply, and {esc(prx['reasoning_effort'])} reasoning effort.</p>
  <p>The harnesses differ in their tools and in their rules for ending a session. <b>Local Coder</b> is the harness we develop. Its tools include file tools for reading, listing, searching, editing and writing, a shell tool and a test tool. It rejects an edit or overwrite of a file that the model has not read, and it asks for a test run when the model finishes with untested changes. The first time in a session that a reply reaches the output limit before it contains any text or tool call, Local Coder discards the reply and sends the message <q>Stop thinking; take the next action.</q> Any later reply that reaches the limit, and any such reply that already contains text or a tool call, ends the session. <b>mini-swe-agent</b> {citep('mini')} (version {esc(protocol['mini'])}, stock configuration) places the task prompt in its own instance template and gives the model one bash tool. After a reply without a tool call it sends a format-error message, and it ends the session after three consecutive format errors. <b>Pi</b> {citep('pi')} (version {esc(protocol['pi'].rsplit('@', 1)[-1])}) ran in its headless JSON mode with its read, bash, edit and write tools. Its session ends when a reply contains no tool call.</p>
  <p>Over the {n_ex} exercises, Local Coder passed {passed['local-coder']} ({100 * passed['local-coder'] / n_ex:.1f}%), mini-swe-agent {passed['mini-swe-agent']} ({100 * passed['mini-swe-agent'] / n_ex:.1f}%) and Pi {passed['pi']} ({100 * passed['pi'] / n_ex:.1f}%). The paired differences, with 95% bootstrap confidence intervals (CI) over matched exercises, were {pp('mini-swe-agent')} against mini-swe-agent and {pp('pi')} against Pi, in percentage points (pp). The <a href="{PROTOCOL}">protocol</a> describes the evaluation in full.</p>"""

    selection = f"""
  <p>Table 2 gives the pass patterns of the three harnesses over the {n_ex} exercises. We include (a) all {groups['only']} exercises that only Local Coder passed; (b) all {nword(groups['lcfail'])} exercises that Local Coder failed and at least one other harness passed, which show the opposite case; and (c) {nword(groups['all'])} exercises that all three harnesses passed, at most one per language, chosen as those with the shortest combined session time of the three harnesses ({', '.join(f'<code>{esc(x)}</code>' for x in allp)}). Exercises that no harness passed, and exercises that Local Coder passed together with exactly one other harness, are not included. The selection is therefore not a random sample. Groups (a) and (b) were chosen because the harnesses disagree on them, and group (a) is larger because Local Coder passed more exercises.</p>
  <p class="caption" id="table-2"><b>Table 2.</b> Pass patterns over the {n_ex} scored exercises and the number of exercises of each pattern on this page.</p>
  {pattern_table(rows, selected)}"""

    tiles = [f'<article><p class="num">{passed["local-coder"]} of {n_ex}<span>exercises passed, Local Coder ({pct["local-coder"]:.1f}%)</span></p>'
             f'<p><a class="name" href="{REFS["mini"][3]}">mini-swe-agent</a>: {passed["mini-swe-agent"]} ({pct["mini-swe-agent"]:.1f}%). '
             f'<a class="name" href="{REFS["pi"][3]}">Pi</a>: {passed["pi"]} ({pct["pi"]:.1f}%). One run per exercise and harness.</p></article>']
    for h, name in (("mini-swe-agent", "mini-swe-agent"), ("pi", "Pi")):
        parts = pp_parts(h)
        if parts:
            tiles.append(f'<article><p class="num">{parts[0]}<span>Local Coder vs. {name} (95% CI {parts[1]})</span></p>'
                         f'<p>Paired difference in pass rate over {parts[2]} matched exercises; bootstrap confidence interval.</p></article>')
    results = ('<section class="results" aria-labelledby="results-title"><h2 id="results-title">Full-run results</h2>'
               f'<div class="results-grid">{"".join(tiles)}</div>'
               '<p class="results-note">Same model, quantization, sampling settings, limits, command executor and scorer for all three harnesses. '
               '<a class="text-link" href="#details-setup">Setup <span aria-hidden="true">→</span></a></p></section>')

    body = f"""
<header class="mast">
  <p class="kicker">Session replays</p>
  <h1>Coding-agent session replays</h1>
  <p>{lede}</p>
  <div class="links-row"><a class="action" href="#viewer">Open the replays <span aria-hidden="true">→</span></a><a class="text-link" href="local-coder.html">Local Coder <span aria-hidden="true">→</span></a><a class="text-link" href="{PROTOCOL}">Evaluation protocol <span aria-hidden="true">→</span></a></div>
</header>
{results}
<div class="rp">
<section id="exercises"><div class="w"><h2>Selected exercises</h2>
  <p>{len(exercises)} of the {n_ex} scored exercises, in three groups:</p>
  <ul class="points"><li><b>{groups['only']}</b> exercises that only Local Coder passed.</li><li><b>{groups['lcfail']}</b> exercises that Local Coder failed and another harness passed.</li><li><b>{groups['all']}</b> exercises that all three harnesses passed, at most one per language (controls).</li></ul>
  <p class="obs-note">The selection targets disagreement between harnesses and is not a random sample. Select a row to open its replay.</p>
  <p class="caption" id="table-1"><b>Table 1.</b> Outcome, model calls and wall-clock time per harness. <i>Time limit</i>: the session reached {protocol['task_seconds']} s. <i>Format errors</i>: mini-swe-agent stopped after three consecutive replies without a tool call.</p>
  {exercise_table(exercises)}
</div></section>
<section id="viewer"><div class="w"><h2>Replay viewer</h2>
  <ul class="points"><li>Each column is one session: reasoning and messages, tool calls and results, file diffs, harness messages and the end of the session.</li><li>For Local Coder, the diff of each written file replaces the identical tool result.</li><li>Model-step labels give output tokens and reply duration from the proxy log.</li><li>Texts longer than about {PREVIEW} characters are shortened; <i>Show more</i> displays up to {CAP:,} characters (beginning and end).</li><li>The bottom panel reports the independent test run and whether the solution files differed from the original stub.</li></ul>
  <div class="rv-bar"><label for="rv-ex">Exercise</label><select id="rv-ex"></select><button type="button" id="rv-prev">Previous</button><button type="button" id="rv-next">Next</button></div>
  <div class="rv-head" id="rv-head"></div>
  <div class="lanes" id="lanes"><p class="note">The replay viewer requires JavaScript.</p></div>
</div></section>
<section id="observations"><div class="w"><h2>Observations from the transcripts</h2>{observations(exercises, max_tokens)}</div></section>
</div>
<section class="details" aria-labelledby="details-title"><h2 id="details-title">Further details</h2>
  <p>Setup, selection rule, limitations and references.</p>
  <details class="more" id="details-setup"><summary>Setup</summary><div class="body rp">{intro}</div></details>
  <details class="more"><summary>Selection of exercises</summary><div class="body rp">{selection}</div></details>
  <details class="more"><summary>Limitations</summary><div class="body rp">
  <p>Each exercise was run once per harness at temperature {prx['temperature']}, so every replay is a single sample, and a repeated run of the same configuration may end differently. All sessions used one model in one quantization, and the effect of the harness may differ for other models, in particular for models that reason in shorter replies. The output limit of {max_tokens:,} tokens was the same for the three harnesses, but they handle a reply that reaches it differently (see Observations), so a different limit could change the comparison. We develop Local Coder ourselves, while mini-swe-agent and Pi ran in their stock configurations. Aider Polyglot is public, and its exercises and their solutions may appear in the model's training data. The exercises on this page were selected for disagreement between the harnesses (see Selection of exercises) and do not represent the benchmark as a whole. All results are preliminary.</p>
  <p class="note">Exercise content is copyright Exercism and is shown under the open-source licenses of the Exercism language tracks. mini-swe-agent and Pi are released under the MIT license. Data generated {GENERATED or time.strftime('%Y-%m-%d')}.</p></div></details>
  <details class="more" id="references"><summary>References</summary><div class="body">{references_html()}</div></details>
</section>"""

    data = {"harnesses": [{"key": k, "name": n} for k, n in HARNESSES], "groups": GROUPS, "langs": LANGS,
            "max_tokens": max_tokens, "exercises": exercises}
    collect_names(data)
    pat = name_pattern()
    data = scrub(data, pat)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    description = (f"Side-by-side session replays of Local Coder, mini-swe-agent and Pi on {len(exercises)} Aider Polyglot "
                   f"exercises with the same model (Inkling 2 Mini), with the independent test result of each session.")
    page = (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n'
            f'<title>Coding-Agent Replays · Local AI Lab</title><meta name="description" content="{esc(description)}">\n'
            f'<link rel="stylesheet" href="../lab.css">{stylesheet("../")}\n<style>{CSS}</style></head>\n'
            f'<body id="top"><a class="skip" href="#content">Skip to content</a>{navigation("../", "products")}\n'
            f'<main id="content">{body}</main>\n'
            f'{footer("../")}\n'
            f'<script type="application/json" id="replay-data">{payload}</script>\n<script>{OPEN_DETAILS}</script>\n<script>{JS}</script>\n</body></html>\n')
    left = leftovers(page, pat)
    if left:
        raise SystemExit(f"refusing to write: user names, user paths or tokens left ({len(left)}), e.g. {sorted(set(left))[:5]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB): {len(exercises)} exercises "
          f"({', '.join(f'{g} {c}' for g, c in groups.items())}); removed {len(NAMES)} user name(s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", type=Path, default=SUMMARIES)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--generated", default="", help="date to show as 'Data generated' (YYYY-MM-DD); default today")
    a = ap.parse_args()
    GENERATED = a.generated
    build(a.summaries, a.raw, a.dataset, a.out)
