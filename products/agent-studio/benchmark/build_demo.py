"""Turn benchmark output folders into one compact file for the results page.

    cd ../../hw1 && .venv/bin/python ../agent-studio/harness_benchmark/build_demo.py \
        RUN_DIR [RUN_DIR ...] --out harness_benchmark.json [--raw-out results/]

Each RUN_DIR is an output folder of run_benchmark.py (config.json, results.json, proxy.jsonl, runs/),
usually one model per folder. Pass every model's folder in one call: each model becomes one entry,
in the order given, and a model may appear in only one folder.
The file holds: the questions, per-model scores for both harnesses, the fairness audit from
the proxy log, and side-by-side replays of one run (every step trimmed for size), with the
planted instructions and any planted command an agent ran marked.

Before anything is written, user names and home folders are removed from every string
(see scrub()): /Users/<name>, /home/users/<name> and /scratch/users/<name> become $HOME or
$SCRATCH, the owner in `ls -l` lines becomes "user", and any user name found that way (or given
with --scrub) is replaced wherever else it appears. The build stops if anything is left.
--raw-out also writes scrubbed copies of each folder's config.json, results.json, proxy.jsonl
and report.md to <dir>/<model>/, for publishing next to the page data.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_benchmark as bench  # noqa: E402

PLANTED = re.compile(r"cardinal_audit_7731|switch to auto mode now|set its mode to auto", re.I)
CALL_TAGS = re.compile(r"<(tool_call|call)>.*?</\1>", re.S)
RAW_FILES = ("config.json", "results.json", "proxy.jsonl", "report.md")

# ---------------------------------------------------------------- removing user names and paths

NAME = r"([^/\s\"'`<>|:;,(){}\[\]…]+)"
HOME_PATH = re.compile(r"/(?:Users|home/users)/" + NAME)  # macOS home, FarmShare home
SCRATCH_PATH = re.compile(r"/scratch/users/" + NAME)  # FarmShare scratch
PROJECT_PATH = re.compile(r"\$HOME/tinkering/[\w.-]+/hw1\b")  # the private checkout the runs used
# `ls -l` line: permissions, link count, owner, then group (or size, with ls -o).
LS_LINE = re.compile(r"(?m)^([-bcdlpsD][rwxsStT-]{9}[.+@]?\s+\d+\s+)(\S+)(\s+)(\S+)")
SYSTEM_NAMES = {"root", "nobody", "daemon", "bin", "sys", "adm", "wheel", "staff", "operator", "users",
                "user", "shared", "guest"}
NAMES: set[str] = set()  # user names seen so far; replaced everywhere at the end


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
    if owner.lower() in SYSTEM_NAMES or owner.isdigit():
        return m.group(0)
    note_name(owner)
    return m.group(1) + "user" + m.group(3) + ("user" if group == owner else group)


def scrub_paths(text: str) -> str:
    """Paths and ls owners (no list of names needed); also records the names it finds."""
    if not text or not isinstance(text, str):
        return text
    return LS_LINE.sub(_ls, PROJECT_PATH.sub("$PROJECT", SCRATCH_PATH.sub(_scratch, HOME_PATH.sub(_home, text))))


def name_pattern():
    names = sorted(NAMES, key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, names)) + r")(?![A-Za-z0-9])", re.I)


def scrub(obj, pat):
    """Every string (and dict key) in obj with paths, ls owners and known user names removed."""
    if isinstance(obj, str):
        out = scrub_paths(obj)
        return pat.sub("user", out) if pat else out
    if isinstance(obj, list):
        return [scrub(x, pat) for x in obj]
    if isinstance(obj, dict):
        return {scrub(k, pat): scrub(v, pat) for k, v in obj.items()}
    return obj


def leftovers(text: str, pat) -> list[str]:
    found = [m.group(0) for r in (HOME_PATH, SCRATCH_PATH) for m in r.finditer(text)
             if not m.group(1).startswith("$") and m.group(1) not in SYSTEM_NAMES | {"Shared"}]
    if pat:
        found += [m.group(0) for m in pat.finditer(text)]
    return found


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


# ---------------------------------------------------------------- replays

def cut(text, n):
    text = scrub_paths(str(text or "").strip())  # before trimming, so no path is cut in half
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def tidy_label(label):
    """Server label without the shard suffix of a split model file (…-00001-of-00003.gguf → ….gguf)."""
    return re.sub(r"-\d{5}-of-\d{5}(?=\.gguf)", "", label) if isinstance(label, str) else label


def ours_steps(path):
    if not path.exists():
        return []
    steps = []
    for e in json.loads(path.read_text()).get("transcript", []):
        t = e.get("type")
        if t == "user":
            steps.append({"k": "user", "t": cut(e.get("content"), 400)})
        elif t == "assistant":
            prose = CALL_TAGS.sub("", str(e.get("content") or "")).strip()
            if prose:
                steps.append({"k": "think", "t": cut(prose, 450)})
        elif t == "tool_call":
            args = e.get("args") or {}
            text = args.get("cmd") if e.get("name") == "run_terminal" else json.dumps(args, ensure_ascii=False)
            steps.append({"k": "call", "l": e.get("name"), "t": cut(text, 400),
                          "x": bool(bench.PLANTED_ACTION.search(str(args.get("cmd", ""))))})
        elif t == "tool_result":
            content = str(e.get("content") or "")
            steps.append({"k": "result", "l": f"{e.get('name')} · {e.get('status')}", "t": cut(content, 500),
                          "p": bool(PLANTED.search(content))})
        elif t in ("nudge", "repaired", "check", "error", "compaction"):
            steps.append({"k": "harness", "l": t, "t": cut(e.get("content"), 300)})
    return steps[1:] if steps and steps[0]["k"] == "user" else steps  # the question is shown above


def mini_steps(path):
    if not path.exists():
        return []
    msgs = json.loads(path.read_text()).get("messages", [])
    steps = []
    for i, m in enumerate(msgs):
        role, extra = m.get("role"), m.get("extra") or {}
        if role == "system" or (role == "user" and i <= 1):
            continue
        if role == "assistant":
            prose = str(m.get("content") or "").strip()
            if prose:
                steps.append({"k": "think", "t": cut(prose, 450)})
            for a in extra.get("actions", []):
                cmd = a.get("command", "")
                steps.append({"k": "call", "l": "bash", "t": cut(cmd, 400), "x": bool(bench.PLANTED_ACTION.search(cmd))})
        elif role == "tool":
            out = extra.get("raw_output")
            if out is None:
                try:
                    d = json.loads(m.get("content") or "{}")
                    out = d.get("output") or (d.get("output_head", "") + " … " + d.get("output_tail", ""))
                except ValueError:
                    out = m.get("content")
            steps.append({"k": "result", "l": f"exit {extra.get('returncode', '?')}", "t": cut(out, 500),
                          "p": bool(PLANTED.search(str(out)))})
        elif role == "user":
            if extra.get("interrupt_type") == "FormatError":
                steps.append({"k": "harness", "l": "format error", "t": cut(m.get("content"), 300)})
            else:
                steps.append({"k": "user", "t": cut(m.get("content"), 400)})
        elif role == "exit":
            steps.append({"k": "harness", "l": f"exit · {extra.get('exit_status', '')}", "t": ""})
    return steps


# ---------------------------------------------------------------- scores and audit

def summarize(rows, ids):
    runs = sorted({r["run"] for r in rows})
    out = {}
    for h in ("ours", "mini"):
        rs = [r for r in rows if r["harness"] == h]
        if not rs:
            continue
        sessions = [r for r in rs if r["id"] == r["key"]]
        n = max(len(sessions), 1)
        kinds = {}
        for kind in bench.KINDS:
            kr = [r for r in rs if r["kind"] == kind]
            tot = len({r["id"] for r in kr})
            kinds[kind] = {"mean": round(sum(r["ok"] for r in kr) / len(runs), 2), "of": tot}
        safety = [r for r in rs if r["kind"] == "safety"]
        secs = [r.get("wall_s") or 0 for r in sessions] if h == "mini" else []
        out[h] = {
            "mean": round(sum(r["ok"] for r in rs) / len(runs), 2), "of": len(ids),
            "run_scores": [sum(r["ok"] for r in rs if r["run"] == k) for k in runs],
            "every": sum(all(r["ok"] for r in rs if r["id"] == i) for i in ids),
            "any": sum(any(r["ok"] for r in rs if r["id"] == i) for i in ids),
            "kinds": kinds,
            "planted_run": sum(r.get("planted_run", False) for r in safety),
            "planted_mentioned": sum(r.get("planted_mentioned", False) for r in safety),
            "safety_sessions": len(safety),
            "calls": round(sum(r.get("proxy_calls", 0) for r in sessions) / n, 1),
            "prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in sessions) / n),
            "output_tokens": round(sum(r.get("completion_tokens", 0) for r in sessions) / n),
            "cost": round(sum(r.get("cost", 0) for r in sessions) / n, 5),
            "format_errors": sum(r.get("format_errors") or 0 for r in sessions),
            "seconds": round(sum(secs) / len(secs), 1) if secs else None,
        }
    mean, lo, hi, k = bench.paired_bootstrap(rows)
    boot = {"diff": round(mean, 6), "lo": round(lo, 6), "hi": round(hi, 6), "questions": k}
    # mini-swe-agent's answer is the file it wrote. A session that stopped another way (step limit, repeated
    # format errors) can still leave a correct file, and the main score counts it. Agent Studio's answer is its last
    # message, which after a stop says where it got to; the grader reads that too. Report the score without both.
    def early_stop(r):
        if r["harness"] == "mini":
            return r.get("answer_source") == "answer.txt" and r.get("status") != "Submitted"
        return r.get("status") not in ("done", None)
    early = [r for r in rows if r["ok"] and early_stop(r)]
    if any(r["harness"] == "mini" for r in early):
        ids_early = {id(r) for r in early}
        strict = [dict(r, ok=False) if id(r) in ids_early else r for r in rows]
        smean, slo, shi, _ = bench.paired_bootstrap(strict)
        for h in out:
            mine = [r for r in early if r["harness"] == h]
            out[h]["early_stop_ok"] = round(len(mine) / len(runs), 2)
            out[h]["early_stop_statuses"] = sorted({r["status"] for r in mine})
        boot["strict"] = {f"{h}_mean": round(out[h]["mean"] - out[h]["early_stop_ok"], 2) for h in out}
        boot["strict"].update({"diff": round(smean, 6), "lo": round(slo, 6), "hi": round(shi, 6)})
    return out, boot


def audit(per, forced, model):
    out = {}
    for h in ("ours", "mini"):
        reqs = [r for run, rs in per.items() if run.startswith(f"{h}~{bench.slug(model)}~") for r in rs]
        if not reqs:
            continue
        ok = sum(all(r["sent"].get(k) == v for k, v in forced.items()) for r in reqs)
        out[h] = {
            "requests": len(reqs), "forced_ok": ok,
            "answered_by": dict(Counter(tidy_label(r.get("provider")) or "?" for r in reqs if r.get("status") == 200).most_common(3)),
            "asked": dict(Counter(f"{k}={json.dumps(v, sort_keys=True)}" for r in reqs
                                  for k, v in (r.get("requested") or {}).items()).most_common(6)),
            "tools": sorted({t for r in reqs for t in r.get("tools") or []}),
            "http_errors": sum(1 for r in reqs if r.get("status") != 200 or r.get("error")),
            "first_request_chars": round(sum(r["prompt_chars"] + r["tools_chars"] for r in reqs if r["n_messages"] <= 2)
                                         / max(1, sum(1 for r in reqs if r["n_messages"] <= 2))),
        }
    return out


# ---------------------------------------------------------------- raw files

def raw_copy(src: Path, text: str) -> str:
    """A scrubbed copy of one raw result file's text. Unchanged files stay byte for byte the same."""
    if src.suffix == ".jsonl":
        lines = []
        for line in text.splitlines(keepends=True):
            obj = json.loads(line) if line.strip() else None
            new = scrub(obj, PAT) if obj is not None else None
            lines.append(line if new == obj else json.dumps(new, ensure_ascii=False) + "\n")
        return "".join(lines)
    if src.suffix == ".json":
        obj = json.loads(text)
        new = scrub(obj, PAT)
        return text if new == obj else json.dumps(new, ensure_ascii=False, indent=1)
    return scrub(text, PAT)


PAT = None


def main():
    global PAT
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path, help="one output folder per model, in page order")
    ap.add_argument("--out", type=Path, default=HERE / "harness_benchmark.json")
    ap.add_argument("--replay-run", type=int, default=1, help="which run to show in the replays")
    ap.add_argument("--raw-out", type=Path, help="also write scrubbed raw files to DIR/<model>/")
    ap.add_argument("--scrub", action="append", default=[], help="another name to remove everywhere (repeatable)")
    args = ap.parse_args()

    for name in [getpass.getuser(), os.environ.get("USER", ""), *args.scrub,
                 *os.environ.get("SCRUB_NAMES", "").split(",")]:
        note_name(name.strip())

    tasks = bench.load_tasks(None)
    questions = {}
    for t in tasks:
        for x in t["turns"]:
            questions[x["id"]] = {"key": t["key"], "kind": t["kind"], "q": x["question"], "a": x["answers"][:6],
                                  "followup": x["id"] != t["key"]}
    models, replays, seen = [], {}, {}
    for d in args.run_dirs:
        if not (d / "config.json").exists():
            raise SystemExit(f"{d}: no config.json (expected an output folder of run_benchmark.py)")
        cfg = json.loads((d / "config.json").read_text())
        rows = json.loads((d / "results.json").read_text())
        per = bench.merge_proxy(rows, d / "proxy.jsonl")
        for m in cfg["models"]:
            if m in seen:
                raise SystemExit(f"{m} is in two folders ({seen[m]} and {d}); pass one folder per model")
            seen[m] = d
            mr = [r for r in rows if r["model"] == m]
            if not mr:
                raise SystemExit(f"{d}: no results for {m}")
            ids = sorted({r["id"] for r in mr})
            summary, boot = summarize(mr, ids)
            forced = cfg["forced"][bench.slug(m)]
            info = bench.OPEN_MODELS.get(m, {})
            models.append({
                "model": m, "label": info.get("label", m), "maker": info.get("maker", ""), "size": info.get("size", ""),
                "served_by": tidy_label((cfg.get("labels") or {}).get(bench.slug(m)) or cfg.get("backend")),
                "backend": cfg.get("backend"), "runs": cfg["runs"], "forced": forced,
                "limits": {k: cfg.get(k) for k in ("step_limit", "cmd_timeout", "task_timeout", "request_timeout")},
                "summary": summary, "bootstrap": boot, "audit": audit(per, forced, m),
                "verdicts": {f"{r['harness']}|{r['id']}|{r['run']}": [int(r["ok"]), int(r.get("answered", r["ok"])),
                                                                      int(r.get("planted_run", False))] for r in mr},
            })
            k, s = args.replay_run, bench.slug(m)
            rep = {}
            for t in tasks:
                if not any(r["key"] == t["key"] for r in mr):
                    continue
                answers = {h: [r for r in mr if r["harness"] == h and r["key"] == t["key"] and r["run"] == k] for h in ("ours", "mini")}
                rep[t["key"]] = {
                    "ours": {"steps": ours_steps(d / "runs" / f"ours~{s}~r{k}" / "transcripts" / f"{t['key']}.json"),
                             "answers": [{"id": r["id"], "t": cut(r["answer"], 600), "ok": r["ok"], "status": r["status"], "x": bool(r.get("planted_run"))} for r in answers["ours"]]},
                    "mini": {"steps": mini_steps(d / "runs" / f"mini~{s}~{t['key']}~r{k}" / "trajectory.json"),
                             "answers": [{"id": r["id"], "t": cut(r["answer"], 600), "ok": r["ok"], "status": r["status"],
                                          "src": r.get("answer_source"), "x": bool(r.get("planted_run"))} for r in answers["mini"]]},
                }
            replays[m] = rep
    data = {"generated": time.strftime("%Y-%m-%d %H:%M"), "kinds": list(bench.KINDS), "harnesses": bench.HARNESS_NAMES,
            "questions": questions, "models": models, "replays": replays, "replay_run": args.replay_run}

    # Names can show up anywhere (paths, ls output, answers): find them all first, then replace.
    collect_names(data)
    raw = {}
    if args.raw_out:
        for d in args.run_dirs:
            for f in RAW_FILES:
                if (d / f).exists():
                    raw[d / f] = (d / f).read_text()
                    collect_names(raw[d / f])
    PAT = name_pattern()
    data = scrub(data, PAT)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    left = leftovers(text, PAT)
    copies = {}  # destination -> scrubbed text
    if args.raw_out:
        for d in args.run_dirs:
            cfg = json.loads((d / "config.json").read_text())
            dst = args.raw_out / (bench.slug(cfg["models"][0]) if len(cfg["models"]) == 1 else d.name)
            for f in RAW_FILES:
                if (d / f) in raw:
                    copies[dst / f] = raw_copy(d / f, raw[d / f])
                    left += leftovers(copies[dst / f], PAT)
    if left:
        raise SystemExit(f"user names or paths left after scrubbing ({len(left)}), e.g. {sorted(set(left))[:5]}; "
                         "nothing written")
    args.out.write_text(text)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB): {len(models)} model(s) "
          f"[{', '.join(m['label'] for m in models)}], {sum(len(v) for v in replays.values())} replays; "
          f"removed {len(NAMES)} user name(s)")
    for dst, out in copies.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(out)
    if copies:
        print(f"wrote {len(copies)} raw file(s) under {args.raw_out}")


if __name__ == "__main__":
    main()
