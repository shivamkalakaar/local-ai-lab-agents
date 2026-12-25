"""Turn the legal suite's output folders into one compact file for the legal results page.

    cd ../../hw1 && .venv/bin/python ../agent-studio/harness_benchmark/build_legal_demo.py \
        RUN_DIR [RUN_DIR ...] [--scores legal_scores.json ...] [--pending MODEL ...] [--out PATH]

Each RUN_DIR is an output folder of run_benchmark.py --suite legal: one shard of one or more models.
All shards of all models are merged (if two folders hold the same question for the same model,
harness and run, the folder named later on the command line wins, as in legal_score.py).
Precision and recall come from legal_score.py, the authors' scorer. Pass its output with --scores,
or leave it in a RUN_DIR as legal_scores.json (its default). Give legal_score.py the same folders.
The reference spans are read from the release archive with the same reader legal_score.py uses,
so run this on the machine that holds the archive.

The output holds, per model and harness: overall and per-source precision and recall, answered
counts, the paired difference with its 95% interval, and how each harness worked (quotes, model
calls, tokens); the BM25 reference row; a per-question table; and step-by-step replays of a fixed
sample (6 questions per source, seed 174), trimmed to keep the page small. Models given with
--pending are listed as "run not done yet".

Licensing. Document text appears only for CUAD and ContractNLI (CC BY 4.0). For PrivacyQA and MAUD
the file keeps file names, character ranges and scores, never document text. TextGuard removes that
text from the replays: whole outputs read from those files, lines of search or grep output that
come from them, and any run of six or more words that occurs in them.

Privacy. User folder paths (/Users/<name>, /home/users/<name>, /scratch/users/<name>) and the user
names found in them are scrubbed in code before the file is written.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parent
sys.path.insert(0, str(HERE))
import legal  # noqa: E402  (standard library only)

CACHE = Path.home() / "Library" / "Caches" / "Tinkering" / "legalbench-rag"
LEGAL_EVAL = STUDIO / "legal_eval"
# The development copy writes straight to the published repo, so sync_to_lal.sh (which copies this
# folder over products/agent-studio/benchmark/) never carries a stale copy of the page data.
if (STUDIO / "studio").is_dir():  # published layout: products/agent-studio/benchmark
    DEFAULT_OUT = HERE / "legal_benchmark.json"
else:
    DEFAULT_OUT = (STUDIO.parent.parent / "local-ai-lab-agents" / "products" / "agent-studio" / "benchmark"
                   / "legal_benchmark.json")

SOURCES = legal.SOURCES
TEXT_SOURCES = ("contractnli", "cuad")  # CC BY 4.0: their text may be shown
SOURCE_INFO = {
    "privacy_qa": {"name": "Privacy policies", "dataset": "PrivacyQA"},
    "contractnli": {"name": "Non-disclosure agreements", "dataset": "ContractNLI"},
    "maud": {"name": "Merger agreements", "dataset": "MAUD"},
    "cuad": {"name": "Commercial contracts", "dataset": "CUAD"},
}
NAMES = {"ours": "Agent Studio (ours)", "mini": "mini-swe-agent v2.4.6"}
SHORT = {"ours": "Agent Studio", "mini": "mini-swe-agent"}
SAMPLE_PER_SOURCE, SAMPLE_SEED = 6, 174
PAGE_BUDGET = 2.9e6  # bytes of page data; replays are trimmed harder until the file fits
CUTS = {"think": 450, "call": 400, "result": 520, "harness": 300, "user": 400, "quote": 700, "unplaced": 260}


def nfc(text):
    return unicodedata.normalize("NFC", text)


def cut(text, n):
    text = str(text or "").strip()
    return text if len(text) <= n else text[: max(1, n - 1)].rstrip() + "…"


def qindex(qid):
    source, _, i = qid.partition("/")
    return (SOURCES.index(source) if source in SOURCES else 9, int(i) if i.isdigit() else 0)


def harness_order(keys):
    keys = list(dict.fromkeys(keys))
    return sorted(keys, key=lambda h: (h != "ours", h != "mini", keys.index(h)))


def model_meta():
    """Labels for the model ids (models.py of Agent Studio; plain data)."""
    for folder in (STUDIO / "studio", STUDIO):
        if (folder / "models.py").is_file():
            sys.path.insert(0, str(folder))
            try:
                import models
                return getattr(models, "ALL_MODELS", models.OPEN_MODELS)
            except Exception:  # noqa: BLE001
                pass
    return {}


# ---------------------------------------------------------------- privacy: user paths and names

# A user folder: not inside a URL or a longer path (no letter, dot or dash right before the slash), or right after an
# escaped line break ("\n") in the serialized JSON.
PATH_RE = re.compile(r"(?:(?<![\w.-])|(?<=\\n))/(Users|home/users|scratch/users|home)/([A-Za-z0-9._-]+)")
GENERIC = {"shared", "users", "user", "runner", "ubuntu", "root", "admin", "app", "guest"}


class Scrubber:
    """Removes user folder paths, then every user name seen in such a path (or of this machine)."""

    def __init__(self):
        names = {Path.home().name, os.environ.get("USER", ""), os.environ.get("LOGNAME", "")}
        try:
            names.add(getpass.getuser())
        except Exception:  # noqa: BLE001
            pass
        self.names = {n for n in names if len(n) >= 4}

    def learn(self, text):
        for m in PATH_RE.finditer(text):  # names only from /Users, /home/users and /scratch/users
            if m.group(1) != "home" and len(m.group(2)) >= 4 and m.group(2).lower() not in GENERIC:
                self.names.add(m.group(2))

    def __call__(self, text):
        text = PATH_RE.sub(lambda m: "$SCRATCH" if m.group(1).startswith("scratch") else "~", text)
        for name in sorted(self.names, key=len, reverse=True):
            text = self._name(name).sub("user", text)
        return text

    @staticmethod
    def _name(name):  # the name as a word of its own (also inside an e-mail address or a path)
        return re.compile(r"(?<![A-Za-z])" + re.escape(name) + r"(?![A-Za-z])", re.I)

    def leaks(self, text):
        return [m.group(0) for m in PATH_RE.finditer(text)] + [n for n in self.names if self._name(n).search(text)]


SCRUB = Scrubber()


def read_text(path):
    text = Path(path).read_text(encoding="utf-8")
    SCRUB.learn(text)
    return text


# ---------------------------------------------------------------- licensing: keep withheld text out

WORD = re.compile(r"[A-Za-z0-9]+")
NGRAM = 6
SRC = r"(?:privacy_qa|contractnli|maud|cuad)"
GREP_PREFIX = re.compile(r"^\s*(?:\./)?(?:corpus/)?(" + SRC + r"/[^\n]*?\.txt)[:-](?:\s*\d+[:-])?")
SEARCH_HIT = re.compile(r"^\s*\[\d+\]\s+(" + SRC + r"/[^\n]+?\.txt)\s+\"[^\n]*?\",\s+line\s+\d+:\s?")
READ_HEADER = re.compile(r"^\[(" + SRC + r"/[^\n]+?\.txt)\s+\"")
TRAIL = re.compile(r"\s*->\s*read_doc\(.*\)\s*$")
WITHHELD_PATH = re.compile(r"(?:privacy_qa|maud)/")
ALLOWED_PATH = re.compile(r"(?:contractnli|cuad)/")
MARK_LINE, MARK_RUN = "[text withheld]", "[withheld]"


def file_allowed(name):
    name = re.sub(r"^(?:\./)?(?:corpus/)?", "", nfc(str(name or "")).strip())
    return name.split("/", 1)[0] in TEXT_SOURCES


class TextGuard:
    """Keeps the text of PrivacyQA and MAUD documents out of anything shown on the page.

    Any run of six or more words that occurs in a PrivacyQA or MAUD document is replaced by a marker
    (the whole line when most of it matches), unless that same run also occurs word for word in a
    CUAD or ContractNLI document (common legal wording inside a CC BY quote). Outputs known to come
    from the withheld files are replaced first, in result()."""

    def __init__(self, texts):
        blob, grams = [], set()
        for f, t in texts.items():
            if file_allowed(f):
                blob.append(legal._normalize(t, True)[0])
            else:
                w = [x.lower() for x in WORD.findall(t)]
                grams.update(hash(" ".join(w[i:i + NGRAM])) for i in range(len(w) - NGRAM + 1))
        self.blob, self.grams = "\n".join(blob), grams

    def _in_allowed(self, text):
        n = legal._normalize(text, True)[0].strip().strip("….").strip()
        return len(n) >= 20 and n in self.blob

    def _line(self, line):
        toks = list(WORD.finditer(line))
        n = len(toks)
        if n < NGRAM:
            return line
        words = [m.group(0).lower() for m in toks]
        hit = [False] * n
        for i in range(n - NGRAM + 1):
            if hash(" ".join(words[i:i + NGRAM])) in self.grams:
                hit[i:i + NGRAM] = [True] * NGRAM
        runs, i = [], 0
        while i < n:  # maximal runs of matching words
            if hit[i]:
                j = i
                while j + 1 < n and hit[j + 1]:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        runs = [(i, j) for i, j in runs if not self._in_allowed(line[toks[i].start():toks[j].end()])]
        if not runs:
            return line
        if sum(j - i + 1 for i, j in runs) > 0.6 * n:
            m = GREP_PREFIX.match(line) or SEARCH_HIT.match(line)
            return (line[:m.end()] if m else "") + MARK_LINE
        out, pos = [], 0
        for i, j in runs:
            out += [line[pos:toks[i].start()], MARK_RUN]
            pos = toks[j].end()
        return "".join(out) + line[pos:]

    def mask(self, text):
        return "\n".join(self._line(line) for line in str(text or "").split("\n"))

    def has_withheld(self, text):
        return any(self._line(line) != line for line in str(text or "").split("\n"))

    def result(self, text, doc=None, cmd=None):
        """A tool result. doc: the file read_doc read. cmd: the shell command that printed it."""
        text = str(text or "")
        if doc is not None and not file_allowed(doc):
            first = text.split("\n", 1)[0]
            head = first + "\n" if READ_HEADER.match(first) else ""
            return f"{head}[document text withheld: {max(0, len(text) - len(head)):,} characters]"
        if cmd and WITHHELD_PATH.search(cmd) and not ALLOWED_PATH.search(cmd) and self.has_withheld(text):
            files = sorted(set(re.findall(r"((?:privacy_qa|maud)/[^\s'\"|;>]*)", cmd)))
            return (f"[output withheld: text from {', '.join(files) or 'a withheld document'}; "
                    f"{text.count(chr(10)) + 1:,} lines]")
        lines = []
        for line in text.split("\n"):
            m = GREP_PREFIX.match(line) or SEARCH_HIT.match(line)
            if m and not file_allowed(m.group(1)) and line[m.end():].strip():
                tail = TRAIL.search(line)
                line = line[:m.end()] + MARK_LINE + (tail.group(0) if tail else "")
            lines.append(line)
        return self.mask("\n".join(lines))


# ---------------------------------------------------------------- replays

CALL_TAGS = re.compile(r"<(tool_call|call)>.*?</\1>", re.S)


def ours_steps(path, guard, c):
    if not path.exists():
        return []
    steps = []
    for e in json.loads(read_text(path)).get("transcript", []):
        t = e.get("type")
        if t == "user":
            steps.append({"k": "user", "t": cut(guard.mask(e.get("content")), c["user"])})
        elif t == "assistant":
            prose = CALL_TAGS.sub("", str(e.get("content") or "")).strip()
            if prose:
                steps.append({"k": "think", "t": cut(guard.mask(prose), c["think"])})
        elif t == "tool_call":
            args = e.get("args") or {}
            text = args.get("cmd") if e.get("name") == "run_terminal" else json.dumps(args, ensure_ascii=False)
            steps.append({"k": "call", "l": e.get("name"), "t": cut(guard.mask(text), c["call"]), "_args": args})
        elif t == "tool_result":
            prev = next((s for s in reversed(steps) if s["k"] == "call"), {})
            args = prev.get("_args") or {}
            doc = args.get("doc_id") if e.get("name") == "read_doc" else None
            cmd = args.get("cmd") if e.get("name") == "run_terminal" else None
            steps.append({"k": "result", "l": f"{e.get('name')} · {e.get('status')}",
                          "t": cut(guard.result(e.get("content"), doc=doc, cmd=cmd), c["result"])})
        elif t in ("nudge", "repaired", "check", "error", "compaction"):
            steps.append({"k": "harness", "l": t, "t": cut(guard.mask(e.get("content")), c["harness"])})
    for s in steps:
        s.pop("_args", None)
    return steps[1:] if steps and steps[0]["k"] == "user" else steps  # the question is shown above


def mini_steps(path, guard, c):
    if not path.exists():
        return []
    msgs = json.loads(read_text(path)).get("messages", [])
    steps, last_cmd = [], None
    for i, m in enumerate(msgs):
        role, extra = m.get("role"), m.get("extra") or {}
        if role == "system" or (role == "user" and i <= 1):
            continue
        if role == "assistant":
            prose = str(m.get("content") or "").strip()
            if prose:
                steps.append({"k": "think", "t": cut(guard.mask(prose), c["think"])})
            for a in extra.get("actions", []):
                last_cmd = a.get("command", "")
                steps.append({"k": "call", "l": "bash", "t": cut(guard.mask(last_cmd), c["call"])})
        elif role == "tool":
            out = extra.get("raw_output")
            if out is None:
                try:
                    d = json.loads(m.get("content") or "{}")
                    out = d.get("output") or (d.get("output_head", "") + " … " + d.get("output_tail", ""))
                except ValueError:
                    out = m.get("content")
            steps.append({"k": "result", "l": f"exit {extra.get('returncode', '?')}",
                          "t": cut(guard.result(out, cmd=last_cmd), c["result"])})
        elif role == "user":
            if extra.get("interrupt_type") == "FormatError":
                steps.append({"k": "harness", "l": "format error", "t": cut(guard.mask(m.get("content")), c["harness"])})
            else:
                steps.append({"k": "user", "t": cut(guard.mask(m.get("content")), c["user"])})
        elif role == "exit":
            steps.append({"k": "harness", "l": f"exit · {extra.get('exit_status', '')}", "t": ""})
    return steps


def overlap(spans, gold):
    """Characters of the answer's spans that fall inside the reference spans."""
    total = 0
    for f, a, b in spans:
        for g, x, y in gold:
            if f == g:
                total += max(0, min(b, y) - max(a, x))
    return total


def lane(row, score, d, model_slug, h, run, texts, files, fidx, guard, gold, c):
    """One harness's replay of one question: its steps and its answer as placed spans."""
    key = row["key"]
    if h == "mini" or (d / "runs" / f"{h}~{model_slug}~{key}~r{run}" / "trajectory.json").exists():
        steps = mini_steps(d / "runs" / f"{h}~{model_slug}~{key}~r{run}" / "trajectory.json", guard, c)
    else:
        steps = ours_steps(d / "runs" / f"{h}~{model_slug}~r{run}" / "transcripts" / f"{key}.json", guard, c)
    spans = [(nfc(f), a, b) for f, a, b in row.get("spans") or []]
    shown = [[fidx.get(f, -1), a, b, cut(texts[f][a:b], c["quote"]) if f in texts and file_allowed(f) else None]
             for f, a, b in spans]
    unplaced = []
    for name, quote in legal.parse_evidence(row.get("answer") or ""):
        if not legal.locate(legal.resolve_file(name, files), quote, texts):
            unplaced.append({"file": cut(guard.mask(name or ""), 120), "t": cut(guard.mask(quote), c["unplaced"])})
    return {"steps": steps, "status": row.get("status"), "secs": row.get("seconds") or row.get("wall_s"),
            "calls": row.get("proxy_calls"), "quotes": row.get("quotes", 0), "unplaced": unplaced[:6],
            "spans": shown, "chars": row.get("evidence_chars", 0), "quoted": row.get("quoted_chars", 0),
            "over": bool(row.get("over_budget")), "overlap": overlap(spans, gold),
            "match": dict(Counter(row.get("match") or [])), "p": score[0] if score else None,
            "r": score[1] if score else None}


# ---------------------------------------------------------------- scores, audit, summaries

def load_scores(paths, folders):
    """{model: (report entry, report runs)} from legal_score.py outputs; the file covering the most
    run folders wins when two files score the same model."""
    out, names = {}, {}
    for p in paths:
        rep = json.loads(read_text(p))
        runs = {Path(r).name for r in rep.get("runs", [])}
        for k in ("harness_names", "names", "harnesses"):
            if isinstance(rep.get(k), dict):
                names.update({h: str(v) for h, v in rep[k].items()})
        perq = defaultdict(dict)
        for q in rep.get("per_question", []):
            perq[q["model"]][(q["harness"], int(q["run"]), q["qid"])] = (q["precision"], q["recall"])
        for model, entry in (rep.get("models") or {}).items():
            if model not in out or len(runs) > len(out[model]["runs"]):
                out[model] = {"entry": entry, "runs": runs, "perq": perq[model], "file": Path(p).name,
                              "commit": rep.get("upstream_commit")}
    return out, names


def parse_entry(entry):
    """Split a legal_score.py model entry into harness rows {(h, run): row} and differences."""
    rows = {}
    for k, v in entry.items():
        m = re.fullmatch(r"(.+)/r(\d+)", k)
        if m and "_minus_" not in m.group(1) and isinstance(v, dict) and "precision" in v:
            rows[(m.group(1), int(m.group(2)))] = v
    hs = sorted({h for h, _ in rows}, key=len, reverse=True)
    diffs = []
    for k, v in entry.items():
        m = re.fullmatch(r"(.+)_(precision|recall)/r(\d+)", k)
        if not m or "_minus_" not in m.group(1) or not isinstance(v, dict):
            continue
        pair = next(((a, b) for a in hs for b in hs if a != b and m.group(1) == f"{a}_minus_{b}"), None)
        if pair is None:
            a, _, b = m.group(1).partition("_minus_")
            pair = (a, b)
        lo, hi = (v.get("interval_95") or [None, None])[:2]
        diffs.append({"a": pair[0], "b": pair[1], "metric": m.group(2), "run": int(m.group(3)),
                      "diff": v.get("difference"), "lo": lo, "hi": hi})
    return rows, diffs


def audit(proxy_rows, forced, model_slug, harnesses):
    out = {}
    for h in harnesses:
        reqs = [r for r in proxy_rows if str(r.get("run", "")).startswith(f"{h}~{model_slug}~")]
        if not reqs:
            continue
        ok = sum(all((r.get("sent") or {}).get(k) == v for k, v in forced.items()) for r in reqs)
        out[h] = {"requests": len(reqs), "forced_ok": ok,
                  "answered_by": dict(Counter(r.get("provider") or "?" for r in reqs if r.get("status") == 200).most_common(3)),
                  "tools": sorted({t for r in reqs for t in r.get("tools") or []}),
                  "http_errors": sum(1 for r in reqs if r.get("status") != 200 or r.get("error")),
                  "error_kinds": dict(Counter(error_kind(r) for r in reqs if r.get("status") != 200 or r.get("error")))}
    return out


def error_kind(r):
    """timeout: the proxy gave up at its own read limit (HTTP 502). late: the server answered, but the
    harness had already hung up (its request timeout), so the reply could not be sent back."""
    err = str(r.get("error") or "")
    if "ReadTimeout" in err:
        return "timeout"
    if "BrokenPipe" in err or "ConnectionReset" in err:
        return "late"
    return f"http {r.get('status')}"


def quote_before_result(paths):
    """Agent Studio sessions where a message held a quote and a tool call that then ran, so the quote was written
    before the agent saw that call's result; and how many of those ended with only such quotes in the final answer."""
    def quotes(text):
        return {q.strip() for q in re.findall(r"QUOTE:\s*(.+)", text or "")}
    early = reused = 0
    for path in paths:
        if not path.exists():
            continue
        t = json.loads(read_text(path)).get("transcript", [])
        pre, last = set(), ""
        for i, e in enumerate(t):
            if e.get("type") != "assistant":
                continue
            last = e.get("content") or ""
            nxt = next((x for x in t[i + 1:] if x.get("type") in ("assistant", "tool_call")), None)
            if quotes(last) and nxt and nxt.get("type") == "tool_call":
                pre |= quotes(last)
        if pre:
            early += 1
            reused += bool(quotes(last)) and quotes(last) <= pre
    return {"sessions": early, "final_reused": reused}


def how_it_worked(rows):
    n = max(len(rows), 1)
    answered = [r for r in rows if r.get("spans")]
    secs = [r.get("seconds") or r.get("wall_s") for r in rows if (r.get("seconds") or r.get("wall_s"))]
    match = Counter()
    for r in rows:
        for m in r.get("match") or []:
            base = m.split("+")[0]
            match[base] += 1
            match.update(f"+{x}" for x in m.split("+")[1:])
    return {"ran": len(rows), "answered": len(answered),
            "quotes": round(sum(r.get("quotes", 0) for r in rows) / n, 2),
            "quotes_total": sum(r.get("quotes", 0) for r in rows),
            "unplaced": sum(r.get("quotes_unmatched", 0) for r in rows),
            "over_budget": sum(bool(r.get("over_budget")) for r in rows),
            "chars": round(sum(r.get("evidence_chars", 0) for r in answered) / max(len(answered), 1)),
            "calls": round(sum(r.get("proxy_calls") or 0 for r in rows) / n, 1),
            "output_tokens": round(sum(r.get("completion_tokens") or 0 for r in rows) / n),
            "prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in rows) / n),
            "seconds": round(sum(secs) / len(secs), 1) if secs else None,
            "format_errors": sum(r.get("format_errors") or 0 for r in rows),
            "http_errors": sum(r.get("http_errors") or 0 for r in rows),
            "status": dict(Counter(str(r.get("status")) for r in rows).most_common(5)),
            "match": dict(match.most_common())}


def withheld_exposed(data, texts, n=8):
    """A check independent of TextGuard: strings on the page holding an 8-word run that occurs in a
    PrivacyQA or MAUD document and in no CUAD or ContractNLI document."""
    def grams(t):
        w = [x.lower() for x in WORD.findall(t)]
        return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    allowed, withheld = set(), set()
    for f, t in texts.items():
        (allowed if file_allowed(f) else withheld).update(grams(t))
        allowed.update(grams(f))  # file names are on the page anyway (data["files"]); a title inside its own document is not a leak
    only = withheld - allowed
    shown = [g for q in data["questions"].values() for g in q["gt"] if g]
    for rep in data["replays"].values():
        for lanes in rep.values():
            for x in lanes.values():
                shown += [s["t"] for s in x["steps"]] + [sp[3] for sp in x["spans"] if sp[3]]
                shown += [u["t"] for u in x["unplaced"]] + [u["file"] for u in x["unplaced"]]
    return [cut(s, 160) for s in shown if grams(s) & only]


def pick_sample(present_by_model, all_present):
    """6 questions per source, seed 174: from the questions every model ran, topped up from the rest."""
    rng = random.Random(SAMPLE_SEED)
    common = set.intersection(*present_by_model) if present_by_model else set()
    sample = []
    for s in SOURCES:
        first = sorted((q for q in common if q.startswith(s + "/")), key=qindex)
        pick = rng.sample(first, min(SAMPLE_PER_SOURCE, len(first)))
        rest = sorted((q for q in all_present - set(first) if q.startswith(s + "/")), key=qindex)
        pick += rng.sample(rest, min(SAMPLE_PER_SOURCE - len(pick), len(rest)))
        sample += sorted(pick, key=qindex)
    return sample


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="output folders of run_benchmark.py --suite legal")
    ap.add_argument("--scores", nargs="*", type=Path, default=[], help="legal_score.py outputs (default: RUN_DIR/legal_scores.json)")
    ap.add_argument("--pending", action="append", default=[], help="a model whose run is not done yet (repeatable)")
    ap.add_argument("--label", action="append", default=[], help="MODEL=LABEL to rename a model on the page")
    ap.add_argument("--run", type=int, default=1, help="which run to report and replay")
    ap.add_argument("--archive", type=Path, default=CACHE / "official.zip")
    ap.add_argument("--legal-eval", type=Path, default=LEGAL_EVAL, help="folder with official_mini.py and the BM25 baseline")
    ap.add_argument("--baseline", type=Path, help="BM25 reference (default: LEGAL_EVAL/official_mini_baseline.json)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--budget-mb", type=float, default=PAGE_BUDGET / 1e6, help="target size of the page data")
    args = ap.parse_args()
    if HERE in args.out.resolve().parents and not (STUDIO / "studio").is_dir():
        print(f"warning: {args.out} is inside the development folder; sync_to_lal.sh would copy it over the published file")

    # Reference spans and documents, from the release (Codex's reader; read-only use).
    sys.path.insert(0, str(args.legal_eval))
    from official_mini import fetch_mini
    selected, corpus = fetch_mini(args.archive)
    texts = {nfc(f): t for f, t in corpus.items()}
    files = sorted(texts)
    fidx = {f: i for i, f in enumerate(files)}
    sha = {f: hashlib.sha256(t.encode("utf-8")).hexdigest() for f, t in texts.items()}
    guard = TextGuard(texts)
    questions, gold = {}, {}
    for source, index, row in selected:
        qid = f"{source}/{index}"
        g = [(nfc(s["file_path"]), s["span"][0], s["span"][1]) for s in row["snippets"]]
        gold[qid] = g
        questions[qid] = {"q": row["query"], "s": source, "g": [[fidx[f], a, b] for f, a, b in g],
                          "gt": [cut(texts[f][a:b], 420) if file_allowed(f) else None for f, a, b in g]}
    source_docs = {s: len({f for q, g in gold.items() if q.startswith(s + "/") for f, _, _ in g}) for s in SOURCES}

    # Run folders: rows, configs and proxy logs, merged across shards and models.
    folders = list(dict.fromkeys(p.resolve() for p in args.runs))  # command-line order: later folders win
    by_key, origin, cfgs, proxy_rows = {}, {}, {}, []
    for d in folders:
        cfg = json.loads(read_text(d / "config.json"))
        if cfg.get("suite") != "legal":
            raise SystemExit(f"{d} is not a legal-suite run (suite={cfg.get('suite')})")
        cfgs[d] = cfg
        for r in json.loads(read_text(d / "results.json")):
            k = (r["model"], r["harness"], int(r["run"]), r["qid"])
            if k in by_key:
                print(f"note: {k} appears twice; using {d.name}")
            by_key[k], origin[k] = r, d
        if (d / "proxy.jsonl").exists():
            proxy_rows += [json.loads(x) for x in (d / "proxy.jsonl").read_text().splitlines() if x.strip()]
    score_paths = list(args.scores) or [d / "legal_scores.json" for d in folders if (d / "legal_scores.json").exists()]
    scores, score_names = load_scores(score_paths, folders)
    meta = model_meta()
    labels = dict(x.split("=", 1) for x in args.label if "=" in x)
    names = {**NAMES, **score_names}

    models_seen = list(dict.fromkeys(m for d in folders for m in cfgs[d]["models"]))
    harnesses_seen = harness_order([h for (_, h, _, _) in by_key] + [h for s in scores.values() for (h, _) in parse_entry(s["entry"])[0]])
    models, present = [], {}
    for model in models_seen:
        slug = model.rsplit("/", 1)[-1]
        mfolders = [d for d in folders if model in cfgs[d]["models"]]
        runs_here = sorted({k[2] for k in by_key if k[0] == model})
        run = args.run if args.run in runs_here else (runs_here[0] if runs_here else args.run)
        rows = {h: [r for k, r in by_key.items() if k[0] == model and k[1] == h and k[2] == run] for h in harnesses_seen}
        rows = {h: v for h, v in rows.items() if v}
        present[model] = {r["qid"] for v in rows.values() for r in v}
        sc = scores.get(model)
        entry_rows, diffs = parse_entry(sc["entry"]) if sc else ({}, [])
        stale = bool(sc) and not {d.name for d in mfolders} <= sc["runs"]
        if not sc:
            print(f"warning: no legal_score.py output covers {model}; its precision and recall are left empty")
        elif stale:
            print(f"warning: the scores for {model} ({sc['file']}) do not cover all its run folders; rerun legal_score.py with all shards")
        forced = {}
        for d in mfolders:
            f = cfgs[d]["forced"].get(slug, {})
            if forced and f != forced:
                print(f"warning: {model} has different forced settings across shards")
            forced = forced or f
        manifests = [cfgs[d].get("corpus_sha256") or {} for d in mfolders]
        harness_out = {}
        for h in harness_order(list(rows) + [x for x, k in entry_rows if k == run]):
            e = entry_rows.get((h, run))
            harness_out[h] = {
                "precision": e["precision"] if e else None, "recall": e["recall"] if e else None,
                "answered": e["answered"] if e else sum(bool(r.get("spans")) for r in rows.get(h, [])),
                "missing": e.get("missing") if e else None,
                "by_source": e.get("by_source", {}) if e else {},
                "work": how_it_worked(rows.get(h, [])),
            }
            if h == "ours" and rows.get(h):
                harness_out[h]["work"]["quote_before_result"] = quote_before_result(
                    origin[(model, h, run, r["qid"])] / "runs" / f"{h}~{slug}~r{run}" / "transcripts" / f"{r['key']}.json"
                    for r in rows[h])
        ran = max((v["work"]["ran"] for v in harness_out.values()), default=0)
        perq = {}
        for h, rs in rows.items():
            for r in rs:
                p = sc["perq"].get((h, run, r["qid"])) if sc else None
                perq.setdefault(r["qid"], {})[h] = [round(p[0], 4) if p else None, round(p[1], 4) if p else None,
                                                    r.get("quotes", 0),
                                                    [[fidx.get(nfc(f), -1), a, b] for f, a, b in r.get("spans") or []],
                                                    str(r.get("status"))]
        cfg0 = cfgs[mfolders[0]]
        models.append({
            "model": model, "label": labels.get(model) or meta.get(model, {}).get("label", slug),
            "maker": meta.get(model, {}).get("maker", ""), "size": meta.get(model, {}).get("size", ""),
            "status": "done" if ran >= len(questions) else "partial", "ran": ran, "run": run,
            "backend": cfg0.get("backend"), "served_by": (cfg0.get("labels") or {}).get(slug) or cfg0.get("backend"),
            "shards": sorted({str(cfgs[d].get("shard") or "all") for d in mfolders}), "folders": [d.name for d in mfolders],
            "forced": forced,
            "limits": {k: cfg0.get(k) for k in ("step_limit", "cmd_timeout", "task_timeout", "request_timeout", "budget_chars", "doc_tool_budget")},
            "corpus_match": min((sum(sha.get(nfc(f)) == v for f, v in mf.items()) for mf in manifests if mf), default=None),
            "scored": bool(sc), "scores_stale": stale, "scores_file": sc["file"] if sc else None,
            "harnesses": harness_out, "diffs": [x for x in diffs if x["run"] == run],
            "audit": audit(proxy_rows, forced, slug, list(rows)), "perq": perq,
        })
    for model in args.pending:
        if model in models_seen:
            print(f"note: {model} has results, so it is not listed as pending")
            continue
        models.append({"model": model, "label": labels.get(model) or meta.get(model, {}).get("label", model.rsplit("/", 1)[-1]),
                       "maker": meta.get(model, {}).get("maker", ""), "size": meta.get(model, {}).get("size", ""),
                       "status": "pending", "harnesses": {}, "diffs": [], "perq": {}})

    # Replays of the fixed sample, trimmed until the page data fits the budget.
    have = [present[m] for m in present if present[m]]
    sample = pick_sample(have, set().union(*have) if have else set())
    baseline_path = args.baseline or args.legal_eval / "official_mini_baseline.json"
    baseline = json.loads(read_text(baseline_path)) if baseline_path.exists() else None
    commits = {s["commit"] for s in scores.values() if s.get("commit")}
    data = {
        "generated": time.strftime("%Y-%m-%d %H:%M"), "test_data": any(m.get("backend") == "fake" for m in models),
        "benchmark": "LegalBench-RAG-mini", "upstream_commit": sorted(commits)[0] if commits else (baseline or {}).get("upstream_commit"),
        "questions_total": len(questions), "documents": len(files), "budget": legal.BUDGET,
        "sources": [{"key": s, **SOURCE_INFO[s], "questions": sum(q["s"] == s for q in questions.values()),
                     "documents": source_docs[s], "text_shown": s in TEXT_SOURCES} for s in SOURCES],
        "harnesses": [{"key": h, "name": names.get(h, h), "short": SHORT.get(h, names.get(h, h))} for h in harnesses_seen],
        "baseline": baseline and {"method": baseline.get("method"), "precision": baseline["precision"], "recall": baseline["recall"],
                                  "answered": baseline.get("queries"), "by_source": baseline.get("by_source", {})},
        "files": files, "file_len": [len(texts[f]) for f in files], "questions": questions, "models": models,
        "sample": sample, "sample_rule": {"per_source": SAMPLE_PER_SOURCE, "seed": SAMPLE_SEED}, "replays": {},
    }
    scale = 1.0
    for _ in range(8):
        c = {k: max(80, int(v * scale)) for k, v in CUTS.items()}
        replays = {}
        for m in models:
            if m["status"] == "pending":
                continue
            slug, run, rep = m["model"].rsplit("/", 1)[-1], m["run"], {}
            for qid in sample:
                lanes = {}
                for h in m["harnesses"]:
                    k = (m["model"], h, run, qid)
                    if k in by_key:
                        sc = scores.get(m["model"])
                        lanes[h] = lane(by_key[k], sc["perq"].get((h, run, qid)) if sc else None, origin[k], slug, h, run,
                                        texts, set(files), fidx, guard, gold[qid], c)
                if lanes:
                    rep[qid] = lanes
            replays[m["model"]] = rep
        data["replays"] = replays
        text = SCRUB(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        if len(text.encode()) <= args.budget_mb * 1e6:
            break
        scale *= 0.75
        print(f"page data {len(text.encode()) / 1e6:.2f} MB is over the budget; trimming replay steps harder")
    if len(text.encode()) > args.budget_mb * 1e6:
        print(f"warning: page data is still {len(text.encode()) / 1e6:.2f} MB after trimming the replays")
    exposed = withheld_exposed(data, texts)
    if exposed:
        raise SystemExit(f"withheld document text would be shown: {exposed[:3]}")
    leaks = SCRUB.leaks(text)
    if leaks:
        raise SystemExit(f"user paths or names left after scrubbing: {sorted(set(leaks))[:5]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text.encode()) / 1e6:.2f} MB): {sum(m['status'] != 'pending' for m in models)} model(s) with "
          f"results, {sum(m['status'] == 'pending' for m in models)} pending, {len(sample)} replay questions"
          + (f", replay text cut to {scale:.0%}" if scale < 1 else "") + (" [TEST DATA: scripted model]" if data["test_data"] else ""))


if __name__ == "__main__":
    main()
