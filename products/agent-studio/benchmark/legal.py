"""The legal suite of the harness benchmark: LegalBench-RAG-mini (776 questions, 72 documents).

Both harnesses get the same corpus (read-only) and the same question text. Each answers with exact
quotes and the file each quote comes from, at most 2,048 characters in all. This module turns those
quotes into character spans [file, start, end], the form the authors' scorer reads. The gold spans
are never on the machine that runs the harnesses: legal_score.py scores the spans afterwards with
the authors' code (Codex's ../legal_eval/official_mini.py reads the gold from the release archive).

The agent inputs (corpus/ and queries.jsonl, no gold) come from
    legal_eval/official_mini.py <archive> <upstream checkout> --export <dir>
On the Mac they are in ~/Library/Caches/Tinkering/legalbench-rag/official-mini-agent.

Quote matching, applied the same way to both harnesses:
  1. the quote exactly as written, in the file it names;
  2. the same, ignoring differences in spacing and line breaks, curly versus straight quote marks,
     dash types, and then upper versus lower case;
  3. a quote with an ellipsis ("..." or "…") is split there and each part of 15 or more characters
     is matched on its own;
  4. if the named file does not hold the quote (or names no file of the corpus), the quote is
     looked up in every file and kept only if exactly one file holds it.
A quote that appears more than once in a file is taken at its first occurrence. Quotes under 10
characters are not matched (too short to place). Spans are merged, then cut to the budget in the
order the answer gave them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from array import array
from functools import lru_cache
from pathlib import Path

SOURCES = ("privacy_qa", "contractnli", "maud", "cuad")  # the upstream order
BUDGET = 2048
MIN_QUOTE = 10
MIN_PART = 15
DEFAULT_DIR = (Path.home() / "Library" / "Caches" / "Tinkering" / "legalbench-rag" / "official-mini-agent"
               if sys.platform == "darwin" else
               Path(os.environ.get("SCRATCH", "/tmp")) / "legal" / "official-mini-agent")

TASK = """You are helping a lawyer find evidence in a set of legal documents. The folder corpus/ holds 72 plain-text documents in four subfolders: contractnli/ (non-disclosure agreements), cuad/ (commercial contracts), maud/ (merger agreements) and privacy_qa/ (privacy policies of apps and websites).

Question: {query}

Find the passages that answer the question and reply with exact quotes copied from the documents, not a summary. Give each quote in this form:

FILE: <the document's path inside corpus/, for example cuad/Some Agreement.txt>
QUOTE: <the exact text, copied character for character>

Quote only what answers the question: the relevant sentences or clauses, not whole pages. All quotes together may be at most 2,048 characters; text beyond that is ignored."""

DELIVERY = {
    "ours": "\n\nGive the quotes as your final answer, in the form above.",
    "mini": ("\n\nWhen you have the quotes, write them to answer.txt in the current directory, in the form above, "
             "then finish with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."),
}

# Our harness's tool descriptions for this corpus (the Cardinal ones name the company's documents).
# The functions are the same: BM25 search over paragraphs, verbatim line windows, the jailed terminal.
DESCRIPTIONS = {
    "search_docs": ("BM25 keyword search over the legal documents. Returns up to k short passages, each with the "
                    "doc_id (the file's path inside corpus/), the line number and an excerpt. Excerpts can be cut "
                    "short: read the lines with read_doc before you quote them."),
    "read_doc": ("Read part of one document, word for word: whole lines from start_line (default 1), about 700 "
                 "tokens. The footer gives the next start_line. Use the line number from a search_docs result to "
                 "jump to the right place."),
    "run_terminal": ("Run one shell command in a sandbox (no network) whose working directory holds corpus/ (the "
                     "documents as .txt files in the subfolders contractnli/, cuad/, maud/ and privacy_qa/). Use it "
                     "to list files or find exact wording. Allowed programs include python3, grep, wc, sort, uniq, "
                     "head, tail, sed, awk, cut. Here-documents (<<EOF) and $(...) are rejected: put multi-line "
                     "Python inside python3 -c '...' (use double quotes inside). Large output is cut and saved to a "
                     "file you can grep."),
}


# ---------------------------------------------------------------- tasks and corpus

def key_of(qid):
    return qid.replace("/", "-")  # privacy_qa/0 -> privacy_qa-0 (keys name folders)


def load_tasks(legal_dir=DEFAULT_DIR):
    """The 776 questions in the upstream order, as single-turn tasks of the benchmark."""
    out = []
    for line in (Path(legal_dir) / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            out.append({"key": key_of(q["id"]), "qid": q["id"], "kind": q["id"].split("/")[0],
                        "turns": [{"id": key_of(q["id"]), "question": q["query"], "answers": None}]})
    return out


def task_text(question, harness):
    return TASK.format(query=question) + DELIVERY[harness]


def use_task_file(legal_dir):
    """Use legal_dir/task.txt as the task template if the folder has one (the S8 post-training corpora,
    which hold a different number of documents). The LegalBench-RAG-mini folder has none, so its task
    text is unchanged. Returns the template in use."""
    global TASK
    f = Path(legal_dir) / "task.txt"
    if f.is_file():
        TASK = f.read_text(encoding="utf-8")
    return TASK


def corpus_files(corpus):
    corpus = Path(corpus)
    return sorted((p.relative_to(corpus).as_posix(), p) for p in corpus.rglob("*.txt"))


def stage_corpus(legal_dir, dest):
    """Copy the corpus once per job to dest (read-only files) and return {path: sha256}."""
    manifest = {}
    for rel, src in corpus_files(Path(legal_dir) / "corpus"):
        target = Path(dest) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        os.chmod(target, 0o444)
        manifest[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
    return manifest


def link_corpus(master, work):
    """Give one workspace its corpus/ folder: hard links to the read-only master copy (no extra
    disk), or copies where the file system cannot link."""
    for rel, src in corpus_files(master):
        target = Path(work) / "corpus" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(src, target)
            except OSError:
                shutil.copyfile(src, target)
    return Path(work)


def corpus_changed(master, manifest):
    """Files of the master copy whose content changed during the run (should be none)."""
    now = {rel: hashlib.sha256(p.read_bytes()).hexdigest() for rel, p in corpus_files(master)}
    return sorted(rel for rel in set(manifest) | set(now) if manifest.get(rel) != now.get(rel))


def load_docs(corpus):
    """The corpus in the form our harness's document tools take (cs329z_hw1.data.load_docs):
    doc_id is the path inside corpus/, the title is the file name without .txt."""
    return [{"doc_id": rel, "title": Path(rel).stem, "text": p.read_text(encoding="utf-8")}
            for rel, p in corpus_files(corpus)]


@lru_cache(maxsize=None)
def corpus_texts(corpus):
    return {rel: p.read_text(encoding="utf-8") for rel, p in corpus_files(corpus)}


# ---------------------------------------------------------------- answer -> spans

_FILE = re.compile(r"^\W{0,4}FILE\W{0,4}\s*:\s*(.*)$", re.I)  # not "Source:": CUAD pages end with one
_QUOTE = re.compile(r"^\W{0,4}QUOTE\W{0,4}\s*:\s*(.*)$", re.I)
_WRAP = "\"'`“”‘’«»"
_ELLIPSIS = re.compile(r"\s*(?:\.\s?\.\s?\.|…|\[\s*(?:\.\s?\.\s?\.|…)\s*\])\s*")
_CHARS = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
          "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
          "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
          " ": " ", " ": " ", " ": " ", "­": ""}


def parse_evidence(text):
    """[(file or None, quote)] from an answer written as FILE: / QUOTE: blocks. A quote runs until
    the next FILE: or QUOTE: line. Markdown fences and wrapping quote marks are removed."""
    items, file, quote = [], None, None

    def close():
        if quote is not None:
            q = "\n".join(quote).strip()
            while len(q) >= 2 and q[0] in _WRAP and q[-1] in _WRAP:
                q = q[1:-1].strip()
            if q:
                items.append((file, q))

    for line in (text or "").splitlines():
        if line.strip().startswith("```"):
            continue
        m = _FILE.match(line)
        if m:
            close()
            quote = None
            file = m.group(1).strip().strip(_WRAP + "*").strip() or None
            continue
        m = _QUOTE.match(line)
        if m:
            close()
            quote = [m.group(1)]
            continue
        if quote is not None:
            quote.append(line)
    close()
    return items


def resolve_file(name, files):
    """The corpus path a FILE: line means: exact, without a corpus/ prefix, Unicode-normalized,
    by file name alone, or by file name without case. None if it names no file (or several)."""
    if not name:
        return None
    n = unicodedata.normalize("NFC", name.strip()).replace("\\", "/")
    n = re.sub(r"^(?:\./)?(?:corpus/)", "", n)
    if n in files:
        return n
    if n + ".txt" in files:
        return n + ".txt"
    for f in (lambda x: x, lambda x: x.casefold()):
        base = f(n.rsplit("/", 1)[-1].removesuffix(".txt"))
        hits = [p for p in files if f(p.rsplit("/", 1)[-1].removesuffix(".txt")) == base]
        if len(hits) == 1:
            return hits[0]
    return None


def _normalize(text, fold):
    """(normalized text, map from each normalized character to its index in text). Runs of
    whitespace become one space; quote marks and dashes become their plain forms."""
    out, where, space = [], array("i"), False
    for i, ch in enumerate(text):
        ch = _CHARS.get(ch, ch)
        if not ch:
            continue
        if ch.isspace():
            if not space and out:
                out.append(" ")
                where.append(i)
            space = True
            continue
        space = False
        if fold:
            low = ch.lower()
            ch = low if len(low) == 1 else ch
        out.append(ch)
        where.append(i)
    return "".join(out), where


@lru_cache(maxsize=256)
def _normalized_doc(text, fold):
    return _normalize(text, fold)


def _find(quote, text):
    """(start, end, how) of quote in text, or None."""
    i = text.find(quote)
    if i >= 0:
        return i, i + len(quote), "exact"
    for fold, how in ((False, "spacing"), (True, "spacing+case")):
        q, _ = _normalize(quote, fold)
        q = q.strip()
        if len(q) < MIN_QUOTE:
            return None
        doc, where = _normalized_doc(text, fold)
        j = doc.find(q)
        if j >= 0:
            return where[j], where[j + len(q) - 1] + 1, how
    return None


def locate(file, quote, texts):
    """Spans for one quote: [(file, start, end, how)], possibly several for an ellipsis quote."""
    if len(_normalize(quote, False)[0].strip()) < MIN_QUOTE:
        return []
    parts = [quote]
    if _ELLIPSIS.search(quote):
        parts = [p for p in _ELLIPSIS.split(quote) if len(_normalize(p, False)[0].strip()) >= MIN_PART]
    spans = []
    for part in parts:
        hit = None
        if file in texts:
            hit = _find(part, texts[file])
            if hit:
                hit = (file, *hit)
        if hit is None:
            found = [(f, h) for f, t in texts.items() if f != file for h in [_find(part, t)] if h]
            if len(found) == 1:
                f, h = found[0]
                hit = (f, h[0], h[1], h[2] + "+other-file")
        if hit:
            spans.append((*hit[:3], hit[3] + ("+ellipsis" if len(parts) > 1 or part is not quote else "")))
    return spans


def apply_budget(spans, budget=BUDGET):
    """Merge overlapping spans, then keep them in answer order until the character budget."""
    merged = []
    for f, a, b in spans:  # merge with any earlier span of the same file that it touches
        for m in merged:
            if m[0] == f and a <= m[2] and m[1] <= b:
                m[1], m[2] = min(m[1], a), max(m[2], b)
                break
        else:
            merged.append([f, a, b])
    changed = True
    while changed:  # a widened span can now touch another one
        changed = False
        for i, x in enumerate(merged):
            for y in merged[i + 1:]:
                if x[0] == y[0] and x[1] <= y[2] and y[1] <= x[2]:
                    x[1], x[2] = min(x[1], y[1]), max(x[2], y[2])
                    merged.remove(y)
                    changed = True
                    break
            if changed:
                break
    kept, used = [], 0
    for f, a, b in merged:
        if used >= budget:
            break
        b = min(b, a + budget - used)
        kept.append([f, a, b])
        used += b - a
    total = sum(b - a for _, a, b in merged)
    return kept, total


def answer_to_spans(answer, corpus):
    """Everything the scorer and the report need from one answer (no gold involved)."""
    texts = corpus_texts(str(corpus))
    files = set(texts)
    items = parse_evidence(answer)
    spans, hows, unmatched = [], [], 0
    for name, quote in items:
        found = locate(resolve_file(name, files), quote, texts)
        if not found:
            unmatched += 1
        for f, a, b, how in found:
            spans.append((f, a, b))
            hows.append(how)
    kept, total = apply_budget(spans)
    return {"spans": kept, "quotes": len(items), "quotes_unmatched": unmatched, "match": hows,
            "evidence_chars": sum(b - a for _, a, b in kept), "quoted_chars": total, "over_budget": total > BUDGET}
