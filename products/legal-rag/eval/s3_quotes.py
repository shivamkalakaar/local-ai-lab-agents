"""Source: harness_benchmark/legal.py, original S3 quotation matching and budget."""
import re
import unicodedata
from array import array
from functools import lru_cache

BUDGET = 2048
MIN_QUOTE = 10
MIN_PART = 15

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


def answer_to_spans(answer, texts):
    """Everything the scorer and the report need from one answer (no gold involved)."""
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
