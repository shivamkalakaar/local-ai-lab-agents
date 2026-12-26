"""Locate gold evidence text in a corpus document as a character span.

Matching runs on a skeleton of both texts: Unicode NFKC, case folded, and only letters and digits kept. The skeleton
ignores whitespace, punctuation, thousands separators, table cell borders and zero-width characters, which is where
benchmark evidence and the corpus text usually differ. Each skeleton character maps back to its character offset in
the original text, so a match becomes a span in the unchanged corpus text.

A needle is located in three steps; each dataset fixes its Rules in its converter:
1. exact: the whole needle skeleton occurs in the search range (the occurrence nearest to `near` wins);
2. fuzzy: the needle skeleton is cut into pieces (8 to 32 skeleton characters); the window of the document that
   holds the most needle characters in matched pieces is found, and the longest run of pieces matched in order
   inside it gives the span. An unmatched head or tail of the needle is added to the span when it is at least half
   similar (difflib ratio) to the neighbouring document text. The match is accepted when the skeleton of the span
   has a difflib similarity ratio of at least Rules.min_similarity to the needle skeleton, and the span is at most
   Rules.stretch times the needle skeleton plus Rules.slack characters long. (The pieces only find the candidate
   span: a needle of 80 skeleton characters has about 10 pieces, so one changed character would already cost a
   tenth of a piece count, while it costs about one percent of the similarity ratio);
3. otherwise the needle is not located and the converter records why.
Leading and trailing punctuation of the needle (for example "$", "(" or ".") is added to the span when the corpus
text has the same characters next to it.
"""
import difflib
import re
import unicodedata
from array import array
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

WORD = re.compile(r"[^\W_]+")
EDGE_LEAD = re.compile(r"^[^\w\s]+")
EDGE_TRAIL = re.compile(r"[^\w\s]+$")


def skeleton(text, fold=True):
    """(skeleton, positions): letters and digits of `text` after NFKC (and case folding), and for every skeleton
    character the offset of the source character it came from."""
    parts, pos = [], array("q")
    for m in WORD.finditer(text):
        word, start = m.group(), m.start()
        if word.isascii():
            parts.append(word.lower() if fold else word)
            pos.extend(range(start, m.end()))
            continue
        for k, ch in enumerate(word):
            out = unicodedata.normalize("NFKC", ch)
            if fold:
                out = out.casefold()
            out = "".join(c for c in out if c.isalnum())
            parts.append(out)
            pos.extend([start + k] * len(out))
    return "".join(parts), pos


@dataclass(frozen=True)
class Rules:
    fuzzy: bool = True
    min_similarity: float = 0.9  # difflib ratio between the needle and span skeletons
    piece: int = 32        # longest piece, in skeleton characters
    min_piece: int = 8
    min_fuzzy: int = 24    # needles with shorter skeletons must match exactly
    stretch: float = 1.3   # longest accepted span: stretch * needle skeleton length + slack
    slack: int = 300
    max_hits: int = 200    # pieces with more occurrences in the search range are not used


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    similarity: float     # 1.0 for exact matches
    method: str           # "exact" or "fuzzy"
    occurrences: int = 1  # exact matches: how many occurrences the search range held


class Haystack:
    """A document text with its skeleton, built once and searched many times."""

    def __init__(self, text, fold=True):
        self.text, self.fold = text, fold
        self.sk, self.pos = skeleton(text, fold)

    def skel_index(self, offset):
        """The first skeleton index at or after a character offset."""
        return bisect_left(self.pos, offset)

    def chars(self, i, j):
        return self.pos[i], self.pos[j - 1] + 1

    def locate(self, needle, rules=Rules(), lo=0, hi=None, near=None):
        return locate(self, needle, rules, lo, hi, near)


def find_all(haystack, sub, lo, hi, cap):
    hits, i = [], haystack.find(sub, lo, hi)
    while i >= 0 and len(hits) < cap:
        hits.append(i)
        i = haystack.find(sub, i + 1, hi)
    return hits


def pieces_of(n, rules):
    size = max(rules.min_piece, min(rules.piece, len(n) // 8))
    cuts = list(range(0, len(n), size))
    if len(cuts) > 1 and len(n) - cuts[-1] < size // 2:
        cuts.pop()
    return [(o, n[o:(cuts[k + 1] if k + 1 < len(cuts) else len(n))]) for k, o in enumerate(cuts)]


def longest_chain(hits):
    """Longest run of hits (sorted by position) whose piece indices strictly increase."""
    tails, links, best = [], [None] * len(hits), []
    for k, (_, j) in enumerate(hits):
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if hits[tails[mid]][1] < j:
                lo = mid + 1
            else:
                hi = mid
        links[k] = tails[lo - 1] if lo else None
        if lo == len(tails):
            tails.append(k)
        else:
            tails[lo] = k
    k = tails[-1] if tails else None
    while k is not None:
        best.append(hits[k])
        k = links[k]
    return best[::-1]


def similar(a, b):
    return bool(a) and len(b) == len(a) and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.5


def snap(text, a, b, needle):
    """Add the needle's leading and trailing punctuation when the corpus text has the same characters there."""
    s = needle.strip()
    lead, trail = EDGE_LEAD.search(s), EDGE_TRAIL.search(s)
    for ch in reversed(lead.group() if lead else ""):
        if a > 0 and text[a - 1] == ch:
            a -= 1
        else:
            break
    for ch in trail.group() if trail else "":
        if b < len(text) and text[b] == ch:
            b += 1
        else:
            break
    return a, b


def locate(hay, needle, rules=Rules(), lo=0, hi=None, near=None):
    n, _ = skeleton(needle, hay.fold)
    if not n or not hay.sk:
        return None
    lo_s = hay.skel_index(lo) if lo else 0
    hi_s = hay.skel_index(hi) if hi is not None else len(hay.sk)
    near_s = hay.skel_index(near) if near is not None else None
    exact = find_all(hay.sk, n, lo_s, hi_s, 10_000)
    if exact:
        i = exact[0] if near_s is None else min(exact, key=lambda h: (abs(h - near_s), h))
        a, b = hay.chars(i, i + len(n))
        return Match(*snap(hay.text, a, b, needle), 1.0, "exact", len(exact))
    if not rules.fuzzy or len(n) < rules.min_fuzzy:
        return None
    pieces = pieces_of(n, rules)
    hits = []
    for j, (_, piece) in enumerate(pieces):
        found = find_all(hay.sk, piece, lo_s, hi_s, rules.max_hits + 1)
        if len(found) <= rules.max_hits:
            hits += [(h, j) for h in found]
    if not hits:
        return None
    hits.sort()
    width = int(rules.stretch * len(n)) + rules.slack
    counts, weight, left, best = defaultdict(int), 0, 0, None
    for right, (h, j) in enumerate(hits):
        if counts[j] == 0:
            weight += len(pieces[j][1])
        counts[j] += 1
        while h + len(pieces[j][1]) - hits[left][0] > width:
            jl = hits[left][1]
            counts[jl] -= 1
            if counts[jl] == 0:
                weight -= len(pieces[jl][1])
            left += 1
        centre = (hits[left][0] + h) // 2
        key = (weight, -abs(centre - near_s) if near_s is not None else 0)
        if best is None or key > best[0]:
            best = (key, left, right)
    _, left, right = best
    chain = longest_chain(hits[left:right + 1])
    s = chain[0][0]
    e = max(h + len(pieces[j][1]) for h, j in chain)
    first, last = chain[0][1], chain[-1][1]
    head = n[:pieces[first][0]]
    if head and s - len(head) >= lo_s and similar(head, hay.sk[s - len(head):s]):
        s -= len(head)
    tail_start = pieces[last][0] + len(pieces[last][1])
    tail = n[tail_start:]
    if tail and e + len(tail) <= hi_s and similar(tail, hay.sk[e:e + len(tail)]):
        e += len(tail)
    if e - s > width:
        return None
    ratio = difflib.SequenceMatcher(None, n, hay.sk[s:e], autojunk=False).ratio()
    if ratio < rules.min_similarity:
        return None
    a, b = hay.chars(s, e)
    return Match(*snap(hay.text, a, b, needle), round(ratio, 4), "fuzzy")
