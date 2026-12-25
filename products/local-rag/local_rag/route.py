"""Routers restrict a query to the documents it names, using only corpus metadata.

- prefix (legal preset): a "Consider X; ..." prefix is matched to document titles and summaries. This is the router
  of the measured legal configuration and keeps its tokenization and stop words unchanged.
- entity (finance preset): a company name or ticker anywhere in the question selects that company's filings, and a
  form type (10-K, 10-Q, ...) or fiscal year narrows them. Form names such as "10-K" stay one token.
- none (general preset): no automatic routing; the user picks documents.
"""
import math
import re
from collections import Counter
from urllib.parse import unquote

STOP = set("what is does as did has have are was will this that which how it shall would be can a an and between by consider dated for from in of on or s the to with inc llc ltd corp corporation co agreement document company parent target".split())
WORDS_STOP = set("a an and are as at be by can did do does for from has have how in is it its of on or s the to was "
                 "were what when which who will with".split())
SUFFIXES = set("inc incorporated corp corporation co company companies ltd limited llc lp plc holdings holding group "
               "the sa ag nv se".split())

# Defaults of the prefix router before any selection; the legal preset sets the values selected on its dev split.
MIN_SCORE = .44
MIN_MARGIN = .07


def terms(text):
    """Tokens of the prefix router, unchanged from the measured legal configuration ("10-K" becomes "10" and "k")."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", unquote(text))
    return set(re.findall(r"[^\W_]+", text.casefold())) - STOP


DASHES = re.compile(r"[‐‑‒–—−]")
FORM = re.compile(r"\b(10-?k(?:/a)?|10-?q(?:/a)?|8-?k|20-?f|40-?f|6-?k|s-?1|def\s*14a)\b", re.I)


def normalize_form(value):
    value = re.sub(r"\s+", "", DASHES.sub("-", value or "").upper())
    match = re.fullmatch(r"(10|20|40|8|6)-?([KQF])(/A)?", value) or re.fullmatch(r"(S)-?(1)()", value)
    return f"{match[1]}-{match[2]}{match[3] or ''}" if match else value


def words(text):
    """Tokens for search highlighting and the entity router. Hyphenated names such as "10-K" stay one token."""
    text = DASHES.sub("-", unquote(text)).casefold()
    return set(re.findall(r"[^\W_]+(?:-[^\W_]+)*", text)) - WORDS_STOP


def split_query(query):
    match = re.match(r"^\s*(?:consider|given|under|in|according to)\s+(.+?)[;:]\s*(.+)$", query, re.I | re.S)
    return match.groups() if match else ("", query)


def accept(score, margin, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
    """A route is used only if its score is high enough and it leads the runner-up by enough."""
    return not (score < min_score or margin < min_margin)


def check(min_score, min_margin):
    if not 0 <= min_score <= 1 or not 0 <= min_margin <= 1:
        raise ValueError("Routing thresholds must lie in [0,1]")


class NoRouter:
    kind = "none"
    tokens = staticmethod(words)

    def __init__(self, docs=(), min_score=MIN_SCORE, min_margin=MIN_MARGIN):
        check(min_score, min_margin)
        self.docs, self.min_score, self.min_margin = list(docs), min_score, min_margin

    def route(self, query):
        return None

    def question(self, query):
        return query


class Router(NoRouter):
    """The prefix router of the legal preset."""
    kind = "prefix"
    tokens = staticmethod(terms)

    def __init__(self, docs, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
        super().__init__(docs, min_score, min_margin)
        self.features = {d["doc_id"]: terms(d["title"] + " " + d["summary"]) for d in self.docs}
        counts = Counter(t for features in self.features.values() for t in features)
        self.weights = {t: math.log((1 + len(self.docs)) / (n + .5)) for t, n in counts.items()}

    def top(self, query):
        """(score, doc_id, margin over the runner-up) for the best document, or None without a usable prefix."""
        prefix, _ = split_query(query)
        found = terms(prefix)
        if not found:
            return None
        weights = {t: self.weights.get(t, math.log(1 + len(self.docs))) for t in found}
        denom = sum(weights.values())
        ranks = sorted(((sum(weights[t] for t in found & features) / denom, doc_id)
                        for doc_id, features in self.features.items()), reverse=True)
        if not ranks:
            return None
        margin = ranks[0][0] - ranks[1][0] if len(ranks) > 1 else math.inf
        return ranks[0][0], ranks[0][1], margin

    def route(self, query):
        best = self.top(query)
        if not best or not accept(best[0], best[2], self.min_score, self.min_margin):
            return None
        score, doc_id, _ = best
        title = next(d["title"] for d in self.docs if d["doc_id"] == doc_id)
        return dict(doc_id=doc_id, title=title, score=score, doc_ids=[doc_id])

    def question(self, query):
        return split_query(query)[1]


def fiscal_years(query):
    years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", query)}
    years |= {2000 + int(y) for y in re.findall(r"\bfy\s*'?(\d{2})\b", query, re.I)}
    return {str(y) for y in years}


class EntityRouter(NoRouter):
    """The finance router. Documents carry meta fields company, ticker, form and fiscal_year (from the corpus
    manifest or the filing's dei facts). The score of a company is 1 for its ticker, otherwise the weighted share of
    its name's words that occur in the question. Every company at or above min_score is kept, so a comparison of two
    companies routes to both. min_margin is not used."""
    kind = "entity"

    def __init__(self, docs, min_score=.5, min_margin=0.0):
        super().__init__(docs, min_score, min_margin)
        self.companies = {}
        for d in self.docs:
            meta = d.get("meta") or {}
            company = (meta.get("company") or "").strip()
            if company:
                entry = self.companies.setdefault(company.casefold(), dict(name=company, tickers=set(), docs=[]))
                if meta.get("ticker"):
                    entry["tickers"] |= {t.strip().upper() for t in re.split(r"[,\s]+", meta["ticker"]) if t.strip()}
                entry["docs"].append(d)
        for entry in self.companies.values():
            entry["words"] = words(entry["name"]) - SUFFIXES
        counts = Counter(w for e in self.companies.values() for w in e["words"])
        self.weights = {w: math.log((1 + len(self.companies)) / (n + .5)) + 1 for w, n in counts.items()}

    def score(self, entry, found, tickers):
        if entry["tickers"] & tickers:
            return 1.0
        total = sum(self.weights[w] for w in entry["words"])
        return sum(self.weights[w] for w in entry["words"] & found) / total if total else 0.0

    def route(self, query):
        if not self.companies:
            return None
        found = words(query)
        tickers = {t for t in re.findall(r"(?<![\w$])\$?([A-Z]{2,5}(?:\.[A-Z])?)\b", query)}
        tickers |= set(re.findall(r"\$([A-Z]{1,5})\b", query))
        tickers |= set(re.findall(r"\b(?:NYSE|NASDAQ|Nasdaq|ticker)\s*:?\s*([A-Z]{1,5})\b", query))
        scored = sorted(((self.score(e, found, tickers), key) for key, e in self.companies.items()), reverse=True)
        chosen = [(s, key) for s, key in scored if s >= max(self.min_score, 1e-9)]
        if not chosen:
            return None
        forms = {normalize_form(f) for f in FORM.findall(DASHES.sub("-", query))}
        years = fiscal_years(query)
        docs = []
        for _, key in chosen:
            candidates = self.companies[key]["docs"]
            for wanted, field, norm in ((forms, "form", normalize_form), (years, "fiscal_year", str)):
                narrowed = [d for d in candidates if norm((d.get("meta") or {}).get(field, "")) in wanted]
                if wanted and narrowed:
                    candidates = narrowed
            docs += candidates
        first = docs[0]
        return dict(doc_id=first["doc_id"], title=first["title"], score=chosen[0][0],
                    doc_ids=[d["doc_id"] for d in docs])


ROUTERS = {"prefix": Router, "entity": EntityRouter, "none": NoRouter}


def make_router(kind, docs, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
    if kind not in ROUTERS:
        raise ValueError(f"Unknown router {kind}")
    return ROUTERS[kind](docs, min_score, min_margin)
