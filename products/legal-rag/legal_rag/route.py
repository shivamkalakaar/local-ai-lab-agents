"""Route a named-document prefix using only corpus metadata."""
import math
import re
from collections import Counter
from urllib.parse import unquote

STOP = set("what is does as did has have are was will this that which how it shall would be can a an and between by consider dated for from in of on or s the to with inc llc ltd corp corporation co agreement document company parent target".split())

# Defaults carried over from the first implementation. No record shows how they were chosen, so they are not
# validated. Re-select them on the dev split with eval/route_sweep.py and pass the result with --route-min-score
# and --route-min-margin.
MIN_SCORE = .44
MIN_MARGIN = .07


def terms(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", unquote(text))
    return set(re.findall(r"[^\W_]+", text.casefold())) - STOP


def split_query(query):
    match = re.match(r"^\s*(?:consider|given|under|in|according to)\s+(.+?)[;:]\s*(.+)$", query, re.I | re.S)
    return match.groups() if match else ("", query)


def accept(score, margin, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
    """A route is used only if its score is high enough and it leads the runner-up by enough."""
    return not (score < min_score or margin < min_margin)


class Router:
    def __init__(self, docs, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
        if not 0 <= min_score <= 1 or not 0 <= min_margin <= 1:
            raise ValueError("Routing thresholds must lie in [0,1]")
        self.docs = docs
        self.min_score, self.min_margin = min_score, min_margin
        self.features = {d["doc_id"]: terms(d["title"] + " " + d["summary"]) for d in docs}
        counts = Counter(t for features in self.features.values() for t in features)
        self.weights = {t: math.log((1 + len(docs)) / (n + .5)) for t, n in counts.items()}

    def top(self, query):
        """(score, doc_id, margin over the runner-up) for the best document, or None without a usable prefix."""
        prefix, _ = split_query(query)
        words = terms(prefix)
        if not words:
            return None
        weights = {t: self.weights.get(t, math.log(1 + len(self.docs))) for t in words}
        denom = sum(weights.values())
        ranks = sorted(((sum(weights[t] for t in words & features) / denom, doc_id)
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
        return dict(doc_id=doc_id, title=title, score=score)
