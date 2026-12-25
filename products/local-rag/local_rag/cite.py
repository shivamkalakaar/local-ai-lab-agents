"""Only units (sentences and table rows) actually delivered in this answer session are admissible.

The model never sees the stable unit IDs, which carry 24 hexadecimal characters. Each unit delivered in a session
receives a short alias (S1, S2, ...) in order of first delivery, and keeps that alias if it is delivered again.
Answers cite aliases only; resolve() maps them back to the stable IDs used in the API output. A table row is shown
with its column headers and units; its citation keeps the exact text of the row.
"""
import json
import math

from . import compute
from .sentences import number

BUDGET = 58000  # characters of evidence shown to the model in one session


def display(text):
    # Line breaks inside a sentence would break the one-line evidence format. Citations keep the exact text.
    return " ".join(text.split())


def parse_answer(content):
    """The model's JSON answer. Accepts a bare object, or one wrapped in a Markdown code fence or short text, as
    models often add; anything else is a ValueError that the caller turns into one retry. The answer text is never
    logged."""
    text = (content or "").strip()
    if not text:
        raise ValueError("The answer was empty")
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except ValueError:
            pass
    raise ValueError("The answer is not a JSON object")


class Evidence:
    def __init__(self):
        self.sentences = {}  # stable ID -> citation record
        self.shown = {}      # stable ID -> the text the model saw (a table row with its headers)
        self.alias = {}      # stable ID -> alias
        self.stable = {}     # alias -> stable ID
        self.characters = 0

    def present(self, passages):
        blocks = []
        for p in passages:
            header = f"Document {p['doc_id']}"
            lines = []
            for s in p["sentences"]:
                sid = s["sid"]
                text = p["text"][s["start"] - p["start"]:s["end"] - p["start"]]
                shown = s.get("display") or text
                alias = self.alias.get(sid) or f"S{len(self.alias) + 1}"
                line = f"[{alias}] sentence {number(sid)}: {display(shown)}"
                cost = len(line) + 1 + (0 if lines else len(header) + 2)
                if self.characters + cost > BUDGET:
                    continue
                if sid not in self.alias:
                    self.alias[sid] = alias
                    self.stable[alias] = sid
                lines.append(line)
                self.characters += cost
                self.sentences[sid] = dict(doc_id=p["doc_id"], title=p["title"], start=s["start"], end=s["end"],
                                           text=text, page=s.get("page", 0), kind=s.get("kind", "sentence"))
                self.shown[sid] = shown
            if lines:
                blocks.append("\n".join([header, *lines]))
        return "\n\n".join(blocks) or "No sentences returned."

    def lookup(self, alias):
        """The stable ID for an alias shown in this session, or None. Surrounding brackets are tolerated."""
        key = alias.strip()
        if len(key) > 2 and key[0] == "[" and key[-1] == "]":
            key = key[1:-1].strip()
        return self.stable.get(key)

    def known(self, cited):
        unknown = [a[:40] for a in cited if self.lookup(a) is None]
        if unknown:
            raise ValueError(f"Unknown sentence ID {', '.join(unknown[:4])}. Cite only the bracketed IDs "
                             "shown with the evidence, such as S1")
        return list(dict.fromkeys(self.lookup(a) for a in cited))

    def resolve(self, content, verify, threshold, tolerance=None):
        """Claims with stable IDs and support scores. With a tolerance, a claim may carry a "compute" object; its
        arithmetic is checked in code (compute.py) and the support model is not asked about it. Without one, as in
        the legal preset, a "compute" object is ignored."""
        data = parse_answer(content)
        if not isinstance(data, dict) or not isinstance(data.get("claims"), list) or len(data["claims"]) > 16:
            raise ValueError("Return an object with at most 16 claims")
        claims, citations = [], {}
        for item in data["claims"]:
            if not isinstance(item, dict):
                raise ValueError("Invalid claim")
            text, cited = item.get("text"), item.get("sids")
            if not isinstance(text, str) or not text.strip() or len(text) > 1500:
                raise ValueError("Each claim needs brief nonempty text")
            if not isinstance(cited, list) or not 1 <= len(cited) <= 8 or any(not isinstance(a, str) for a in cited):
                raise ValueError("Each claim must cite 1 to 8 sentence IDs")
            sids = self.known(cited)
            computed = None
            if tolerance is not None and item.get("compute") is not None:
                op, inputs, result, stated = compute.parse(item["compute"])
                inputs = [(self.known([alias])[0], value) for alias, value in inputs]  # one row may hold both
                sids = list(dict.fromkeys(sids + [sid for sid, _ in inputs]))
                computed = compute.check(op, inputs, result, stated, text, self.shown, tolerance)
                score = 1.0 if computed["ok"] else 0.0
            else:
                # MiniCheck treats a multi-sentence document as one premise, so a claim may rest on several
                # sentences jointly. Score the claim once against its cited sentences in document order.
                ordered = sorted(sids, key=lambda sid: (self.sentences[sid]["doc_id"], self.sentences[sid]["start"]))
                score = float(verify(text, " ".join(self.shown[sid] for sid in ordered)))
                if not (math.isfinite(score) and 0 <= score <= 1):
                    raise RuntimeError("Invalid verifier probability")
            claim = dict(text=text.strip(), sids=sids, supported=computed["ok"] if computed else score >= threshold,
                         score=score)
            if computed:
                claim["computed"] = computed
            claims.append(claim)
            citations.update((sid, self.sentences[sid]) for sid in sids)
        return dict(claims=claims, citations=citations)
