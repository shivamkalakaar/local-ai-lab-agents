"""Fakes shared by the offline tests: a deterministic embedder, a scripted model and a two-document index."""
import json
import re

from legal_rag.corpus import Document
from legal_rag.index import Index, build
from legal_rag.search import Search

TOKEN = "a" * 48
APPLE = "cuad/O'Brien.txt"
BETA = "maud/Beta.txt"


class Embed:
    revision = "fixture-v1"

    def documents(self, texts):
        return [self.query(t) for t in texts]

    def query(self, text):
        return [float("payment" in text.lower()), float("merger" in text.lower()), .1]


class Script:
    def __init__(self, *messages):
        self.messages = iter(messages)
        self.calls = []

    def complete(self, history, tools):
        self.calls.append((list(history), tools))
        message = next(self.messages)
        if callable(message):  # a reply that depends on what the model has seen, such as a session alias
            message = message(history)
        return dict(role="assistant", **message), dict(prompt_tokens=11, completion_tokens=5)

    def ready(self):
        return True


def make_engine(root):
    docs = [
        Document(APPLE, "O'Brien Orchard", "cuad", "CC BY 4.0",
                 "🍎 Orchard Services Agreement.\r\nPayment is due in ten days.  Payment is due in ten days."),
        Document(BETA, "Beta Holdings", "maud", "CC BY 4.0",
                 "A merger requires unanimous consent.\n" + "Notice must be delivered in writing. " * 600),
    ]
    build(docs, root / "db", "fixture", Embed(), lambda doc: doc.title, "script")
    return Search(Index(root / "db", Embed()))


def claim(sid):
    return dict(content=json.dumps({"claims": [{"text": "Payment falls due in ten days.", "sids": [sid]}]}))


def alias(history, doc, number):
    """The session alias shown to the model for one sentence, read from the evidence it received."""
    seen = "\n".join(m["content"] or "" for m in history if m["role"] in ("user", "tool"))
    for block in seen.split("\n\n"):
        lines = block.split("\n")
        header = next((i for i, line in enumerate(lines) if line == "Document " + doc), None)
        if header is None:
            continue
        for line in lines[header + 1:]:
            match = re.match(r"\[(S\d+)\] sentence (\d+): ", line)
            if match and int(match[2]) == number:
                return match[1]
    raise AssertionError(f"sentence {number} of {doc} was not shown")


def cites(doc, number):
    return lambda history: claim(alias(history, doc, number))
