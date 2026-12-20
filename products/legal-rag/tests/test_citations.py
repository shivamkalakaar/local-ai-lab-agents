"""Session aliases for citations and the joint support check."""
import json
import re

import pytest

from fakes import APPLE, BETA, Script, alias, claim
from legal_rag.cite import Evidence
from legal_rag.rag import Rag

STABLE = re.compile(r"S[0-9a-f]{24}\.\d+")


def passage(engine, doc, first, last):
    """A read-tool style passage covering sentences first..last (one-based) of a document."""
    rows = engine.index.sentence_rows(doc)[first - 1:last]
    a, b = rows[0]["start"], rows[-1]["end"]
    return dict(doc_id=doc, title=engine.index.meta[doc]["title"], start=a, end=b,
                text=engine.index.text(doc)[a:b], sentences=rows)


def test_aliases_are_short_stable_and_hide_stable_ids(engine):
    evidence = Evidence()
    first = evidence.present([passage(engine, APPLE, 1, 3)])
    second = evidence.present([passage(engine, APPLE, 2, 3), passage(engine, BETA, 1, 2)])
    assert first.splitlines() == [f"Document {APPLE}", "[S1] sentence 1: 🍎 Orchard Services Agreement.",
                                  "[S2] sentence 2: Payment is due in ten days.",
                                  "[S3] sentence 3: Payment is due in ten days."]
    # Sentences delivered again keep their alias; new sentences continue the sequence.
    assert second.splitlines()[:3] == [f"Document {APPLE}", "[S2] sentence 2: Payment is due in ten days.",
                                       "[S3] sentence 3: Payment is due in ten days."]
    assert second.splitlines()[4:6] == [f"Document {BETA}", "[S4] sentence 1: A merger requires unanimous consent."]
    assert all(re.fullmatch(r"S\d{1,2}", a) for a in evidence.stable) and len(evidence.stable) == 5
    assert not STABLE.search(first + second)
    for a, sid in evidence.stable.items():
        assert STABLE.fullmatch(sid) and evidence.alias[sid] == a


def test_resolve_accepts_only_aliases_and_maps_to_stable_ids(engine):
    evidence = Evidence()
    evidence.present([passage(engine, APPLE, 1, 3)])
    stable = engine.index.sentence_rows(APPLE)[1]["sid"]
    for bad in ("S9", stable, "s2", "2", "S02"):
        with pytest.raises(ValueError, match="Unknown sentence ID"):
            evidence.resolve(json.dumps({"claims": [{"text": "Payment is due.", "sids": [bad]}]}), lambda c, d: 1, .5)
    answer = evidence.resolve(json.dumps({"claims": [{"text": "Payment is due.", "sids": ["S2", "[S2]", " S3 "]}]}),
                              lambda c, d: 1, .5)
    sids = answer["claims"][0]["sids"]
    assert sids == [stable, engine.index.sentence_rows(APPLE)[2]["sid"]] and set(answer["citations"]) == set(sids)
    for sid in sids:
        c = answer["citations"][sid]
        assert c["text"] == engine.index.text(c["doc_id"])[c["start"]:c["end"]]


def test_agent_alias_survives_redelivery_and_retry(engine):
    stable = engine.index.sentence_rows(APPLE)[1]["sid"]
    search = dict(id="c1", type="function", function=dict(name="search", arguments=json.dumps(
        dict(query="payment", doc=APPLE))))
    read = dict(id="c2", type="function", function=dict(name="read", arguments=json.dumps(
        dict(doc=APPLE, sentence_start=2, sentence_end=2))))
    seen = {}

    def after_read(history):
        seen["search"] = alias(history[:-2], APPLE, 2)  # before the read result
        seen["read"] = re.match(r"Document .+\n\[(S\d+)\] sentence 2: ", history[-1]["content"])[1]
        return claim("S77")

    model = Script(dict(content=None, tool_calls=[search]), dict(content=None, tool_calls=[read]), after_read,
                   lambda history: claim(seen["read"]))
    events = list(Rag(engine, model, lambda c, d: .9).events("When is payment due?", "agent"))
    assert [e["type"] for e in events] == ["step", "step", "answer", "done"]
    assert seen["search"] == seen["read"]
    assert "Unknown sentence ID S77" in model.calls[3][0][-1]["content"] and events[-1]["model_calls"] == 4
    answer = events[2]
    assert answer["claims"][0]["sids"] == [stable] and list(answer["citations"]) == [stable]
    c = answer["citations"][stable]
    assert c["text"] == engine.index.text(APPLE)[c["start"]:c["end"]] == "Payment is due in ten days."


def test_support_is_scored_once_against_cited_sentences_in_document_order(engine):
    evidence = Evidence()
    evidence.present([passage(engine, BETA, 1, 2)])
    first, second = (engine.index.sentence_rows(BETA)[i] for i in (0, 1))
    calls = []

    def verify(claim_text, document):
        calls.append(document)
        # Supported only when both facts are present, as for a claim that needs two sentences together.
        return .95 if "merger" in document and "Notice" in document else .05

    text = "A merger needs unanimous consent and written notice."
    answer = evidence.resolve(json.dumps({"claims": [{"text": text, "sids": ["S2", "S1"]}]}), verify, .5)
    claim_out = answer["claims"][0]
    assert claim_out["supported"] is True and claim_out["score"] == .95
    assert claim_out["sids"] == [second["sid"], first["sid"]] and set(claim_out) == {"text", "sids", "supported", "score"}
    raw = engine.index.text(BETA)
    assert calls == [raw[first["start"]:first["end"]] + " " + raw[second["start"]:second["end"]]]
    alone = evidence.resolve(json.dumps({"claims": [{"text": text, "sids": ["S1"]}]}), verify, .5)
    assert alone["claims"][0]["supported"] is False
