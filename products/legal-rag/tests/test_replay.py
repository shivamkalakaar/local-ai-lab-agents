import json

from eval.replay import OpenRouter, BudgetExhausted, replay
from eval.run import evidence_spans
from fakes import APPLE, Script, cites
from legal_rag.rag import Rag

import pytest


def traced_row(engine, *replies):
    rag = Rag(engine, Script(*replies), lambda c, s: .9, threshold=0.0)
    rag.trace = True
    row = dict(id="cuad/1", k=10, route=None, ranked_spans=[], errors=[], claims=[], citations={})
    for e in rag.events("Consider O'Brien Orchard; payment?", "pipeline"):
        if e["type"] == "trace":
            row["trace"] = {k: e[k] for k in ("messages", "reply", "retries", "presented", "aliases", "hinted")}
        elif e["type"] == "answer":
            row.update(claims=e["claims"], citations=e["citations"])
        elif e["type"] == "error":
            row["errors"].append(e["message"])
    row["spans"] = evidence_spans([(sid, row["citations"][sid]) for c in row["claims"] if c["supported"]
                                   for sid in c["sids"]])
    return row


def fixed(*contents):
    calls, it = [], iter(contents)

    def complete(messages):
        calls.append([dict(m) for m in messages])
        return next(it), dict(prompt_tokens=100, completion_tokens=10, cost=0.001)
    complete.calls = calls
    return complete


def test_same_reply_reproduces_the_base_evidence(engine):
    base = traced_row(engine, cites(APPLE, 2))
    model = fixed(base["trace"]["reply"])
    out = replay(base, model)
    assert model.calls[0] == base["trace"]["messages"]  # identical input
    assert out["spans"] == base["spans"] and set(out["citations"]) == set(base["citations"])
    assert not out["errors"] and out["model_calls"] == 1 and out["cost_usd"] == 0.001


def test_invalid_answer_gets_the_same_single_retry(engine):
    base = traced_row(engine, cites(APPLE, 2))
    model = fixed('{"claims": [{"text": "x", "sids": ["S999"]}]}', base["trace"]["reply"])
    out = replay(base, model)
    assert out["model_calls"] == 2 and out["retries"] == 1 and out["spans"] == base["spans"]
    assert model.calls[1][-1]["content"].startswith("Unknown sentence ID S999")
    assert model.calls[1][-1]["content"].endswith("Return the corrected JSON answer.")
    bad = replay(base, fixed("no", "still no"))
    assert bad["errors"] and not bad["spans"] and bad["model_calls"] == 2


def test_failed_base_answer_is_still_replayed(engine):
    base = traced_row(engine, dict(content="x"), dict(content="y"))
    assert base["errors"] and base["trace"]["reply"] is None
    good = json.dumps({"claims": [{"text": "Payment is due in ten days.", "sids": ["S1"]}]})
    out = replay(base, fixed(good))
    assert not out["errors"] and out["spans"]


def test_budget_stops_before_a_call():
    client = OpenRouter("m", "k", budget=0.05)
    client.spent, client.largest = 0.04, 0.02
    with pytest.raises(BudgetExhausted):
        client.reserve()
