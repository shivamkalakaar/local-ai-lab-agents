import json

from eval.run import gold_hint
from fakes import APPLE, Script, alias, cites
from legal_rag.rag import Rag


def test_trace_keeps_prompt_without_hint(engine):
    sid = engine.index.sentence_rows(APPLE)[1]["sid"]
    model = Script(cites(APPLE, 2))
    rag = Rag(engine, model, lambda c, s: .9)
    rag.trace = True
    events = list(rag.events("Consider O'Brien Orchard; payment?", "pipeline", lambda sentences: {sid}))
    assert [e["type"] for e in events] == ["trace", "answer", "done"]
    trace, sent = events[0], model.calls[0][0][-1]["content"]
    assert sent.endswith(f"are {alias(model.calls[0][0], APPLE, 2)}. Cite exactly these.")
    assert "Cite exactly these" not in trace["messages"][-1]["content"]
    assert trace["messages"][-1]["content"] in sent and trace["hinted"] and sid in trace["presented"]
    assert json.loads(trace["reply"])["claims"][0]["sids"]


def test_no_trace_by_default(engine):
    events = list(Rag(engine, Script(cites(APPLE, 2)), lambda c, s: .9).events("payment?", "pipeline"))
    assert "trace" not in [e["type"] for e in events]


def test_gold_hint_marks_overlapping_sentences():
    hint = gold_hint(dict(snippets=[dict(file_path="d.txt", span=[10, 20])]))
    sentences = {"a": dict(doc_id="d.txt", start=0, end=10), "b": dict(doc_id="d.txt", start=15, end=30),
                 "c": dict(doc_id="e.txt", start=10, end=20)}
    assert hint(sentences) == {"b"}


def test_trace_aliases_match_the_prompt(engine):
    rag = Rag(engine, Script(cites(APPLE, 2)), lambda c, s: .9)
    rag.trace = True
    trace = next(e for e in rag.events("Consider O'Brien Orchard; payment?", "pipeline") if e["type"] == "trace")
    prompt = trace["messages"][-1]["content"]
    assert trace["aliases"] and set(trace["aliases"].values()) <= set(trace["presented"])
    for name in trace["aliases"]:
        assert f"[{name}] sentence" in prompt


def test_failed_answer_keeps_its_prompt(engine):
    bad = dict(content="not json")
    rag = Rag(engine, Script(bad, bad), lambda c, s: .9)
    rag.trace = True
    events = list(rag.events("Consider O'Brien Orchard; payment?", "pipeline"))
    assert [e["type"] for e in events] == ["trace", "error", "done"]
    assert events[0]["reply"] is None and events[0]["messages"][-1]["content"].count("[S1]") == 1
