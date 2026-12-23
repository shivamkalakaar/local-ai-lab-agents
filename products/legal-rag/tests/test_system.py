import json

import pytest
from fastapi.testclient import TestClient

from eval.run import evidence_spans, prediction
from eval.score import assess
from eval.split import partition
from fakes import APPLE, BETA, TOKEN, Script, claim, cites
from legal_rag.rag import Rag
from legal_rag.search import rrf
from legal_rag.server import create_app


def test_offsets_route_and_reopen(engine):
    index = engine.index
    rows = index.sentence_rows(APPLE)
    assert [index.text(APPLE)[s["start"]:s["end"]] for s in rows][-2:] == ["Payment is due in ten days."] * 2
    assert len({s["sid"] for s in rows}) == len(rows)
    query = "Consider O'Brien Orchard; when is payment due?"
    results = engine.search(query)
    assert results["route"]["doc_id"] == APPLE
    assert all(r["doc_id"] == APPLE for r in results["results"])
    assert results["results"][0]["sentences"][-1]["hit"]
    assert engine.search("Consider Northern Trading; what about Beta Holdings?")["route"] is None
    assert engine.exact_search(r"due in \w+ days", APPLE, use_regex=True)[0]["sentences"][0]["hit"]
    assert rrf(["a","b","c"], ["b","d","a"])[0][0] == "b"


@pytest.mark.parametrize("bad", ["unknown", "out-of-context", "stable"])
def test_retry_and_exact_citations(engine, bad):
    sid = engine.index.sentence_rows(APPLE)[1]["sid"]
    other = engine.index.sentence_rows(BETA)[0]["sid"]
    # An unknown alias, a real sentence never delivered in this session, and a raw stable ID are all refused.
    first = {"unknown": claim("S999"), "out-of-context": claim(other), "stable": claim(sid)}[bad]
    model = Script(first, cites(APPLE, 2))
    events = list(Rag(engine, model, lambda c, s: .9).events("Consider O'Brien Orchard; payment?", "pipeline"))
    assert [e["type"] for e in events] == ["answer", "done"]
    citation = events[0]["citations"][sid]
    assert citation["text"] == engine.index.text(APPLE)[citation["start"]:citation["end"]]
    assert events[-1]["model_calls"] == 2 and events[-1]["output_tokens"] == 10
    assert model.calls[1][0][-1]["role"] == "user" and "Unknown sentence ID" in model.calls[1][0][-1]["content"]
    model = Script(claim("S999"), claim("S999"))
    events = list(Rag(engine, model, lambda c, s: 1).events("payment?", "pipeline"))
    assert [e["type"] for e in events] == ["error", "done"] and len(model.calls) == 2


def test_agent_reads_before_citing_and_filters_unsupported(engine):
    sid = engine.index.sentence_rows(APPLE)[1]["sid"]
    call = dict(id="call1", type="function", function=dict(name="read", arguments=json.dumps(
        dict(doc=APPLE, sentence_start=2, sentence_end=2))))
    model = Script(dict(content=claim("S999")["content"], tool_calls=[call]), cites(APPLE, 2))
    rag = Rag(engine, model, lambda c, s: .2)
    row = prediction("When is payment due?", "agent", 5, engine, rag)
    assert row["claims"][0]["supported"] is False and row["spans"] == [] and not row["answer"]
    assert row["claims"][0]["sids"] == [sid]
    assert model.calls[1][0][-1]["role"] == "tool" and "[S1] sentence 2: " in model.calls[1][0][-1]["content"]
    assert sid not in str(model.calls[1][0]) and "S999" not in str(model.calls[1][0])
    assert row["errors"] == []


def test_api(engine):
    sid = engine.index.sentence_rows(APPLE)[1]["sid"]
    app = create_app(engine, Rag(engine, Script(cites(APPLE, 2)), lambda c, s: .95), TOKEN, "demo.example.com")
    with TestClient(app, base_url="http://localhost") as c:
        assert c.get("/api/health").status_code == 401
        assert c.get("/api/health", headers={"host":"other.test","X-Legal-RAG-Token":TOKEN}).status_code == 403
        response = c.get("/?token=" + TOKEN, follow_redirects=False)
        assert response.status_code == 303 and "HttpOnly" in response.headers["set-cookie"]
        health = c.get("/api/health").json()
        assert set(health) == {"documents","sentences","corpus","search_ready","model_ready"} and health["model_ready"]
        docs = c.get("/api/docs?q=Orchard").json()["documents"]
        assert len(docs) == 1 and set(docs[0]) == {"doc_id","title","source","license","length"}
        window = c.get("/api/doc", params=dict(doc_id=BETA,start=7,end=100000)).json()
        assert len(window["text"]) == 20000 and window["offset"] == 7
        assert set(window["sentences"][0]) == {"sid","start","end"}
        search = c.post("/api/search", json=dict(query="payment",doc=APPLE,k=1)).json()
        assert set(search) == {"route","results","seconds"}
        assert set(search["results"][0]) == {"doc_id","title","source","chunk_id","start","end","score","text","sentences"}
        assert set(search["results"][0]["sentences"][0]) == {"sid","start","end","hit"}
        response = c.post("/api/answer", json=dict(query="payment",mode="pipeline"))
        assert response.headers["content-type"].startswith("text/event-stream")
        answer, done = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert set(answer["claims"][0]) == {"text","sids","supported","score"}
        assert set(answer["citations"][sid]) == {"doc_id","title","start","end","text"}
        assert set(done) == {"type","seconds","model_calls","prompt_tokens","output_tokens"}
        c.cookies.clear()
        assert c.get("/api/health", headers={"X-Legal-RAG-Token":TOKEN}).status_code == 200


def test_split_and_whole_sentence_budget(engine):
    def case(*docs):
        return {"id":"x/0","snippets":[{"file_path":d} for d in docs]}
    assert partition([case("a"),case("b")], {"a"}) == ([case("a")],[case("b")])
    with pytest.raises(ValueError, match="crosses"):
        partition([case("a","b")], {"a"})
    three = [("Sx.1",dict(doc_id="x",start=0,end=1200)), ("Sx.2",dict(doc_id="x",start=1201,end=1800)),
             ("Sx.3",dict(doc_id="x",start=1801,end=2500))]
    assert evidence_spans(three, truncate=False) == [["x",0,1800]]  # the rule of runs before 2026-12-23
    assert evidence_spans(three) == [["x",0,2048]]  # the third sentence is cut to fit
    long = [("Sy.4",dict(doc_id="y",start=100,end=3100)), ("Sx.1",dict(doc_id="x",start=0,end=50))]
    assert evidence_spans(long, truncate=False) == [["x",0,50]]
    assert evidence_spans(long) == [["y",100,2148]]  # one sentence over budget now yields evidence
    row = prediction("Consider O'Brien Orchard; payment?", "search", 5, engine)
    case = dict(id="cuad/0", query="payment?", snippets=[dict(file_path=APPLE, span=(34,46))])
    values, good, count = assess(case, row, engine.index)
    assert good == count > 0 and values["sentence_recall"] == 1 and values["routing_accuracy"] == 1
