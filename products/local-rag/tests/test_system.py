import json

import pytest
from fastapi.testclient import TestClient

from fakes import APPLE, BETA, TOKEN, Script, claim, cites
from local_rag import preset as presets
from local_rag.rag import Rag
from local_rag.search import rrf
from local_rag.server import create_app


def test_offsets_route_and_reopen(engine):
    index = engine.index
    rows = index.sentence_rows(APPLE)
    assert [index.text(APPLE)[s["start"]:s["end"]] for s in rows][-2:] == ["Payment is due in ten days."] * 2
    assert len({s["sid"] for s in rows}) == len(rows)
    assert {s["kind"] for s in rows} == {"sentence"} and {s["page"] for s in rows} == {0}
    query = "Consider O'Brien Orchard; when is payment due?"
    results = engine.search(query)
    assert results["route"]["doc_id"] == APPLE
    assert all(r["doc_id"] == APPLE for r in results["results"])
    assert results["results"][0]["sentences"][-1]["hit"]
    assert engine.search("Consider Northern Trading; what about Beta Holdings?")["route"] is None
    assert engine.exact_search(r"due in \w+ days", APPLE, use_regex=True)[0]["sentences"][0]["hit"]
    assert rrf(["a", "b", "c"], ["b", "d", "a"])[0][0] == "b"


def test_chosen_documents_limit_search_and_skip_the_router(engine):
    # The prefix names O'Brien Orchard, but the user chose Beta: no route, and only Beta is searched.
    results = engine.search("Consider O'Brien Orchard; payment?", 5, docs=[BETA])
    assert results["route"] is None and {r["doc_id"] for r in results["results"]} == {BETA}
    assert {r["doc_id"] for r in engine.exact_search("in", docs=[APPLE])} == {APPLE}
    with pytest.raises(KeyError):
        engine.search("payment", docs=["missing.txt"])
    with pytest.raises(ValueError, match="at most"):
        engine.chosen([f"d{i}" for i in range(101)])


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


def test_agent_reads_before_citing_and_marks_unsupported(engine):
    sid = engine.index.sentence_rows(APPLE)[1]["sid"]
    call = dict(id="call1", type="function", function=dict(name="read", arguments=json.dumps(
        dict(doc=APPLE, sentence_start=2, sentence_end=2))))
    model = Script(dict(content=claim("S999")["content"], tool_calls=[call]), cites(APPLE, 2))
    events = list(Rag(engine, model, lambda c, s: .2).events("When is payment due?", "agent"))
    assert [e["type"] for e in events] == ["step", "answer", "done"]
    answer = events[1]
    assert answer["claims"][0]["sids"] == [sid] and answer["claims"][0]["supported"] is False
    assert model.calls[1][0][-1]["role"] == "tool" and "[S1] sentence 2: " in model.calls[1][0][-1]["content"]
    assert sid not in str(model.calls[1][0]) and "S999" not in str(model.calls[1][0])


def test_agent_tools_stay_inside_chosen_documents(engine):
    call = dict(id="c1", type="function", function=dict(name="read", arguments=json.dumps(
        dict(doc=APPLE, sentence_start=1, sentence_end=1))))
    model = Script(dict(content="", tool_calls=[call]), claim("S999"), claim("S999"))
    events = list(Rag(engine, model, lambda c, s: 1).events("payment?", "agent", docs=[BETA]))
    assert events[0] == dict(type="step", tool="read", arguments=dict(doc=APPLE, sentence_start=1, sentence_end=1),
                             summary="That document is not among the chosen documents")
    assert "Search only these document IDs: " + BETA in model.calls[0][0][0]["content"]


def test_api(engine):
    sid = engine.index.sentence_rows(APPLE)[1]["sid"]
    legal = presets.load("legal")
    app = create_app(engine, Rag(engine, Script(cites(APPLE, 2)), lambda c, s: .95), TOKEN, "demo.example.com",
                     preset=legal)
    with TestClient(app, base_url="http://localhost") as c:
        assert c.get("/api/health").status_code == 401
        assert c.get("/api/health", headers={"host": "other.test", "X-Local-RAG-Token": TOKEN}).status_code == 403
        response = c.get("/?token=" + TOKEN, follow_redirects=False)
        assert response.status_code == 303 and "HttpOnly" in response.headers["set-cookie"]
        assert "local_rag_session=" in response.headers["set-cookie"]
        health = c.get("/api/health").json()
        assert set(health) == {"documents", "sentences", "corpus", "search_ready", "model_ready"} and health["model_ready"]
        config = c.get("/api/config").json()
        assert config["preset"]["name"] == "legal" and config["uploads"] is False
        assert config["preset"]["query"]["route_min_score"] == .58 and config["preset"]["overrides"] == {}
        docs = c.get("/api/docs?q=Orchard").json()["documents"]
        assert len(docs) == 1 and set(docs[0]) == {"doc_id", "title", "source", "license", "length", "pages",
                                                   "format", "meta"}
        window = c.get("/api/doc", params=dict(doc_id=BETA, start=7, end=100000)).json()
        assert len(window["text"]) == 20000 and window["offset"] == 7
        assert set(window["sentences"][0]) == {"sid", "start", "end", "kind", "page", "section"}
        search = c.post("/api/search", json=dict(query="payment", doc=APPLE, k=1)).json()
        assert set(search) == {"route", "results", "seconds"}
        assert set(search["results"][0]) == {"doc_id", "title", "source", "chunk_id", "start", "end", "score", "text",
                                             "sentences", "page", "section"}
        assert set(search["results"][0]["sentences"][0]) == {"sid", "start", "end", "hit", "kind", "page", "display"}
        chosen = c.post("/api/search", json=dict(query="payment", docs=[BETA])).json()
        assert {r["doc_id"] for r in chosen["results"]} == {BETA}
        assert c.post("/api/search", json=dict(query="payment", docs=["missing"])).status_code == 404
        assert c.put("/api/files?name=a.txt", content=b"x").status_code in (404, 405)  # no uploads in a fixed version
        response = c.post("/api/answer", json=dict(query="payment", mode="pipeline"))
        assert response.headers["content-type"].startswith("text/event-stream")
        answer, done = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert set(answer["claims"][0]) == {"text", "sids", "supported", "score"}
        assert set(answer["citations"][sid]) >= {"doc_id", "title", "start", "end", "text"}
        assert set(done) == {"type", "seconds", "model_calls", "prompt_tokens", "output_tokens"}
        assert c.post("/api/answer", json=dict(query="payment", mode="pipeline", docs=["x"])).status_code == 404
        c.cookies.clear()
        assert c.get("/api/health", headers={"X-Local-RAG-Token": TOKEN}).status_code == 200
        assert c.get("/api/health", headers={"X-Legal-RAG-Token": TOKEN}).status_code == 401
