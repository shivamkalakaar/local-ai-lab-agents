"""A private upload session: parse, index, choose documents, answer with checked arithmetic, delete."""
import json

import pytest
from fastapi.testclient import TestClient

from fakes import TOKEN, Embed, Script
from local_rag import preset as presets
from local_rag.ingest import IngestError, Limits
from local_rag.server import create_app
from local_rag.session import Session

REPORT = ("# Annual report\n\nAmounts in millions.\n\n| Segment | 2023 | 2022 |\n|---|---|---|\n"
          "| Cloud | 1,200 | 1,000 |\n| Devices | 800 | 900 |\n\nPayment terms are thirty days.\n")
CONTRACT = "Merger Agreement.\n\nA merger requires unanimous consent. Payment is due in ten days."


class Counting(Embed):
    def __init__(self):
        self.embedded = 0

    def documents(self, texts):
        self.embedded += len(texts)
        return super().documents(texts)


def unit(session, doc, text):
    return next(u for u in session.search.index.sentence_rows(doc) if text in u["display"] or text in
                session.search.index.text(doc)[u["start"]:u["end"]])


def alias_of(history, number):
    for message in history:
        for line in (message["content"] or "").splitlines():
            if f"] sentence {number}: " in line:
                return line[1:line.index("]")]
    raise AssertionError(f"unit {number} was not shown")


@pytest.fixture
def session(tmp_path):
    s = Session(presets.load("general"), Counting(), root=tmp_path, limits=Limits(session_files=3, session_pages=5))
    yield s
    s.close()


def test_uploads_build_a_private_index_and_reuse_vectors(session):
    assert session.search is None and session.root.stat().st_mode & 0o777 == 0o700
    report = session.add("Report 2023.md", REPORT.encode())
    assert report["doc_id"] == "upload/1-Report-2023" and report["format"] == "md" and report["parser"] == "markdown"
    first = session.search.index
    embedded = session.embedder.embedded
    contract = session.add("contract.txt", CONTRACT.encode())
    assert session.embedder.embedded > embedded and sorted(session.search.index.meta) == sorted(
        [report["doc_id"], contract["doc_id"]])
    assert session.search.index is not first and not list(session.root.glob("uploads/*"))  # uploads are deleted
    row = unit(session, report["doc_id"], "Cloud")
    assert row["kind"] == "table_row" and row["section"] == "Annual report"
    # The user chooses documents; there is no router in the general preset.
    results = session.search.search("payment terms", 5, docs=[contract["doc_id"]])
    assert results["route"] is None and {r["doc_id"] for r in results["results"]} == {contract["doc_id"]}
    assert session.search.search("Consider the merger agreement; payment?", 5)["route"] is None
    # Removing a document rebuilds the index without re-embedding the remaining passages.
    embedded = session.embedder.embedded
    session.remove(contract["doc_id"])
    assert session.embedder.embedded == embedded and list(session.search.index.meta) == [report["doc_id"]]
    assert len(list(session.root.glob("index-*"))) <= 2
    session.remove(report["doc_id"])
    assert session.search is None and session.listing()["documents"] == []


def test_session_limits_and_bad_files(session):
    with pytest.raises(IngestError, match="does not match") as error:
        session.add("fake.pdf", b"not a pdf")
    assert error.value.status == 415
    with pytest.raises(IngestError, match="limited to"):
        Session(presets.load("general"), Embed(), root=session.root.parent,
                limits=Limits(file_bytes=10)).add("a.txt", b"x" * 11)
    with pytest.raises(IngestError, match="pages"):
        session.add("long.txt", ("A long sentence about payment. " * 700).encode())  # about 8 pages of 5
    for i in range(3):
        session.add(f"n{i}.txt", f"Note {i}. Payment is due.".encode())
    with pytest.raises(IngestError, match="at most 3 files"):
        session.add("n4.txt", b"Note 4.")
    assert session.usage()["files"] == 3 and session.usage()["pages"] == 3


def test_close_deletes_everything(tmp_path):
    session = Session(presets.load("general"), Embed(), root=tmp_path)
    session.add("a.txt", CONTRACT.encode())
    root = session.root
    session.close()
    assert not root.exists() and session.search is None
    with pytest.raises(IngestError, match="ended") as error:
        session.add("b.txt", b"More text.")
    assert error.value.status == 410


def test_upload_api_and_checked_arithmetic(tmp_path):
    def answer(result, claim):
        def reply(history):
            number = cloud["number"]
            a = alias_of(history, number)
            spec = dict(op="growth", inputs=[dict(sid=a, value=1000), dict(sid=a, value=1200)], result=result)
            return dict(content=json.dumps({"claims": [{"text": claim, "sids": [a], "compute": spec}]}))
        return reply

    general = presets.load("general")
    model = Script(answer(20, "Cloud revenue grew 20% from 2022 to 2023."), answer(25, "Cloud revenue grew 25%."))
    session = Session(general, Embed(), model=model, verify=lambda claim, premise: 0.0, root=tmp_path)
    app = create_app(None, None, TOKEN, preset=general, session=session)
    headers = {"X-Local-RAG-Token": TOKEN}
    with TestClient(app, base_url="http://localhost", headers=headers) as c:
        assert c.post("/api/search", json=dict(query="cloud")).status_code == 409
        assert c.get("/api/health").json()["documents"] == 0
        config = c.get("/api/config").json()
        assert config["uploads"] is True and config["preset"]["name"] == "general"
        assert config["limits"]["session_pages"] == 300
        assert c.put("/api/files?name=../x.txt", content=b"x").status_code == 422
        assert c.put("/api/files?name=a.pdf", content=b"text").status_code == 415
        response = c.put("/api/files?name=report.md", content=REPORT.encode())
        assert response.status_code == 200, response.text
        doc = response.json()["document"]["doc_id"]
        c.put("/api/files?name=contract.txt", content=CONTRACT.encode())
        assert [d["name"] for d in c.get("/api/files").json()["documents"]] == ["report.md", "contract.txt"]
        cloud = unit(session, doc, "Cloud")
        found = c.post("/api/search", json=dict(query="cloud revenue", docs=[doc])).json()
        assert {r["doc_id"] for r in found["results"]} == {doc}
        for expected in (True, False):  # a correct, then a wrong, computed growth
            response = c.post("/api/answer", json=dict(query="How much did Cloud grow?", mode="pipeline", docs=[doc]))
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            claim = events[0]["claims"][0]
            assert claim["supported"] is expected and claim["computed"]["op"] == "growth", events
            assert claim["computed"]["expected"] == pytest.approx(0.2)
        # The support model saw the row with its headers and units, and was not asked about the arithmetic.
        assert "2023: 1,200 | 2022: 1,000 (Amounts in millions)" in str(model.calls[0][0])
        assert c.delete("/api/files", params=dict(doc_id=doc)).json()["files"] == 1
        assert c.delete("/api/files", params=dict(doc_id=doc)).status_code == 404
        assert c.delete("/api/session").json() == dict(ended=True)
        assert c.put("/api/files?name=b.txt", content=b"More.").status_code == 410
    assert not session.root.exists()
