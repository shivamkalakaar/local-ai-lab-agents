"""Offline tests for corpus manifests (both layouts) and the shared record helpers."""
import json

import pytest

from bench import common, corpus
from bench.corpus import CorpusWriter, Doc

DOCS = [
    Doc("news/1", "Rates", "MultiHop-RAG", "ODC-BY", "The central bank held rates at 5.25%.", meta={"date": "2023-10-01"}),
    Doc("wiki/Café", "Café", "HotpotQA", "CC BY-SA 4.0", "A café serves coffee. Ünïcode stays intact."),
    Doc("10k/ACME-2023", "ACME 10-K", "FinDER", "CC BY-NC 4.0", "Segment | 2023\nAmericas | 812",
        layout={"page_count": 3, "format": "html", "regions": [{"start": 0, "end": 14, "kind": "table_header"}]}),
]


@pytest.mark.parametrize("layout", ["objects", "pack"])
def test_round_trip_keeps_text_meta_and_spans(tmp_path, layout):
    writer = CorpusWriter(tmp_path, "tiny", layout, split_seed=7)
    for d in DOCS:
        writer.add(d)
    manifest = writer.close()
    assert manifest["document_count"] == 3 and manifest["split_seed"] == 7
    assert manifest["characters"] == sum(len(d.text) for d in DOCS)
    back = list(corpus.load(tmp_path / "tiny.json"))
    assert [(d.doc_id, d.text, d.meta) for d in back] == [(d.doc_id, d.text, d.meta) for d in DOCS]
    text = corpus.texts(tmp_path / "tiny.json", {"wiki/Café"})["wiki/Café"]
    assert text[text.index("Ünïcode"):][:7] == "Ünïcode"  # spans index code points, not bytes
    assert not list(tmp_path.glob("*.part"))


def test_objects_layout_stores_layouts_and_page_counts(tmp_path):
    writer = CorpusWriter(tmp_path, "tiny")
    rows = [writer.add(d) for d in DOCS]
    writer.close()
    assert rows[2]["pages"] == 3 and rows[2]["format"] == "html" and "layout_sha256" in rows[2]
    assert "layout_sha256" not in rows[0]
    assert next(d for d in corpus.load(tmp_path / "tiny.json") if d.layout).layout == DOCS[2].layout


def test_tampered_text_or_duplicate_ids_are_refused(tmp_path):
    writer = CorpusWriter(tmp_path, "tiny")
    row = writer.add(DOCS[0])
    with pytest.raises(ValueError, match="Duplicate"):
        writer.add(DOCS[0])
    writer.close()
    (tmp_path / "objects" / row["sha256"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        list(corpus.load(tmp_path / "tiny.json"))
    assert [d.text for d in corpus.load(tmp_path / "tiny.json", verify=False)] == ["changed"]
    with pytest.raises(ValueError, match="Unknown layout"):
        CorpusWriter(tmp_path, "x", "zip")


def test_streaming_json_array_matches_json_loads_across_chunk_edges(tmp_path):
    items = [{"id": k, "text": "a ] b, [c] \"q\" " * k, "n": [k, {"x": None}]} for k in range(25)]
    path = tmp_path / "big.json"
    path.write_text("  \n" + json.dumps(items, indent=1))
    for chunk in (7, 64, 1 << 22):
        assert list(common.iter_json_array(path, chunk)) == items
    (tmp_path / "empty.json").write_text("[ ]")
    assert list(common.iter_json_array(tmp_path / "empty.json")) == []
    (tmp_path / "obj.json").write_text('{"data": [1]}')
    with pytest.raises(ValueError, match="not a JSON array"):
        list(common.iter_json_array(tmp_path / "obj.json"))


def test_read_records_formats(tmp_path):
    common.write_jsonl(tmp_path / "a.jsonl", [{"q": "x"}, {"q": "y"}])
    (tmp_path / "b.json").write_text('{"data": [{"q": "x"}]}')
    (tmp_path / "c.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n")
    assert [r["q"] for r in common.read_records(tmp_path / "a.jsonl")] == ["x", "y"]
    assert common.read_records(tmp_path / "b.json") == [{"q": "x"}]
    assert common.read_records(tmp_path / "c.tsv") == [{"query-id": "q1", "corpus-id": "d1", "score": "1"}]
    with pytest.raises(ValueError, match="Unknown record format"):
        common.read_records(tmp_path / "d.csv")


def test_merge_spans_and_snippets():
    spans = [("b", 5, 9), ("a", 10, 20), ("a", 0, 10), ("a", 30, 31), ("a", 15, 25), ("a", 40, 40)]
    assert common.merge_spans(spans) == [("a", 0, 25), ("a", 30, 31), ("b", 5, 9)]
    rows = common.snippets(spans)
    assert rows[0] == {"file_path": "a", "span": [0, 25]}
    assert common.spans_of({"snippets": rows}) == [("a", 0, 25), ("a", 30, 31), ("b", 5, 9)]
