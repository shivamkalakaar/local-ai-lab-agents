"""The two-step build: summaries with the generator, then the index from the summary cache without it."""
import json
import types

import pytest

from fakes import Embed
from local_rag import cli, models, preset as presets
from local_rag.corpus import digest
from local_rag.index import Index

DOCS = [("cuad/Alpha.txt", "Alpha Supply", "Payment is due in ten days. The supplier ships monthly."),
        ("maud/Beta.txt", "Beta Merger", "A merger requires unanimous consent. Notice must be in writing.")]


def corpus(root):
    rows = []
    for doc_id, title, text in DOCS:
        data = text.encode()
        (root / "objects").mkdir(parents=True, exist_ok=True)
        (root / "objects" / digest(data)).write_bytes(data)
        rows.append(dict(doc_id=doc_id, title=title, source=doc_id.split("/")[0], license="CC BY 4.0",
                         sha256=digest(data)))
    path = root / "tiny.json"
    path.write_text(json.dumps(dict(corpus="tiny", documents=rows)))
    return path


def test_index_reuses_cached_summaries(tmp_path, monkeypatch, capsys):
    manifest, out, calls = corpus(tmp_path / "corpora"), tmp_path / "index" / "tiny", []

    class Model:
        def __init__(self, url):
            assert url == "http://127.0.0.1:9/v1"

        def summarize(self, doc, prompt):
            assert prompt == presets.load("legal").index["summary_prompt"]
            calls.append(doc.doc_id)
            return f"  {doc.title}:\n one line.  "

    monkeypatch.setattr(cli, "Generator", Model)
    cli.main(["summaries", "--corpus", str(manifest), "--out", str(out), "--preset", "legal",
              "--model-url", "http://127.0.0.1:9/v1"])
    assert calls == [d[0] for d in DOCS]
    assert "summaries 2/2" in capsys.readouterr().out
    assert out.with_suffix(".summaries.sqlite").is_file() and not out.exists()

    monkeypatch.setattr(cli, "Generator", None)  # the index step must not construct or call a model
    monkeypatch.setattr(cli, "Embedder", Embed)
    cli.main(["index", "--corpus", str(manifest), "--out", str(out), "--preset", "legal"])
    assert calls == [d[0] for d in DOCS]
    index = Index(out, Embed())
    assert index.manifest["corpus"] == "tiny" and index.manifest["documents"] == 2
    assert index.manifest["summarizer"] == models.SUMMARY_REVISION and index.manifest["preset"]["name"] == "legal"
    assert {d["doc_id"]: d["summary"] for d in index.meta.values()} == {
        "cuad/Alpha.txt": "Alpha Supply: one line.", "maud/Beta.txt": "Beta Merger: one line."}


def test_index_without_cached_summary_stops(tmp_path, monkeypatch):
    manifest, out = corpus(tmp_path / "corpora"), tmp_path / "index" / "tiny"
    monkeypatch.setattr(cli, "Embedder", Embed)
    with pytest.raises(ValueError, match="Missing cached summary for cuad/Alpha.txt"):
        cli.main(["index", "--corpus", str(manifest), "--out", str(out), "--preset", "legal"])
    assert not out.exists()


def test_fetch_selected_models(monkeypatch, capsys):
    seen = []
    hub = types.SimpleNamespace(snapshot_download=lambda name, revision: seen.append((name, revision)) or "/cache")
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", hub)
    models.fetch(["reranker", "verifier"])
    assert seen == [models.RERANKER, models.VERIFIER]
    assert models.EMBEDDER[0] not in capsys.readouterr().out
    seen.clear()
    models.fetch()
    assert seen == [models.EMBEDDER, models.RERANKER, models.VERIFIER]
    with pytest.raises(SystemExit, match="Unknown model role"):
        models.fetch(["embeddinggemma"])
    assert len(seen) == 3
