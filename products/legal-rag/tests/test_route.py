"""Configurable routing thresholds and the dev-only threshold sweep."""
import json
import subprocess
import sys
from pathlib import Path

from eval.route_sweep import measure
from legal_rag.route import MIN_MARGIN, MIN_SCORE, Router

DOCS = [dict(doc_id="cuad/acme.txt", title="Acme Robotics Supply Agreement", summary=""),
        dict(doc_id="cuad/zenith.txt", title="Zenith Foods Distribution Agreement", summary=""),
        dict(doc_id="cuad/acme2.txt", title="Acme Logistics License", summary="")]


def test_thresholds_are_configurable_with_unchanged_defaults():
    assert (MIN_SCORE, MIN_MARGIN) == (.44, .07)
    query = "Consider the Acme Supply Contract; who pays freight?"
    score, doc, margin = Router(DOCS).top(query)
    assert doc == "cuad/acme.txt" and 0 < margin < score <= 1
    assert Router(DOCS).route(query)["doc_id"] == "cuad/acme.txt"
    assert Router(DOCS, min_score=score + .01).route(query) is None
    assert Router(DOCS, min_margin=margin + .01).route(query) is None
    assert Router(DOCS).route("Who pays freight?") is None  # no named-document prefix


def test_sweep_measures_and_reads_only_dev(tmp_path):
    tops = [(.9, "a", .5), (.5, "b", .01), None]
    golds = [{"a"}, {"c"}, {"a"}]
    assert measure(tops, golds, .4, .05) == dict(min_score=.4, min_margin=.05, accuracy=1 / 3, routed=1 / 3,
                                                 wrong=0, precision=1)
    assert measure(tops, golds, .4, 0)["wrong"] == 1 / 3
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(dict(documents=[dict(doc_id=d["doc_id"], title=d["title"]) for d in DOCS])))
    (tmp_path / "splits/gold").mkdir(parents=True)
    row = dict(id="cuad/0", query="Consider the Acme Supply Agreement; who pays?",
               snippets=[dict(file_path="cuad/acme.txt", span=[0, 1])])
    (tmp_path / "splits/gold/dev.jsonl").write_text(json.dumps(row) + "\n")
    # No test file exists in this directory, so the sweep can only succeed by reading dev alone.
    out = tmp_path / "sweep.json"
    subprocess.run([sys.executable, "-m", "eval.route_sweep", "--corpus", corpus, "--splits", tmp_path / "splits",
                    "--out", out], check=True, capture_output=True, cwd=Path(__file__).parents[1])
    report = json.loads(out.read_bytes())
    assert report["split"] == "dev" and report["questions"] == 1 and report["current_defaults"]["accuracy"] == 1
