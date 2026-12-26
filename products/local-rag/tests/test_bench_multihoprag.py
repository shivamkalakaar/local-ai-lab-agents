"""Offline tests for the MultiHop-RAG converter and the split files, on hand-made records in the source format."""
import json

import pytest

from bench import __main__ as cli
from bench import corpus, multihoprag, split
from bench.common import read_jsonl

A = "https://news.example/a"
B = "https://news.example/b"
C = "https://news.example/c"
ARTICLES = [
    dict(title="Rates held", author="R. Writer", source="Wire", category="business", published_at="2023-10-01T00:00:00",
         url=A, body="The bank held rates at 5.25%. Markets rose. Markets rose."),
    dict(title="Chips", author="", source="Daily", category="technology", published_at="2023-11-02T00:00:00", url=B,
         body="Sales of chips grew by  12 percent in the third quarter, the company said on Monday."),
    dict(title="Weather", author="", source="Daily", category="science", published_at="2023-12-03T00:00:00", url=C,
         body="It rained."),
]


def ev(url, fact):
    return dict(title="t", author="", url=url, source="s", category="c", published_at="p", fact=fact)


QUESTIONS = [
    dict(query="Did rates hold while chip sales grew?", answer="Yes", question_type="comparison_query",
         evidence_list=[ev(A, "The bank held rates at 5.25%."),
                        ev(B, "Sales of chips grew by 12 percent in the third quarter, the company said on Monday.")]),
    dict(query="What rose?", answer="Markets", question_type="inference_query",
         evidence_list=[ev(A, "Markets rose."), ev(C, "It rained.")]),
    dict(query="Who won the cup?", answer="Insufficient information.", question_type="null_query", evidence_list=[]),
    dict(query="Lost article?", answer="No", question_type="temporal_query",
         evidence_list=[ev(A, "Markets rose."), ev("https://news.example/missing", "Gone.")]),
    dict(query="Unfindable?", answer="No", question_type="temporal_query",
         evidence_list=[ev(C, "A completely different sentence about snowfall in the mountains.")]),
]


@pytest.fixture()
def converted(tmp_path):
    raw = tmp_path / "raw" / "multihoprag"
    raw.mkdir(parents=True)
    (raw / "corpus.json").write_text(json.dumps(ARTICLES))
    (raw / "MultiHopRAG.json").write_text(json.dumps(QUESTIONS))
    report = multihoprag.convert(tmp_path / "raw", tmp_path / "out")
    return tmp_path / "out" / "multihoprag", report


def all_rows(out, kind):
    return {r["id"]: r for s in ("dev", "test") for r in read_jsonl(out / kind / f"{s}.jsonl")}


def test_corpus_keeps_bodies_unchanged_with_metadata(converted):
    out, _ = converted
    docs = {d.doc_id: d for d in corpus.load(out / "corpus" / "multihoprag.json")}
    assert list(docs) == ["multihoprag/0001", "multihoprag/0002", "multihoprag/0003"]
    assert docs["multihoprag/0002"].text == ARTICLES[1]["body"]
    assert docs["multihoprag/0001"].meta == dict(url=A, outlet="Wire", author="R. Writer", category="business",
                                                 published_at="2023-10-01T00:00:00")
    assert docs["multihoprag/0001"].license == "ODC-BY"


def test_gold_spans_point_at_the_evidence_text(converted):
    out, report = converted
    gold, texts = all_rows(out, "gold"), corpus.texts(out / "corpus" / "multihoprag.json")
    first = [texts[s["file_path"]][s["span"][0]:s["span"][1]] for s in gold["multihoprag/q0001"]["snippets"]]
    assert first[0] == "The bank held rates at 5.25%."
    assert first[1] == ARTICLES[1]["body"]  # found through the skeleton (double space), final period kept
    second = gold["multihoprag/q0002"]
    assert [texts[s["file_path"]][s["span"][0]:s["span"][1]] for s in second["snippets"]] == ["Markets rose.", "It rained."]
    assert second["snippets"][0]["span"][0] == ARTICLES[0]["body"].index("Markets rose.")  # first occurrence
    assert report["evidence"] == {"substring": 3, "skeleton exact": 1, "occurs more than once (first used)": 1}


def test_null_queries_are_kept_without_spans_and_bad_evidence_drops_the_question(converted):
    out, report = converted
    gold = all_rows(out, "gold")
    assert gold["multihoprag/q0003"] == dict(id="multihoprag/q0003", snippets=[], answer="Insufficient information.",
                                             answerable=False)
    assert "multihoprag/q0004" not in gold and "multihoprag/q0005" not in gold
    assert report["dropped"] == {"evidence article not in corpus": 1, "evidence not located": 1}
    assert report["questions_in"] == 5 and report["questions_out"] == 3 and report["drop_rate"] == 0.4


def test_questions_files_hold_no_gold_and_splits_are_frozen(converted):
    out, report = converted
    questions = all_rows(out, "questions")
    assert set(questions) == set(all_rows(out, "gold")) and len(questions) == 3
    assert all(set(q) == {"id", "question", "answer_type"} for q in questions.values())
    assert questions["multihoprag/q0001"]["answer_type"] == "comparison"
    assert sum(report["split"]["questions"].values()) == 3 and report["split"]["seed"] == split.SEED
    assert report["linkage"]["largest_group_articles"] == 3 and report["linkage"]["largest_group_questions"] == 2
    assert split.check_sums(out) == []
    names = [line.split("  ")[1] for line in (out / "SHA256SUMS").read_text().splitlines()]
    assert "corpus/multihoprag.json" in names and "gold/test.jsonl" in names and "report.json" in names
    (out / "gold" / "dev.jsonl").write_text("{}\n")
    assert split.check_sums(out) == ["gold/dev.jsonl"]


def test_split_side_is_seeded_stable_and_near_the_fraction():
    sides = [split.side("d", f"g{k}") for k in range(20000)]
    assert abs(sides.count("dev") / len(sides) - split.DEV_FRACTION) < 0.015
    assert split.side("d", "g1") == split.side("d", "g1") and split.side("d", "g1", dev_fraction=1.0) == "dev"
    assert sides != [split.side("d", f"g{k}", seed=7) for k in range(20000)]


def test_components_counts_linked_articles():
    assert multihoprag.components([["a", "b"], ["b", "c"], ["d", "e"], ["f"]]) == (3, 3, 2)
    assert multihoprag.components([]) == (0, 0, 0)


def test_cli_convert(converted, tmp_path, capsys):
    cli.main(["convert", "--raw", str(tmp_path / "raw"), "--out", str(tmp_path / "again"), "multihoprag"])
    assert "multihoprag: 3 of 5 questions kept (drop rate 40.00%)" in capsys.readouterr().out
    # the same inputs give byte-identical files
    assert (tmp_path / "again" / "multihoprag" / "SHA256SUMS").read_text() == (converted[0] / "SHA256SUMS").read_text()
    with pytest.raises(SystemExit, match="No converter yet for: finder"):
        cli.main(["convert", "--raw", "r", "--out", "o", "finder"])
