import json

import pytest

from eval import train_split
from eval.split import write_rows


def q(qid, *docs):
    return dict(id=qid, query="Consider X; what?", snippets=[dict(file_path=d, span=[0, 5]) for d in docs])


def setup(tmp_path, pool, dev, mini):
    write_rows(tmp_path / "gold" / "test.jsonl", pool)
    write_rows(tmp_path / "gold" / "dev.jsonl", dev)
    write_rows(tmp_path / "gold" / "mini776.jsonl", mini)
    (tmp_path / "mini-documents.json").write_text(json.dumps(sorted({s["file_path"] for r in mini for s in r["snippets"]})))


def test_drops_mini_questions_and_documents(tmp_path, monkeypatch):
    mini = [q(f"cuad/{i}", "cuad/m.txt") for i in range(776)]
    pool = mini + [q("cuad/900", "cuad/a.txt"), q("cuad/901", "cuad/a.txt", "cuad/m.txt")]
    setup(tmp_path, pool, [q("cuad/950", "cuad/d.txt")], mini)
    train = train_split.build(tmp_path)
    assert [r["id"] for r in train] == ["cuad/900"]
    assert (tmp_path / "train.jsonl").read_text().count("\n") == 1


def test_refuses_dev_overlap(tmp_path):
    mini = [q(f"cuad/{i}", "cuad/m.txt") for i in range(776)]
    setup(tmp_path, mini + [q("cuad/900", "cuad/d.txt")], [q("cuad/950", "cuad/d.txt")], mini)
    with pytest.raises(ValueError):
        train_split.build(tmp_path)
