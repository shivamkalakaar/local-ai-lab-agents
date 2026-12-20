"""Training split for S8 (post-training): every question of the non-dev pool that touches none of the 72
LegalBench-RAG-mini documents. Reads the directory written by eval/split.py and writes train.jsonl (queries only) and
gold/train.jsonl.

    uv run python -m eval.train_split --splits work/splits

Assertions: no training question is a mini question, no training document is a mini document, and no training document
is a dev document, so the 776 test questions and the dev checkpoint selection stay unseen by training.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .split import read_rows, write_rows


def docs(rows):
    return {s["file_path"] for r in rows for s in r["snippets"]}


def build(splits):
    pool = read_rows(splits / "gold" / "test.jsonl")
    dev = read_rows(splits / "gold" / "dev.jsonl")
    mini = read_rows(splits / "gold" / "mini776.jsonl")
    mini_docs = set(json.loads((splits / "mini-documents.json").read_bytes()))
    if docs(mini) != mini_docs or len(mini) != 776:
        raise ValueError("Mini split and mini-documents.json disagree")
    mini_ids = {r["id"] for r in mini}
    train = [r for r in pool if r["id"] not in mini_ids and not ({s["file_path"] for s in r["snippets"]} & mini_docs)]
    if {r["id"] for r in train} & mini_ids or docs(train) & mini_docs or docs(train) & docs(dev):
        raise ValueError("Training split overlaps the test or dev split")
    write_rows(splits / "train.jsonl", [{k: r[k] for k in ("id", "query")} for r in train])
    write_rows(splits / "gold" / "train.jsonl", train)
    summary = dict(train=len(train), train_documents=len(docs(train)), dropped_touching_mini=len(pool) - len(mini) - len(train),
                   by_source=dict(Counter(r["id"].split("/")[0] for r in train)))
    print(json.dumps(summary))
    return train


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, required=True)
    build(p.parse_args().splits)
