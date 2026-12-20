"""Document-grouped splits; mini selection adapted from legal_eval/official_mini.py."""
import argparse
import json
import random
import unicodedata
from pathlib import Path

from legal_rag.corpus import atomic_write, checked_zip

SOURCES = ("privacy_qa", "contractnli", "maud", "cuad")


def nfc(value):
    return unicodedata.normalize("NFC", value)


def partition(rows, dev_docs):
    dev, test = [], []
    for row in rows:
        members = set(s["file_path"] for s in row["snippets"])
        if members & dev_docs and not members <= dev_docs:
            raise ValueError(f"Document group crosses split: {row['id']}")
        (dev if members <= dev_docs else test).append(row)
    return dev, test


def write_rows(path, rows):
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def generate(official, train, subset, out):
    all_rows, mini = [], []
    with checked_zip(official, "official") as z:
        for source in SOURCES:
            originals = json.loads(z.read(f"benchmarks/{source}.json"))["tests"]
            rows = []
            for i, case in enumerate(originals):
                snippets = [dict(file_path=nfc(s["file_path"]), span=s["span"]) for s in case["snippets"]]
                rows.append(dict(id=f"{source}/{i}", query=case["query"], snippets=snippets))
            all_rows += rows
            ids = list(range(len(rows)))
            if len(ids) > 194:
                ids.sort(key=lambda i: random.Random(originals[i]["snippets"][0]["file_path"]).random())
            mini.extend(rows[i] for i in ids[:194])
    dev_docs = set()
    for shard in ("c08", "c09"):
        root = train / shard / "corpus"
        paths = {nfc(p.relative_to(root).as_posix()) for p in root.rglob("*.txt")}
        if not paths:
            raise ValueError(f"Missing corpus: {root}")
        dev_docs |= paths
    dev, test = partition(all_rows, dev_docs)
    mini_ids = {row["id"] for row in mini}
    keys = {key.replace("-", "/") for key in json.loads(subset.read_bytes())["keys"]}
    if len(all_rows) != 6889 or len(mini_ids) != 776 or len(keys) != 100 or not (
            keys <= mini_ids <= {row["id"] for row in test}):
        raise ValueError("Published subset membership mismatch")
    sets = dict(dev=dev, test=test, mini776=mini, subset100=[r for r in mini if r["id"] in keys])
    for name, rows in sets.items():
        write_rows(out / (name + ".jsonl"), [{k: r[k] for k in ("id", "query")} for r in rows])
        write_rows(out / "gold" / (name + ".jsonl"), rows)
    mini_docs = sorted({s["file_path"] for r in mini for s in r["snippets"]})
    if len(mini_docs) != 72:
        raise ValueError("Unexpected mini corpus")
    atomic_write(out / "mini-documents.json", json.dumps(mini_docs).encode())
    print(json.dumps({name: len(rows) for name, rows in sets.items()}))
    return sets


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--subset", type=Path, default=Path(__file__).with_name("subset100.json"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    generate(args.official, args.train, args.subset, args.out)
