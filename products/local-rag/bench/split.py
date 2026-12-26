"""Seeded development and test splits by group, and the files that freeze them.

Each question belongs to a group (a document, a company, or for multi-document questions the set of documents its
evidence comes from). A group goes to development when the first 8 bytes of SHA-256("<seed>:<dataset>:<group>"),
read as a fraction of 2^64, fall below the development fraction; otherwise to test. The assignment of a group does
not depend on any other group, so adding or removing questions never moves the rest.

A converted dataset is written as:
  questions/<split>.jsonl   what a system may read: id, question, answer_type, meta
  gold/<split>.jsonl        what only the scorer reads: id, snippets (character spans), answer, answerable
  report.json               counts, alignment and drop rates, split settings
  SHA256SUMS                SHA-256 of every file above and of the corpus manifest (sha256sum -c format)
"""
import hashlib
from collections import Counter
from pathlib import Path

from .common import atomic_write, sha256_file, write_json, write_jsonl

SEED = 2026
DEV_FRACTION = 0.3
GOLD_FIELDS = ("snippets", "answer", "answerable")


def side(dataset, group, seed=SEED, dev_fraction=DEV_FRACTION):
    digest = hashlib.sha256(f"{seed}:{dataset}:{group}".encode()).digest()
    return "dev" if int.from_bytes(digest[:8], "big") / 2**64 < dev_fraction else "test"


def write_dataset(out, dataset, rows, report, seed=SEED, dev_fraction=DEV_FRACTION, extra_files=()):
    """Write questions and gold per split, the report and SHA256SUMS. Each row has id, question, answer_type, group,
    the GOLD_FIELDS and optionally meta. Returns the report with the split counts added."""
    out = Path(out)
    parts = {"dev": ([], []), "test": ([], [])}
    groups = {"dev": set(), "test": set()}
    by_type = {"dev": Counter(), "test": Counter()}
    for row in rows:
        s = side(dataset, row["group"], seed, dev_fraction)
        public = dict(id=row["id"], question=row["question"], answer_type=row["answer_type"])
        if row.get("meta"):
            public["meta"] = row["meta"]
        parts[s][0].append(public)
        parts[s][1].append({"id": row["id"], **{k: row[k] for k in GOLD_FIELDS}})
        groups[s].add(row["group"])
        by_type[s][row["answer_type"]] += 1
    files = []
    for s, (questions, gold) in parts.items():
        write_jsonl(out / "questions" / f"{s}.jsonl", questions)
        write_jsonl(out / "gold" / f"{s}.jsonl", gold)
        files += [f"questions/{s}.jsonl", f"gold/{s}.jsonl"]
    report = dict(report, split=dict(seed=seed, dev_fraction=dev_fraction, rule=__doc__.split("\n\n")[1].replace("\n", " "),
                                     questions={s: len(p[0]) for s, p in parts.items()},
                                     groups={s: len(g) for s, g in groups.items()},
                                     answer_types={s: dict(sorted(c.items())) for s, c in by_type.items()}))
    write_json(out / "report.json", report)
    files += ["report.json", *extra_files]
    sums = "".join(f"{sha256_file(out / f)}  {f}\n" for f in sorted(files))
    atomic_write(out / "SHA256SUMS", sums)
    return report


def check_sums(out):
    """Paths whose SHA-256 no longer matches SHA256SUMS (empty when the dataset is intact)."""
    out = Path(out)
    bad = []
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if not (out / name).exists() or sha256_file(out / name) != digest:
            bad.append(name)
    return bad
