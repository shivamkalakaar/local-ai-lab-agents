"""Corpus and query-only questions for the S2 course benchmark in Legal RAG (S8 robustness check H4).

The S2 corpus is the CS329Z HW1 data: Markdown company documents and an email archive in JSON Lines. Each Markdown
file becomes one document. Emails are grouped into one document per calendar month of their `date` field (its first
seven characters, as the S2 questions define months), rendered as plain text in date order, so that the summary step
costs one generator call per month rather than one per email. The manifest has the layout that
legal_rag.corpus.load_manifest reads (content-addressed texts in objects/ beside it), so the product's own
summaries and index commands build the index from it unchanged.

    .venv/bin/python -m eval.s2_corpus corpus --docs <hw1>/data/docs --emails <hw1>/data/emails/emails.jsonl \
        --out work/s2/corpora
    .venv/bin/python -m eval.s2_corpus questions --tasks work/s2/tasks.json --out work/s2/questions.jsonl

`questions` writes the query-only file that eval/run.py expects; the accepted answers in tasks.json stay where they
are. posttrain/s2_h4.py writes tasks.json from the S2 task list and scores the runs.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from legal_rag.corpus import Document, atomic_write, digest

NAME = "s2"
LICENSE = "CS329Z HW1 course data (evaluation only)"
# eval/run.py accepts IDs of the form source/name with letters, digits and underscores.
SAFE = re.compile(r"[^A-Za-z0-9_]")


def markdown_documents(folder):
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        yield Document(f"docs/{path.name}", path.stem, "docs", LICENSE, text)


def render(email):
    """One email as plain text: its sender, recipients, date and subject, a blank line, then the body."""
    head = [f"From: {email['from']}", f"To: {', '.join(email['to'])}", f"Date: {email['date']}",
            f"Subject: {email['subject']}"]
    body = email["body"].replace("\r\n", "\n").replace("\r", "\n").strip()
    return "\n".join(head) + "\n\n" + body


def email_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def month_documents(emails):
    """One document per calendar month, emails in date order (ties keep archive order)."""
    months = defaultdict(list)
    for position, email in enumerate(emails):
        if not re.fullmatch(r"\d{4}-\d\d", email["date"][:7]):
            raise ValueError(f"Email {email.get('id')} has no ISO date")
        months[email["date"][:7]].append((email["date"], position, email))
    for month in sorted(months):
        ordered = [email for _, _, email in sorted(months[month], key=lambda item: item[:2])]
        yield Document(f"emails/{month}.txt", f"emails-{month}", "emails", LICENSE,
                       "\n\n".join(render(email) for email in ordered)), len(ordered)


def write_manifest(root, docs_folder, emails_path, name=NAME):
    """Write <root>/<name>.json and the texts in <root>/objects; return the manifest."""
    root = Path(root)
    emails = email_rows(emails_path)
    documents = [(doc, None) for doc in markdown_documents(docs_folder)] + list(month_documents(emails))
    if not documents:
        raise ValueError("No documents found")
    rows, counts = [], Counter()
    for doc, email_count in documents:
        data = doc.text.encode()
        sha = digest(data)
        blob = root / "objects" / sha
        if not blob.exists():
            atomic_write(blob, data)
        row = dict(doc_id=doc.doc_id, title=doc.title, source=doc.source, license=doc.license, sha256=sha,
                   characters=len(doc.text))
        if email_count is not None:
            row["emails"] = email_count
        rows.append(row)
        counts[doc.source] += 1
    if len({r["doc_id"] for r in rows}) != len(rows):
        raise ValueError("Document IDs must be unique")
    if sum(r.get("emails", 0) for r in rows) != len(emails):
        raise ValueError("Every email must belong to exactly one month")
    inputs = [dict(name=f"docs/{p.name}", sha256=digest(p.read_bytes())) for p in sorted(Path(docs_folder).glob("*.md"))]
    inputs.append(dict(name=Path(emails_path).name, sha256=digest(Path(emails_path).read_bytes()), emails=len(emails)))
    manifest = dict(corpus=name, document_count=len(rows), source_counts=dict(counts),
                    characters=sum(r["characters"] for r in rows), inputs=inputs, documents=rows)
    atomic_write(root / f"{name}.json", json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    return manifest


def question_id(turn_id):
    return f"{NAME}/{SAFE.sub('_', turn_id)}"


def query_rows(tasks):
    """Query-only rows, one per turn. A later turn becomes a standalone question that repeats the earlier turns'
    questions for context, since each Legal RAG question is answered on its own."""
    rows = []
    for task in tasks:
        earlier = []
        for turn in task["turns"]:
            query = turn["question"]
            if earlier:
                query = "\n\n".join(earlier) + "\n\nFollow-up question: " + turn["question"]
            rows.append(dict(id=question_id(turn["id"]), query=query))
            earlier.append(turn["question"])
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Question IDs collide after replacing characters outside [A-Za-z0-9_]")
    return rows


def write_questions(path, tasks):
    rows = query_rows(tasks)
    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    corpus = sub.add_parser("corpus")
    corpus.add_argument("--docs", required=True, type=Path, help="folder of Markdown documents")
    corpus.add_argument("--emails", required=True, type=Path, help="emails.jsonl")
    corpus.add_argument("--out", required=True, type=Path, help="corpus folder (manifest and objects/)")
    corpus.add_argument("--name", default=NAME)
    questions = sub.add_parser("questions")
    questions.add_argument("--tasks", required=True, type=Path, help="tasks.json written by posttrain/s2_h4.py")
    questions.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    if args.cmd == "corpus":
        manifest = write_manifest(args.out, args.docs, args.emails, args.name)
        print(json.dumps({k: manifest[k] for k in ("corpus", "document_count", "source_counts", "characters")}))
    else:
        rows = write_questions(args.out, json.loads(args.tasks.read_bytes()))
        print(f"{len(rows)} questions -> {args.out}")


if __name__ == "__main__":
    main()
