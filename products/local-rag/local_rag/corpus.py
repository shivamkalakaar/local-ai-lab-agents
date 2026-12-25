"""Corpus manifests and a shared, content-addressed store of UTF-8 texts and layouts.

A manifest lists documents with their title, source, license and the SHA-256 digest of their text, which is kept at
objects/<digest> next to the manifest. A document parsed from PDF, Word, HTML or Markdown also has a layout (its
regions, pages and sections, see ingest.py), kept as a JSON object in the same store. Documents without a layout are
plain text and are split into sentences in one pass, as in the legal corpora."""
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


@dataclass
class Document:
    doc_id: str
    title: str
    source: str
    license: str
    text: str
    layout: dict | None = None  # regions, pages and sections from ingest.parse; None for plain text
    meta: dict = field(default_factory=dict)  # for example company, ticker, form and fiscal_year

    @property
    def pages(self):
        return int((self.layout or {}).get("page_count") or 0)

    @property
    def format(self):
        return (self.layout or {}).get("format") or "txt"


def store(root, doc):
    """Write a document's text (and layout) objects and return its manifest row."""
    root = Path(root)
    data = doc.text.encode()
    sha = digest(data)
    if not (root / "objects" / sha).exists():
        atomic_write(root / "objects" / sha, data)
    row = dict(doc_id=doc.doc_id, title=doc.title, source=doc.source, license=doc.license, sha256=sha,
               characters=len(doc.text))
    if doc.layout is not None:
        layout = json.dumps(doc.layout, sort_keys=True, ensure_ascii=False).encode()
        row["layout_sha256"] = digest(layout)
        if not (root / "objects" / row["layout_sha256"]).exists():
            atomic_write(root / "objects" / row["layout_sha256"], layout)
        row.update(pages=doc.pages, format=doc.format)
    if doc.meta:
        row["meta"] = doc.meta
    return row


def write_manifest(root, name, rows, **fields):
    if len({r["doc_id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate document IDs in {name}")
    manifest = dict(corpus=name, document_count=len(rows), characters=sum(r["characters"] for r in rows),
                    **fields, documents=rows)
    atomic_write(Path(root) / (name + ".json"), json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    return manifest


def read_object(root, sha):
    raw = (Path(root) / "objects" / sha).read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"Object checksum mismatch: {sha}")
    return raw


def load_manifest(path):
    path = Path(path)
    data = json.loads(path.read_bytes())
    for r in data["documents"]:
        try:
            text = read_object(path.parent, r["sha256"]).decode()
            layout = json.loads(read_object(path.parent, r["layout_sha256"])) if r.get("layout_sha256") else None
        except ValueError as error:
            raise ValueError(f"Text checksum mismatch: {r['doc_id']}") from error
        yield Document(**{k: r[k] for k in ("doc_id", "source", "title", "license")}, text=text, layout=layout,
                       meta=dict(r.get("meta") or {}))
