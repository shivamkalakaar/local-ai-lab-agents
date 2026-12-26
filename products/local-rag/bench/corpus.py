"""Corpus manifests in two layouts.

objects: the product's layout (local_rag.corpus). <name>.json lists every document (doc_id, title, source, license,
  sha256, characters, and for parsed files layout_sha256, pages, format and meta); the UTF-8 text and the layout JSON
  are content-addressed files in objects/ beside it. local_rag.corpus.load_manifest reads it unchanged.
pack: for corpora of millions of short passages (BEIR, HotpotQA's Wikipedia abstracts), where one file per document
  would strain the scratch file system. The texts are concatenated in texts.bin, and documents.jsonl gives each
  document's byte offset, length and SHA-256. load() reads both layouts.

Character spans in the gold files index the Python string of a document's decoded text (Unicode code points).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from .common import CHECKED, atomic_write, dumps, iter_jsonl, sha256_bytes, write_json


@dataclass
class Doc:
    doc_id: str
    title: str
    source: str
    license: str
    text: str
    layout: dict | None = None
    meta: dict = field(default_factory=dict)


class CorpusWriter:
    def __init__(self, root, name, layout="objects", **fields):
        if layout not in ("objects", "pack"):
            raise ValueError(f"Unknown layout {layout}")
        self.root, self.name, self.layout, self.fields = Path(root), name, layout, fields
        self.rows, self.ids, self.characters, self.offset = [], set(), 0, 0
        self.root.mkdir(parents=True, exist_ok=True)
        if layout == "pack":
            self.pack = open(self.root / "texts.bin.part", "wb")
            self.index = open(self.root / "documents.jsonl.part", "w", encoding="utf-8")

    def store(self, data):
        sha = sha256_bytes(data)
        blob = self.root / "objects" / sha
        if not blob.exists():
            atomic_write(blob, data)
        return sha

    def add(self, doc):
        if doc.doc_id in self.ids:
            raise ValueError(f"Duplicate document ID {doc.doc_id}")
        self.ids.add(doc.doc_id)
        data = doc.text.encode()
        row = dict(doc_id=doc.doc_id, title=doc.title, source=doc.source, license=doc.license,
                   sha256=sha256_bytes(data), characters=len(doc.text))
        self.characters += len(doc.text)
        if self.layout == "objects":
            self.store(data)
            if doc.layout is not None:
                layout = json.dumps(doc.layout, sort_keys=True, ensure_ascii=False).encode()
                row["layout_sha256"] = self.store(layout)
                row.update(pages=int(doc.layout.get("page_count") or 0), format=doc.layout.get("format") or "txt")
            if doc.meta:
                row["meta"] = doc.meta
            self.rows.append(row)
        else:
            row.update(offset=self.offset, length=len(data))
            if doc.meta:
                row["meta"] = doc.meta
            self.pack.write(data)
            self.offset += len(data)
            self.index.write(dumps(row) + "\n")
        return row

    def close(self):
        manifest = dict(corpus=self.name, layout=self.layout, document_count=len(self.ids),
                        characters=self.characters, checked=CHECKED, **self.fields)
        if self.layout == "objects":
            manifest["documents"] = self.rows
        else:
            self.pack.close()
            self.index.close()
            (self.root / "texts.bin.part").replace(self.root / "texts.bin")
            (self.root / "documents.jsonl.part").replace(self.root / "documents.jsonl")
            manifest.update(documents_file="documents.jsonl", texts_file="texts.bin")
        write_json(self.root / f"{self.name}.json", manifest)
        return manifest


def rows(manifest_path):
    path = Path(manifest_path)
    manifest = json.loads(path.read_bytes())
    if manifest.get("layout", "objects") == "objects":
        yield from manifest["documents"]
    else:
        yield from iter_jsonl(path.parent / manifest["documents_file"])


def load(manifest_path, verify=True):
    """Documents of a corpus in either layout, with checksums verified."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_bytes())
    pack = None
    if manifest.get("layout", "objects") == "pack":
        pack = open(path.parent / manifest["texts_file"], "rb")
    try:
        for r in rows(path):
            if pack is None:
                data = (path.parent / "objects" / r["sha256"]).read_bytes()
            else:
                pack.seek(r["offset"])
                data = pack.read(r["length"])
            if verify and sha256_bytes(data) != r["sha256"]:
                raise ValueError(f"Text checksum mismatch: {r['doc_id']}")
            layout = None
            if r.get("layout_sha256"):
                raw = (path.parent / "objects" / r["layout_sha256"]).read_bytes()
                if verify and sha256_bytes(raw) != r["layout_sha256"]:
                    raise ValueError(f"Layout checksum mismatch: {r['doc_id']}")
                layout = json.loads(raw)
            yield Doc(r["doc_id"], r["title"], r["source"], r["license"], data.decode(), layout,
                      dict(r.get("meta") or {}))
    finally:
        if pack is not None:
            pack.close()


def texts(manifest_path, wanted=None):
    """{doc_id: text} for the wanted documents (all when None)."""
    return {d.doc_id: d.text for d in load(manifest_path) if wanted is None or d.doc_id in wanted}
