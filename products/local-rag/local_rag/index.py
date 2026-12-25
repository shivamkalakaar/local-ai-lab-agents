"""Build immutable Lance indices in a staging directory before publishing them.

The manifest records the corpus, the counts, the embedder and summary revisions and the preset used to build the
index. Indices built by the legal research code (without page, section or unit kind columns) still open: missing
fields take their defaults."""
import hashlib
import json
import math
import tempfile
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import lancedb
import pyarrow as pa

from .chunks import chunks
from .route import MIN_MARGIN, MIN_SCORE, make_router
from .sentences import sentences
from .summaries import cached_summary

DOC_FIELDS = dict(doc_id="", title="", source="", license="", length=0, summary="", pages=0, format="txt", meta="{}")
UNIT_FIELDS = dict(kind="sentence", page=0, section="", table=-1, display="")


def literal(value):
    return "'" + value.replace("'", "''") + "'"


def within(doc_ids):
    """A Lance filter for one or several documents."""
    ids = list(dict.fromkeys(doc_ids))
    if len(ids) == 1:
        return "doc_id = " + literal(ids[0])
    return "doc_id IN (" + ", ".join(map(literal, ids)) + ")"


def build(documents, out, corpus, embedder, summarize, revision, cache=None, preset=None, vectors=None):
    """Index documents. `preset` (a Preset) sets the unit cap and chunk size and is recorded in the manifest;
    without it the legal defaults apply (no cap, 500 characters). `vectors` is an optional dict that caches passage
    vectors across builds, as for a session whose index is rebuilt after each upload."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    cache = cache or out.with_suffix(".summaries.sqlite")
    max_chars = preset.index["max_unit_chars"] if preset else 0
    target = preset.index["chunk_size"] if preset else 500
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "index"
        db = lancedb.connect(stage)
        tables, pending = {}, defaultdict(list)

        def flush(name):
            rows = pending[name]
            batch = pa.Table.from_pylist(rows)
            if name == "chunks":
                dim = len(rows[0]["vector"])
                batch = batch.set_column(batch.schema.get_field_index("vector"), "vector",
                                         batch["vector"].cast(pa.list_(pa.float32(), dim)))
            if name in tables:
                tables[name].add(batch)
            else:
                tables[name] = db.create_table(name, batch)
            rows.clear()

        for doc in documents:
            summary = cached_summary(cache, doc, summarize, revision)
            pending["docs"].append(dict(doc_id=doc.doc_id, title=doc.title, source=doc.source, license=doc.license,
                                        text=doc.text, summary=summary, length=len(doc.text), pages=doc.pages,
                                        format=doc.format, meta=json.dumps(doc.meta, sort_keys=True)))
            units = list(sentences(doc, max_chars))
            pending["sentences"].extend(units)
            passages = list(chunks(doc, units, summary, target))
            for i in range(0, len(passages), 64):
                group = passages[i:i + 64]
                keys = [hashlib.sha256((embedder.revision + "\0" + r["content"]).encode()).hexdigest()
                        for r in group]
                missing = [r["content"] for r, key in zip(group, keys) if vectors is None or key not in vectors]
                fresh = iter(embedder.documents(missing) if missing else [])
                for row, key in zip(group, keys, strict=True):
                    vector = vectors[key] if vectors is not None and key in vectors else list(map(float, next(fresh)))
                    if vectors is not None:
                        vectors[key] = vector
                    pending["chunks"].append(dict(row, vector=vector))
            for name, threshold in (("docs", 16), ("sentences", 16000), ("chunks", 4096)):
                if len(pending[name]) >= threshold:
                    flush(name)
        for name in pending:
            if pending[name]:
                flush(name)
        if "chunks" not in tables:
            raise ValueError("The corpus contains no searchable sentences")
        passages = tables["chunks"]
        passages.create_fts_index("content")
        passages.create_scalar_index("doc_id")
        count = passages.count_rows()
        if count >= 256:
            passages.create_index(metric="cosine", index_type="IVF_FLAT",
                                  num_partitions=max(1, int(math.sqrt(count))))
        tables["docs"].create_scalar_index("doc_id")
        tables["sentences"].create_scalar_index("doc_id")
        (stage / "manifest.json").write_text(json.dumps(dict(corpus=corpus, chunks=count,
            documents=tables["docs"].count_rows(), sentences=tables["sentences"].count_rows(),
            embedder=embedder.revision, summarizer=revision, schema=2,
            preset=preset.manifest() if preset else None)))
        stage.rename(out)


class Index:
    def __init__(self, path, embedder=None, router="prefix", route_min_score=MIN_SCORE, route_min_margin=MIN_MARGIN):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_bytes())
        if embedder and self.manifest["embedder"] != embedder.revision:
            raise ValueError("Query embedder differs from index build")
        self.embedder = embedder
        db = lancedb.connect(path)
        self.docs, self.spans, self.chunks = (db.open_table(x) for x in ("docs", "sentences", "chunks"))
        names = set(self.docs.schema.names)
        metadata = self.docs.search().select([k for k in DOC_FIELDS if k in names]).limit(
            self.manifest["documents"]).to_list()
        self.meta = {}
        for d in metadata:
            row = {**DOC_FIELDS, **d}
            row["meta"] = json.loads(row["meta"] or "{}")
            self.meta[d["doc_id"]] = row
        self.chunk_fields = [k for k in ("chunk_id", "doc_id", "start", "end", "content", "page", "section")
                             if k in set(self.chunks.schema.names)]
        self.router = make_router(router, list(self.meta.values()), route_min_score, route_min_margin)
        # Caches belong to this index, so that a session's rebuilt index never serves an older text.
        self.text = lru_cache(maxsize=32)(self._text)
        self.sentence_rows = lru_cache(maxsize=64)(self._sentence_rows)

    def _text(self, doc):
        if doc not in self.meta:
            raise KeyError(doc)
        return self.docs.search().where("doc_id = " + literal(doc)).select(["text"]).limit(1).to_list()[0]["text"]

    def _sentence_rows(self, doc):
        if doc not in self.meta:
            raise KeyError(doc)
        rows = self.spans.search().where("doc_id = " + literal(doc)).limit(None).to_list()
        return sorted(({**UNIT_FIELDS, **r} for r in rows), key=lambda s: s["number"])

    def intersect(self, doc, start, end):
        if start >= end:
            return []
        rows = self.sentence_rows(doc)
        first = bisect_left(rows, start + 1, key=lambda r: r["end"])
        last = bisect_left(rows, end, key=lambda r: r["start"])
        return rows[first:last]

    def window(self, doc, start=0, end=None):
        meta = self.meta[doc]
        start = min(start, meta["length"])
        end = min(meta["length"], start + 20000, end if end is not None else meta["length"])
        if start < 0 or end < start:
            raise ValueError("Invalid document window")
        rows = self.intersect(doc, start, end)
        return {**public(meta), "offset": start, "text": self.text(doc)[start:end],
                "sentences": [{k: row[k] for k in ("sid", "start", "end", "kind", "page", "section")}
                              for row in rows]}


def public(meta):
    """Document metadata for the API: everything except the summary."""
    return {k: v for k, v in meta.items() if k != "summary"}
