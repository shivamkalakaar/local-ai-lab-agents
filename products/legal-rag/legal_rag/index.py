"""Build immutable Lance indices in a staging directory before publishing them."""
import json
import math
import tempfile
from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import lancedb
import pyarrow as pa

from .chunks import chunks
from .route import MIN_MARGIN, MIN_SCORE, Router
from .sentences import sentences
from .summaries import cached_summary


def literal(value):
    return "'" + value.replace("'", "''") + "'"


def build(documents, out, corpus, embedder, summarize, revision, cache=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    cache = cache or out.with_suffix(".summaries.sqlite")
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
            pending["docs"].append(dict(asdict(doc), summary=summary, length=len(doc.text)))
            spans = list(sentences(doc))
            pending["sentences"].extend(spans)
            passages = list(chunks(doc, spans, summary))
            for i in range(0, len(passages), 64):
                group = passages[i:i + 64]
                vectors = embedder.documents([r["content"] for r in group])
                for row, vector in zip(group, vectors, strict=True):
                    pending["chunks"].append(dict(row, vector=list(map(float, vector))))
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
            embedder=embedder.revision, summarizer=revision)))
        stage.rename(out)


class Index:
    def __init__(self, path, embedder=None, route_min_score=MIN_SCORE, route_min_margin=MIN_MARGIN):
        self.manifest = json.loads((Path(path) / "manifest.json").read_bytes())
        if embedder and self.manifest["embedder"] != embedder.revision:
            raise ValueError("Query embedder differs from index build")
        self.embedder = embedder
        db = lancedb.connect(path)
        self.docs, self.spans, self.chunks = (db.open_table(x) for x in ("docs", "sentences", "chunks"))
        metadata = self.docs.search().select(["doc_id", "title", "source", "license", "length", "summary"]
                                             ).limit(self.manifest["documents"]).to_list()
        self.meta = {d["doc_id"]: d for d in metadata}
        self.router = Router(metadata, route_min_score, route_min_margin)

    @lru_cache(maxsize=32)
    def text(self, doc):
        if doc not in self.meta:
            raise KeyError(doc)
        return self.docs.search().where("doc_id = " + literal(doc)).select(["text"]).limit(1).to_list()[0]["text"]

    @lru_cache(maxsize=64)
    def sentence_rows(self, doc):
        if doc not in self.meta:
            raise KeyError(doc)
        rows = self.spans.search().where("doc_id = " + literal(doc)).limit(None).to_list()
        return sorted(rows, key=lambda s: s["number"])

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
        return {**{k: v for k, v in meta.items() if k != "summary"},
                "offset": start, "text": self.text(doc)[start:end],
                "sentences": [{k: row[k] for k in ("sid", "start", "end")} for row in rows]}
