import re
import time
from collections import defaultdict

import regex

from .index import within

MAX_CHOSEN = 100  # documents a query may be limited to


def rrf(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for position, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (60 + position)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class Search:
    def __init__(self, index, reranker=None):
        self.index = index
        self.reranker = reranker

    def chosen(self, docs):
        """Check a user's choice of documents: known IDs, at most MAX_CHOSEN, duplicates removed."""
        docs = list(dict.fromkeys(docs or []))
        if len(docs) > MAX_CHOSEN:
            raise ValueError(f"Choose at most {MAX_CHOSEN} documents")
        unknown = [d for d in docs if d not in self.index.meta]
        if unknown:
            raise KeyError(unknown[0])
        return docs

    def passage(self, row, score, query, match=None):
        index = self.index
        doc = row["doc_id"]
        raw = index.text(doc)
        sentences = []
        words = index.router.tokens(query)
        for s in index.intersect(doc, row["start"], row["end"]):
            hit = (s["start"] < match[1] and s["end"] > match[0] if match else
                   bool(words & index.router.tokens(raw[s["start"]:s["end"]])))
            sentences.append(dict(sid=s["sid"], start=s["start"], end=s["end"], hit=hit, kind=s["kind"],
                                  page=s["page"], display=s["display"]))
        first = sentences[0] if sentences else {}
        return dict(doc_id=doc, title=index.meta[doc]["title"], source=index.meta[doc]["source"],
                    start=row["start"], end=row["end"], chunk_id=row["chunk_id"], score=score,
                    page=row.get("page", first.get("page", 0)), section=row.get("section", ""),
                    text=raw[row["start"]:row["end"]], sentences=sentences)

    def search(self, query, k=10, doc=None, docs=None):
        """Ranked passages. `doc` restricts the search to one document, as the router would; `docs` limits it to the
        documents a user chose, and then no router runs."""
        start = time.monotonic()
        if not query.strip() or not 1 <= k <= 100:
            raise ValueError("Expected a query and k between 1 and 100")
        docs = self.chosen(docs)
        if doc is not None:
            route = dict(doc_id=doc, title=self.index.meta[doc]["title"], score=1.0, doc_ids=[doc])
        elif docs:
            route = None
        else:
            route = self.index.router.route(query)
        scope = route["doc_ids"] if route else docs
        question = self.index.router.question(query) if route else query
        index = self.index
        if index.embedder is None:
            raise RuntimeError("The query embedder is unavailable")
        candidates = min(200, max(24, 4 * k))
        dense = index.chunks.search(index.embedder.query(question), query_type="vector").distance_type("cosine")
        if scope:
            dense = dense.bypass_vector_index()
        lexical = index.chunks.search(question, query_type="fts", fts_columns="content")
        rows, rankings = {}, []
        for search in (lexical, dense):
            if scope:
                search = search.where(within(scope), prefilter=True)
            hits = search.select(index.chunk_fields).limit(candidates).to_list()
            rankings.append([r["chunk_id"] for r in hits])
            rows.update((r["chunk_id"], r) for r in hits)
        ranked = rrf(*rankings)
        if self.reranker and ranked:
            pool = ranked[:candidates]
            scores = self.reranker(question, [rows[key]["content"] for key, _ in pool])
            ranked = sorted(((key, float(score)) for (key, _), score in zip(pool, scores, strict=True)),
                            key=lambda pair: -pair[1])
        return dict(route=route, results=[self.passage(rows[key], score, question) for key, score in ranked[:k]],
                    seconds=time.monotonic() - start)

    def exact_search(self, pattern, doc=None, k=8, use_regex=False, docs=None):
        if not pattern or len(pattern) > 512:
            raise ValueError("Expected a pattern of 1 to 512 characters")
        try:
            expression = regex.compile(pattern if use_regex else re.escape(pattern), regex.I)
        except regex.error as exc:
            raise ValueError("Invalid regular expression") from exc
        results = []
        deadline = time.monotonic() + 6
        for doc_id in ([doc] if doc else self.chosen(docs) or self.index.meta):
            raw = self.index.text(doc_id)
            last_end = -1
            for hit in expression.finditer(raw, timeout=max(.001, min(.25, deadline - time.monotonic()))):
                if hit.start() == hit.end() or hit.start() < last_end:
                    continue
                spans = self.index.intersect(doc_id, *hit.span())
                if spans:
                    row = dict(doc_id=doc_id, start=spans[0]["start"], end=spans[-1]["end"], chunk_id=spans[0]["sid"],
                               page=spans[0]["page"], section=spans[0]["section"])
                    results.append(self.passage(row, 1.0, pattern, hit.span()))
                    last_end = row["end"]
                    if len(results) == k:
                        return results
            if time.monotonic() >= deadline:
                raise TimeoutError("Exact search time limit reached")
        return results
