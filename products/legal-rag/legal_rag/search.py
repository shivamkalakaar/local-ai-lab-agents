import re
import time
from collections import defaultdict

import regex

from .index import literal
from .route import split_query, terms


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

    def passage(self, row, score, query, match=None):
        doc = row["doc_id"]
        raw = self.index.text(doc)
        sentences = []
        words = terms(query)
        for s in self.index.intersect(doc, row["start"], row["end"]):
            hit = (s["start"] < match[1] and s["end"] > match[0] if match else
                   bool(words & terms(raw[s["start"]:s["end"]])))
            sentences.append(dict(sid=s["sid"], start=s["start"], end=s["end"], hit=hit))
        return dict(doc_id=doc, title=self.index.meta[doc]["title"], source=self.index.meta[doc]["source"],
                    start=row["start"], end=row["end"], chunk_id=row["chunk_id"], score=score,
                    text=raw[row["start"]:row["end"]], sentences=sentences)

    def search(self, query, k=10, doc=None):
        start = time.monotonic()
        if not query.strip() or not 1 <= k <= 100:
            raise ValueError("Expected a query and k between 1 and 100")
        if doc is not None:
            route = dict(doc_id=doc, title=self.index.meta[doc]["title"], score=1.0)
        else:
            route = self.index.router.route(query)
        _, question = split_query(query) if route else ("", query)
        index = self.index
        if index.embedder is None:
            raise RuntimeError("The query embedder is unavailable")
        candidates = min(200, max(24, 4 * k))
        dense = index.chunks.search(index.embedder.query(question), query_type="vector").distance_type("cosine")
        if route:
            dense = dense.bypass_vector_index()
        lexical = index.chunks.search(question, query_type="fts", fts_columns="content")
        rows, rankings = {}, []
        for search in (lexical, dense):
            if route:
                search = search.where("doc_id = " + literal(route["doc_id"]), prefilter=True)
            hits = search.select(["chunk_id", "doc_id", "start", "end", "content"]).limit(candidates).to_list()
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

    def exact_search(self, pattern, doc=None, k=8, use_regex=False):
        if not pattern or len(pattern) > 512:
            raise ValueError("Expected a pattern of 1 to 512 characters")
        try:
            expression = regex.compile(pattern if use_regex else re.escape(pattern), regex.I)
        except regex.error as exc:
            raise ValueError("Invalid regular expression") from exc
        results = []
        deadline = time.monotonic() + 6
        for doc_id in ([doc] if doc else self.index.meta):
            raw = self.index.text(doc_id)
            last_end = -1
            for hit in expression.finditer(raw, timeout=max(.001, min(.25, deadline - time.monotonic()))):
                if hit.start() == hit.end() or hit.start() < last_end:
                    continue
                spans = self.index.intersect(doc_id, *hit.span())
                if spans:
                    row = dict(doc_id=doc_id, start=spans[0]["start"], end=spans[-1]["end"], chunk_id=spans[0]["sid"])
                    results.append(self.passage(row, 1.0, pattern, hit.span()))
                    last_end = row["end"]
                    if len(results) == k:
                        return results
            if time.monotonic() >= deadline:
                raise TimeoutError("Exact search time limit reached")
        return results
