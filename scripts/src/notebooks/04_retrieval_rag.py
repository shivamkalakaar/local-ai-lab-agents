# %% [markdown]
# # 04 · Retrieval (RAG): hybrid search with checked citations
# **Local AI Lab** · CS329Z Lecture 3 · [Module 04](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m4)
#
# **Objective.** We build a retrieval-augmented generation (RAG) pipeline over the contract set and measure each stage separately. The pipeline is a robust default configuration: chunk on document structure, prepend a short context note to each chunk, search in two ways (keyword and semantic), merge the rankings with reciprocal rank fusion (RRF), and verify every citation in code. All components run locally, including the embedding model.

# %%
# EXTRA: rank-bm25
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from lal.data import contract, sections, ids, labels
# lal.llm = the OpenAI client pointed at the local Ollama server, http://localhost:11434/v1 (see notebook 00)
from lal.llm import structured
from lal.checks import quote_is_in_doc, check

# %% [markdown]
# ## 1. Structural chunking with context
# Each chunk is one section of one contract. We prepend a short note that states its source contract and section (Anthropic's "contextual retrieval"), which benefits both search methods.

# %%
chunks = []
for cid in ids():
    for s in sections(contract(cid)):
        chunks.append({"id": f"{cid}#{s['id']}", "contract": cid, "section": s["id"],
                       "context": f"From {cid}, section {s['id']} ({s['title']}).", "text": s["text"]})
print(len(chunks), "chunks. Example:", chunks[6])

# %% [markdown]
# ## 2. Two searches, merged with RRF
# - **Keyword search**: BM25, which scores chunks by shared words.
# - **Semantic search**: cosine similarity between `bge-small-en-v1.5` embeddings of the query and each chunk.
# - **RRF**: each chunk receives 1 / (k + rank) from each ranking, with k = 60, and the sums determine the final order.

# %%
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")      # small, local embedding model
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # what bge models expect on queries
tok = lambda s: re.findall(r"\w+", s.lower())                 # word tokens, so "msa_15," matches "msa_15"

class HybridIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        docs = [f"{c['context']}\n{c['text']}" for c in chunks]
        self.bm25 = BM25Okapi([tok(d) for d in docs])
        self.vecs = embedder.encode(docs, normalize_embeddings=True, show_progress_bar=False)

    def keyword(self, q, n):
        return list(np.argsort(-self.bm25.get_scores(tok(q)))[:n])

    def semantic(self, q, n):
        qv = embedder.encode([QUERY_PREFIX + q], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.vecs @ qv))[:n])

    def search(self, q, k=5, pool=50, mode="hybrid", rrf_k=60):
        if mode == "keyword": return [self.chunks[i] for i in self.keyword(q, k)]
        if mode == "semantic": return [self.chunks[i] for i in self.semantic(q, k)]
        scores = {}
        for ranking in (self.keyword(q, pool), self.semantic(q, pool)):
            for r, i in enumerate(ranking):
                scores[i] = scores.get(i, 0) + 1 / (rrf_k + r + 1)
        return [self.chunks[i] for i in sorted(scores, key=scores.get, reverse=True)[:k]]

index = HybridIndex(chunks)
for c in index.search("msa_15 cap on damages", k=3):
    print(c["id"], "|", c["text"][:80])

# %% [markdown]
# ## 3. Retrieval evaluated in isolation: recall@k
# Recall@k: the fraction of queries whose gold chunk appears among the top k results. The 30 test queries (3 per contract for 10 contracts) use wording that differs from the contract text ("cap on damages" vs. "limitation of liability") and contain exact contract IDs.
#
# **Expected observation.** The check below requires hybrid recall@3 to be at least as high as keyword-only recall@3.

# %%
QUERIES = []
for cid in ids()[:10]:
    QUERIES += [(f"{cid} cap on damages", f"{cid}#7"), (f"which state's law applies in {cid}", f"{cid}#10"),
                (f"{cid} how do we stop it renewing", f"{cid}#4")]

def recall_at_k(mode, k=3):
    return sum(any(c["id"] == gold for c in index.search(q, k=k, mode=mode)) for q, gold in QUERIES) / len(QUERIES)

for mode in ("keyword", "semantic", "hybrid"):
    print(f"{mode:9} recall@3 = {recall_at_k(mode):.0%}")

# %% [markdown]
# ## 4. Answers from retrieved chunks, with citations verified in code
# The model answers only from the top 4 chunks and returns a chunk id and an exact quote. Code then confirms that the cited chunk was retrieved and that the quote occurs in its text.

# %%
from pydantic import BaseModel
class Answer(BaseModel):
    answer: str
    chunk_id: str
    quote: str

def rag(question, k=4):
    hits = index.search(question, k=k)
    ctx = "\n\n".join(f"[{c['id']}] {c['text']}" for c in hits)
    a = structured([{"role": "system", "content": "Answer only from the sources. Give the source id and an exact quote."},
                    {"role": "user", "content": f"Sources:\n{ctx}\n\nQuestion: {question}"}], Answer)
    cid = a.chunk_id.strip().strip("[]")                     # models often copy the brackets
    src = next((c for c in hits if c["id"] == cid), None)
    a_ok = src is not None and quote_is_in_doc(a.quote, src["text"])
    return a, a_ok

a, ok = rag("What is the liability cap in msa_20?")
print(a.model_dump(), "\ncitation verified:", ok)

# %%
check("hybrid recall@3 is at least as good as keyword-only", recall_at_k("hybrid") >= recall_at_k("keyword"))
check("RAG answer cites a real quote", ok)

# %% [markdown]
# ## Exercises
# 1. Remove the context note from each chunk and rerun recall@k. Identify which recall values drop.
# 2. Add a reranker: `from sentence_transformers import CrossEncoder; CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`, score the top 20, keep 4.
#
# **Next module:** 05 · Tools

# %% [markdown]
# ## Reference solutions

# %%
# Solution 1: the same index WITHOUT the context note on each chunk
plain_index = HybridIndex([{**c, "context": ""} for c in chunks])
def recall_with(idx, mode, k=3):
    return sum(any(c["id"] == gold for c in idx.search(q, k=k, mode=mode)) for q, gold in QUERIES) / len(QUERIES)
print(f"{'mode':9} {'with context':>13} {'without':>8}")
for mode in ("keyword", "semantic", "hybrid"):
    print(f"{mode:9} {recall_with(index, mode):>13.0%} {recall_with(plain_index, mode):>8.0%}")
# What to notice: our queries name the contract ("msa_07 cap on damages"), but the chunk text alone never says which
# contract it is from. The context note carries that, which is exactly why contextual retrieval helps.

# %%
# Solution 2: add a reranker: fetch 20, rerank with a cross-encoder, keep the best
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
def search_rerank(q, k=3, first=20):
    cands = index.search(q, k=first)
    scores = reranker.predict([(q, f"{c['context']} {c['text']}") for c in cands])
    return [c for _, c in sorted(zip(scores, cands), key=lambda x: -x[0])][:k]
rr = sum(any(c["id"] == gold for c in search_rerank(q)) for q, gold in QUERIES) / len(QUERIES)
print(f"hybrid recall@3 {recall_at_k('hybrid'):.0%} -> hybrid + rerank recall@3 {rr:.0%}")
