# Legal RAG

Legal RAG retrieves passages from a corpus of legal documents and answers questions with short claims, each of
which cites exact sentences of the source. Every sentence has a stable identifier and exact character offsets into
the raw text. The generator cites short identifiers that are valid only within one answer session, and the server
maps them back to stable identifiers and source text; the generator never writes quoted text. A support model
(MiniCheck) scores each claim against its cited sentences, and claims below a threshold are marked as unsupported.
The evaluation covers all 6,889 questions of LegalBench-RAG over 714 documents, split by document into 1,310
development (dev) and 5,579 test questions. The configuration was selected on dev and frozen on 2026-12-14:
`pipeline` mode, routing thresholds 0.58 and 0.00, the reranker, k = 20 passages and support threshold 0.0, so the
support score marks claims but never removes them. With this configuration, the full-scale LegalBench-RAG study
measured a character-level F1
of 0.503 (95% CI 0.476 to 0.527) on the 5,579 test questions, against 0.046 for BM25, with every citation valid. On
the 776 questions shared with the earlier study of harness effects on legal evidence retrieval, its F1 was below both
agent harnesses of that study (`docs/research/legal-retrieval-full-scale.html`). The offline scorer reproduces that
study's reference scores exactly
(Section 4).

## 1. System

| Stage | Implementation |
|---|---|
| Sentences | NUPunkt; each sentence keeps a stable ID and half-open code point offsets (`legal_rag/sentences.py`) |
| Chunks | About 500 characters on sentence boundaries, prefixed with a one-line document summary (`chunks.py`, `summaries.py`) |
| Routing | Terms of the query prefix ("Consider X; ...") matched to document titles and summaries; search is restricted to the best document only if its score and its lead over the runner-up pass two thresholds (`route.py`) |
| Search | LanceDB full-text (BM25) and EmbeddingGemma vectors fused by reciprocal rank fusion with k = 60; an optional reranker; `exact_search` over raw text (`search.py`) |
| Answer, `pipeline` | One generator call over the retrieved sentences (`rag.py`) |
| Answer, `agent` | The generator calls `search`, `exact_search` and `read` (at most 12 calls), then answers (`rag.py`) |
| Citations | Sentences shown to the generator receive session aliases S1, S2, ... in order of first delivery. An answer that cites an alias not shown in the session is rejected, and the generator gets one retry (`cite.py`) |
| Support check | MiniCheck scores each claim once against its cited sentences joined in document order (`cite.py`, `verify.py`) |
| Server | FastAPI with token and cookie authentication, a Host check and the static interface (`server.py`, `API.md`) |

Table 1. Stages of the system and the modules that implement them. Model identities and licenses are in
`MODELS.md`.

The interface in `web/` is a static Next.js export. It shows search results or a cited answer on the left and the
source document on the right; selecting a citation scrolls the document to the cited character span and highlights it.

## 2. Installation

```bash
uv sync                       # retrieval, scoring, server and tests; no model weights
uv sync --extra models        # adds sentence-transformers and transformers, for FarmShare and the hosted demo
cd web && npm ci && npm run build && cd ..   # Node.js 22 or later; writes web/out
uv build                      # wheel with the interface under legal_rag/static
```

## 3. Usage

The release archive of LegalBench-RAG (`official.zip`) and the document groups `train-v1` of the earlier
post-training split are inputs; `$DATA` below stands for the directory that holds them.

```bash
uv run legal-rag corpora --official $DATA/official.zip --out work/corpora     # eval-714 and demo-cc manifests
uv run python -m eval.split --official $DATA/official.zip --train $DATA/train-v1 --out work/splits
uv run legal-rag summaries --corpus work/corpora/eval-714.json --out work/index/eval-714 --model-url URL
uv run legal-rag index --corpus work/corpora/eval-714.json --out work/index/eval-714
LEGAL_RAG_TOKEN=... uv run legal-rag serve --index work/index/eval-714 --model-url URL
```

`URL` is an OpenAI-compatible llama.cpp endpoint ending in `/v1`. Summaries and the index need models and run on
FarmShare (Section 4). `summaries` caches one summary per document in `<out>.summaries.sqlite`; `index` without
`--model-url` reads only this cache and stops at the first document without a cached summary. `serve` listens on 127.0.0.1 by default; another address requires `--public-host`, the one
public host name that the server accepts. Without `LEGAL_RAG_TOKEN`, it creates a token and prints a login link. Further options: `--rerank`, `--k` (passages, default 10), `--threshold` (support
threshold, default 0.5), `--route-min-score` and `--route-min-margin` (routing thresholds, defaults 0.44 and 0.07).
The defaults predate the dev selection; the frozen configuration of the full-scale study is
`--rerank --k 20 --threshold 0 --route-min-score 0.58 --route-min-margin 0`, which the hosted demonstration uses.
`API.md` defines the HTTP interface.

The `demo-cc` corpus contains 1,115 unique texts from CUAD (510 records) and ContractNLI (607 records), both
CC BY 4.0, with 33,573,676 characters; 555 of its texts also occur in `eval-714`. The `eval-714` corpus contains
714 documents with 79,704,214 characters after newline normalization. Each manifest records the SHA-256 digest of
every text, the source archive digests, the license and the date on which the license was checked.

## 4. Evaluation and reproducibility

```bash
uv run python -m eval.run --questions work/splits/dev.jsonl --index work/index/eval-714 --mode pipeline \
    --model-url URL --out work/runs/dev-pipeline --shard 1/8 --resume
uv run python -m eval.score --gold work/splits/gold/dev.jsonl --predictions work/runs/dev-pipeline \
    --index work/index/eval-714 --out work/runs/dev-pipeline/score.json
uv run python -m eval.route_sweep --corpus work/corpora/eval-714.json --splits work/splits --max-wrong 0.01
```

`eval/run.py` accepts the modes `bm25`, `search`, `pipeline` and `agent`. Each answer is written in the authors'
`FILE:`/`QUOTE:` format, where every quote is one cited sentence or a run of consecutive cited sentences, within a
budget of 2,048 characters (the last sentence is cut to fit). `eval/score.py` computes character precision and recall with the LegalBench-RAG code
(`eval/upstream`, MIT), weights the four sources equally and reports 95% intervals from a bootstrap that resamples
contracts. It adds P@k and R@k for search, routing accuracy, sentence recall, citation validity, the rate of
unsupported claims and latency. `eval/route_sweep.py` reports routing accuracy on dev only, over a grid of the two
routing thresholds; it reads no other split.

The jobs in `farmshare/` run on FarmShare: `fetch_models.sh` on a login node (caches the pinned model revisions;
the arguments `embedder`, `reranker` and `verifier` select a subset, and the gated embedder requires a Hugging Face
login), `summaries.sbatch` (document summaries from the generator, one GPU), `index.sbatch` (embeddings and the
LanceDB index from the cached summaries, without the generator, one GPU), `eval.sbatch` (llama.cpp and the runner,
two GPUs, eight shards) and `score.sbatch` (CPU). The generator runs on llama.cpp release b13146 as a host binary
found under `LEGAL_RAG_LLAMA_DIR` (default `/scratch/users/$USER/llama/b13146`); `LEGAL_RAG_LLAMA_SERVER` selects
another binary, and each job records the build with `llama-server --version`. The variable `CORPUS` selects the
corpus of the summary and index jobs. Each job accepts `--dry-run`, which prints the commands without running them. The
environment variables `MODE`, `SPLIT`, `RERANK`, `THRESHOLD`, `K`, `ROUTE_MIN_SCORE` and `ROUTE_MIN_MARGIN` select
the configuration.

`uv run pytest` runs offline with a scripted model, a fake embedder and a two-document index. When the release
archive and the saved outputs of the legal evidence retrieval study are present, `tests/test_parity.py` also checks
that the scorer reproduces that study's reference scores on the 776-question mini set: precision 65.2% and recall 53.5% for Agent Studio, 68.9% and
59.3% for mini-swe-agent, and 4.10% and 14.26% for the BM25 baseline.

## 5. Limitations

- On the 776 questions shared with the legal evidence retrieval study, F1 was 3.6 points below Agent Studio and 7.8
  points below mini-swe-agent with the same model, mainly from lower precision: the system cites sentences outside the answer.
- Evidence is whole sentences within a 2,048-character budget; a sentence that does not fit is cut to fit, as the
  agent harnesses' quotes were in the legal evidence retrieval study. The full-scale runs skipped such sentences instead: in 192 of the 5,579 test questions (171 from MAUD)
  every cited sentence was too long, so those answers returned no evidence. `eval.threshold_sweep.rethreshold`
  keeps the old rule by default so that earlier published runs reproduce.
- The comparison of `pipeline` and `agent` mode was added after the freeze and runs on dev only.
- A route to the wrong document restricts search to that document; routing accuracy is therefore reported
  separately.
- The queries of LegalBench-RAG name their documents, which favours routing; results on queries that do not name a
  document can differ.

## 6. License

The code is released under the MIT License of this repository. `eval/upstream` contains code from LegalBench-RAG
(MIT, ZeroEntropy). CUAD and ContractNLI are distributed under CC BY 4.0. The interface embeds Source Serif 4,
Instrument Sans and JetBrains Mono under the SIL Open Font License 1.1 (`web/public/fonts`). Model licenses are
listed in `MODELS.md`.
