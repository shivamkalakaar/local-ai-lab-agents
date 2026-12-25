# Local RAG

Local RAG answers questions about a document collection with short claims. Each claim cites the exact sentence or
table row it rests on, and every model runs on hardware the operator controls. It is the general successor of the
Legal RAG system. Its legal configuration is unchanged from the full-scale legal retrieval study.

Your files stay in your private session. They are deleted when the session ends and never used for training.

## Versions

One application serves three versions. They share the code, the models and the hardware, and differ only in their
preset.

| Version | Documents | Routing | Status |
|---|---|---|---|
| General | Files the visitor uploads | None. The visitor picks the documents to search | Settings carried over from Legal; not yet measured |
| Legal | Contracts from CUAD and ContractNLI (CC BY 4.0) | A "Consider X; ..." prefix names the contract | Measured and frozen |
| Finance | SEC EDGAR filings (public records) | Company, ticker, form type and fiscal year anywhere in the question | Under evaluation |

## Presets

A preset (`local_rag/presets/<name>.toml`) fixes two groups of settings.

- **Index time:** the parser, the cap on unit length, the passage size, the section heading patterns and the summary
  prompt with its revision.
- **Query time:** the router and its thresholds, the number of passages (k), the reranker, the support threshold,
  the answer prompt and the tolerance for computed claims.

Each preset also records how its values were chosen. The Legal values were selected on the legal development split
only. Finance values marked as placeholders will be selected on finance development questions only. Command-line
flags may override query-time values. The server reports any override at `/api/config`, and each index records the
preset it was built with.

## Documents and citable units

Uploads may be PDF, Word (.docx), HTML (including SEC inline XBRL filings), plain text or Markdown. The file type is
read from the file's signature, and the extension must agree with it. Docling (IBM, MIT license) parses PDF and Word
files where its models are installed. Elsewhere, built-in parsers read the PDF text layer, Word files and HTML, and
none of them runs a model.

The citable unit is a sentence, a heading or one table row. A table row is shown to the model with its column headers
and units ("in millions"), and its citation points to the exact characters of the row. Every unit keeps its page
number and its section path, for example "Part II > Item 7".

## Computed claims

An answer may state a number it computed from cited numbers: a sum, an average, a difference, a ratio or a growth
rate. The claim then names the operation, its inputs and its result. Code checks three things: that each input is
written in its cited unit, that the arithmetic holds within the preset's tolerance, and that the claim states the
result. The support model is not asked to judge arithmetic.

## Limits

Each upload session accepts at most 50 files, 20 MB per file, 300 pages and 3 million characters. Each file is parsed
in a child process with a time limit (180 s) and, on Linux, a 2 GB memory limit. Word files are limited to 2,000
archive entries and 200 MB unpacked. HTML that declares XML entities is refused. The uploaded file is deleted after
parsing. Only its text, layout and index remain, and they are deleted when the session ends.

## Use

```
uv sync
local-rag ingest reports/*.pdf --name reports --out corpora/ --preset finance
local-rag summaries --corpus corpora/reports.json --out index/reports --preset finance --model-url URL
local-rag index --corpus corpora/reports.json --out index/reports --preset finance
local-rag serve --preset finance --index index/reports --model-url URL
local-rag serve --preset general --uploads --model-url URL
```

`URL` is the `/v1` address of a llama.cpp server running Gemma 4 31B. The Legal collections are rebuilt with
`local-rag legal-corpora`. The server binds to loopback unless `--public-host` is given. It requires a token of at
least 32 characters (`LOCAL_RAG_TOKEN`), sent as the `X-Local-RAG-Token` header or as a session cookie.

Main endpoints: `GET /api/config`, `GET /api/docs`, `GET /api/doc`, `POST /api/search` and `POST /api/answer`. Search
and answer requests accept `docs`, a list of chosen document IDs. When the list is given, no router runs. Upload
sessions add `PUT /api/files?name=...` (the request body is the file), `GET /api/files`, `DELETE /api/files` and
`DELETE /api/session`.

## Models

All shipped models come from US or EU organizations and carry commercial-use licenses. They are EmbeddingGemma 300M
(Google) for search, the Granite English reranker R2 (IBM), MiniCheck Flan-T5 Large for claim support, and Gemma 4
31B (Google) for answers and summaries. Pinned revisions are in `local_rag/models.py`.

## Tests

`uv run pytest` runs offline, with a deterministic embedder and a scripted model. No model is downloaded or run.
