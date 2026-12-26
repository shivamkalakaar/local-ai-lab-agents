"""Benchmark data for Local RAG: fetchers pinned to dataset revisions, converters to one common format,
document-grouped development and test splits, and scorers.

The package uses the standard library, pyarrow for Parquet inputs and pypdf for the FinanceBench PDFs (both imported
only where needed). Converters for HTML filings and Markdown 10-K texts parse with the product's own ingest
(local_rag.ingest), so that the corpus text and its table rows are exactly what the product indexes and cites.
Run the commands from products/local-rag: python -m bench --help.
"""
