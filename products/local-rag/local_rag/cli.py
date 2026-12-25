"""Command line: build collections and indices, and serve a version of Local RAG.

  local-rag legal-corpora --official legalbenchrag.zip --out corpora/        the two legal collections
  local-rag ingest FILE... --name NAME --out corpora/ [--preset finance]      a collection from PDF, Word, HTML, text
  local-rag summaries --corpus corpora/NAME.json --out index/NAME --preset P --model-url URL
  local-rag index --corpus corpora/NAME.json --out index/NAME --preset P      (reads the summary cache)
  local-rag serve --preset P --index index/NAME [--model-url URL]             a fixed collection (Legal, Finance)
  local-rag serve --preset general --uploads [--model-url URL]                a private session of uploaded files

Query-time flags (--k, --rerank/--no-rerank, --threshold, --route-min-score, --route-min-margin) override the preset
and are reported by /api/config."""
import argparse
import json
import os
import secrets
import time
from pathlib import Path

from . import corpus, legal, preset as presets
from .index import Index, build
from .ingest import EXTENSIONS, IngestError, detect, parse
from .models import Embedder, Generator, Reranker
from .rag import Rag
from .search import Search
from .summaries import cached_summary
from .verify import MiniCheck


def load_preset(args):
    return presets.load(args.preset).override(
        k=getattr(args, "k", None), rerank=getattr(args, "rerank", None), threshold=getattr(args, "threshold", None),
        route_min_score=getattr(args, "route_min_score", None),
        route_min_margin=getattr(args, "route_min_margin", None))


def summarizer(preset, model_url):
    """The preset's summary function and cache revision. Without a model URL, every summary must be cached."""
    prompt, revision = preset.index["summary_prompt"], preset.index["summary_revision"]

    def missing(doc):
        raise ValueError(f"Missing cached summary for {doc.doc_id}. Supply --model-url.")
    if not model_url:
        return missing, revision
    model = Generator(model_url)
    return (lambda doc: model.summarize(doc, prompt)), revision


def services(index, preset, model_url=None):
    """Search and answer services for a fixed index, with the preset's query settings."""
    q = preset.query
    search = Search(Index(index, Embedder(), q["router"], q["route_min_score"], q["route_min_margin"]),
                    Reranker() if q["rerank"] else None)
    rag = Rag.from_preset(search, Generator(model_url), MiniCheck(), preset) if model_url else None
    return search, rag


def ingest_files(paths, name, out, preset):
    """Parse files with the preset's parser into a collection manifest under out."""
    index = preset.index
    rows = []
    for number, path in enumerate(paths, 1):
        path = Path(path)
        fmt = detect(path.read_bytes()[:16384], path.name)
        result = parse(path, fmt, index["parser"], index["section_patterns"], index["table_rows"])
        layout = {k: result[k] for k in ("regions", "pages", "sections", "page_count", "format", "parser")}
        doc = corpus.Document(f"{name}/{path.stem}", result["title"] or path.stem, name, "", result["text"],
                              layout, result["meta"])
        rows.append(corpus.store(out, doc))
        print(f"ingested {number}/{len(paths)} {path.name}: {result['parser']}, {len(result['text']):,} characters",
              flush=True)
    return corpus.write_manifest(out, name, rows, preset=preset.name)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="local-rag", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prepare = sub.add_parser("legal-corpora", help="the LegalBench-RAG corpus and the CC BY 4.0 demonstration set")
    prepare.add_argument("--official", required=True, type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--cuad", type=Path)
    prepare.add_argument("--contractnli", type=Path)
    ingest = sub.add_parser("ingest", help="a collection from PDF, Word, HTML, text or Markdown files")
    ingest.add_argument("files", nargs="+", type=Path)
    ingest.add_argument("--name", required=True, help="collection name and document ID prefix")
    ingest.add_argument("--out", required=True, type=Path, help="corpus directory")
    ingest.add_argument("--preset", default="general")
    for name in ("summaries", "index"):
        command = sub.add_parser(name)
        command.add_argument("--corpus", required=True, type=Path, help="corpus manifest")
        command.add_argument("--out", required=True, type=Path, help="index directory")
        command.add_argument("--preset", required=True, help="general, legal, finance or a .toml file")
        command.add_argument("--model-url", help="llama.cpp /v1 URL; omit to require a populated summary cache")
        command.add_argument("--cache", type=Path)
    serve = sub.add_parser("serve")
    serve.add_argument("--preset", required=True)
    where = serve.add_mutually_exclusive_group(required=True)
    where.add_argument("--index", help="a fixed index (the Legal and Finance versions)")
    where.add_argument("--uploads", action="store_true", help="a private session of uploaded files")
    serve.add_argument("--model-url")
    serve.add_argument("--k", type=int)
    serve.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    serve.add_argument("--threshold", type=float)
    serve.add_argument("--route-min-score", type=float)
    serve.add_argument("--route-min-margin", type=float)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--public-host")
    serve.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    if args.cmd == "legal-corpora":
        legal.build(args.official, args.out, args.cuad, args.contractnli)
    elif args.cmd == "ingest":
        unknown = [p.name for p in args.files if p.suffix.lower() not in EXTENSIONS]
        if unknown:
            parser.error(f"Unsupported file type: {', '.join(unknown)}")
        try:
            ingest_files(args.files, args.name, args.out, presets.load(args.preset))
        except IngestError as error:
            parser.error(str(error))
    elif args.cmd in {"summaries", "index"}:
        preset = presets.load(args.preset)
        summarize, revision = summarizer(preset, args.model_url)
        cache = args.cache or args.out.with_suffix(".summaries.sqlite")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        manifest = json.loads(args.corpus.read_bytes())
        docs = corpus.load_manifest(args.corpus)
        if args.cmd == "summaries":
            total, start = len(manifest["documents"]), time.monotonic()
            for done, doc in enumerate(docs, 1):
                cached_summary(cache, doc, summarize, revision)
                if done % 25 == 0 or done == total:
                    print(f"summaries {done}/{total} {time.monotonic() - start:.0f}s", flush=True)
        else:
            build(docs, args.out, manifest["corpus"], Embedder(), summarize, revision, cache, preset=preset)
    else:
        import uvicorn
        from .server import LOOPBACK, create_app
        if args.host not in LOOPBACK and not args.public_host:
            parser.error("Binding beyond loopback requires --public-host")
        token = os.environ.get("LOCAL_RAG_TOKEN") or secrets.token_urlsafe(32)
        preset = load_preset(args)
        if args.uploads:
            from .session import Session
            q = preset.query
            model = Generator(args.model_url) if args.model_url else None
            session = Session(preset, Embedder(), Reranker() if q["rerank"] else None, model,
                              MiniCheck() if model else None,
                              summarize=(lambda doc: model.summarize(doc, preset.index["summary_prompt"]))
                              if model else None)
            app = create_app(None, None, token, args.public_host, preset=preset, session=session)
        else:
            search, rag = services(args.index, preset, args.model_url)
            app = create_app(search, rag, token, args.public_host, preset=preset)
        if "LOCAL_RAG_TOKEN" not in os.environ and args.host in LOOPBACK:
            print(f"Local login: http://localhost:{args.port}/?token={token}", flush=True)
        uvicorn.run(app, host=args.host, port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
