import argparse
import json
import os
import secrets
import time
from pathlib import Path

from . import corpus
from .index import Index, build
from .models import Embedder, Generator, Reranker, SUMMARY_REVISION
from .rag import Rag
from .route import MIN_MARGIN, MIN_SCORE
from .search import Search
from .summaries import cached_summary
from .verify import MiniCheck


def services(index, url, rerank, threshold, k=10, route_min_score=MIN_SCORE, route_min_margin=MIN_MARGIN,
             thinking=False, max_tokens=1600):
    search = Search(Index(index, Embedder(), route_min_score, route_min_margin), Reranker() if rerank else None)
    return search, Rag(search, Generator(url, thinking, max_tokens), MiniCheck(), threshold, k) if url else None


def route_flags(parser):
    parser.add_argument("--route-min-score", type=float, default=MIN_SCORE,
                        help="smallest routing score that restricts search to one document (select on dev)")
    parser.add_argument("--route-min-margin", type=float, default=MIN_MARGIN,
                        help="smallest lead of the best document over the runner-up (select on dev)")


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    prepare = sub.add_parser("corpora")
    prepare.add_argument("--official", required=True, type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--cuad", type=Path)
    prepare.add_argument("--contractnli", type=Path)
    for name in ("summaries", "index"):
        command = sub.add_parser(name)
        command.add_argument("--corpus", required=True, type=Path, help="corpus manifest")
        command.add_argument("--out", required=True, type=Path, help="index directory")
        command.add_argument("--model-url", help="llama.cpp /v1 URL; omit to require a populated summary cache")
        command.add_argument("--cache", type=Path)
    serve = sub.add_parser("serve")
    serve.add_argument("--index", required=True)
    serve.add_argument("--model-url")
    serve.add_argument("--rerank", action="store_true")
    serve.add_argument("--threshold", type=float, default=.5)
    serve.add_argument("--k", type=int, default=10, help="passages retrieved for each answer")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--public-host")
    serve.add_argument("--port", type=int, default=8080)
    route_flags(serve)
    args = parser.parse_args(argv)
    if args.cmd == "corpora":
        evaluation = corpus.build_manifest("eval-714", corpus.eval_docs(args.official), args.out,
                    [dict(url=corpus.RELEASE, sha256=corpus.SHA["official"])])
        overlap = {}
        for row in evaluation["documents"]:
            overlap.setdefault(row["sha256"], []).append(row["doc_id"])
        demo = corpus.demo_docs(args.cuad or args.out / "CUAD_v1.zip", args.contractnli or args.out / "contract-nli.zip")
        corpus.build_manifest("demo-cc", demo, args.out, [dict(url=url, sha256=corpus.SHA[key])
                    for key, url in (("cuad", corpus.CUAD), ("contractnli", corpus.NLI))], overlap)
    elif args.cmd in {"summaries", "index"}:
        def missing(doc):
            raise ValueError(f"Missing cached summary for {doc.doc_id}. Supply --model-url.")
        summarize = Generator(args.model_url).summarize if args.model_url else missing
        cache = args.cache or args.out.with_suffix(".summaries.sqlite")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        manifest = json.loads(args.corpus.read_bytes())
        docs = corpus.load_manifest(args.corpus)
        if args.cmd == "summaries":
            total, start = len(manifest["documents"]), time.monotonic()
            for done, doc in enumerate(docs, 1):
                cached_summary(cache, doc, summarize, SUMMARY_REVISION)
                if done % 25 == 0 or done == total:
                    print(f"summaries {done}/{total} {time.monotonic() - start:.0f}s", flush=True)
        else:
            build(docs, args.out, manifest["corpus"], Embedder(), summarize, SUMMARY_REVISION, cache)
    else:
        import uvicorn
        from .server import LOOPBACK, create_app
        if args.host not in LOOPBACK and not args.public_host:
            parser.error("Binding beyond loopback requires --public-host")
        token = os.environ.get("LEGAL_RAG_TOKEN") or secrets.token_urlsafe(32)
        search, rag = services(args.index, args.model_url, args.rerank, args.threshold, k=args.k,
                               route_min_score=args.route_min_score, route_min_margin=args.route_min_margin)
        app = create_app(search, rag, token, args.public_host)
        if "LEGAL_RAG_TOKEN" not in os.environ and args.host in LOOPBACK:
            print(f"Local login: http://localhost:{args.port}/?token={token}", flush=True)
        uvicorn.run(app, host=args.host, port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
