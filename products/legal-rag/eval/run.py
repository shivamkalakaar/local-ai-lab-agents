"""Generate predictions using query-only inputs. Example commands are in README.md."""
import argparse
import fcntl
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

from legal_rag.cli import route_flags, services
from legal_rag.corpus import atomic_write, digest, load_manifest
from legal_rag.index import Index
from .bm25 import BM25Index
from .split import nfc, read_rows

BUDGET = 2048


class Baseline:
    """The historical S3 baseline uses four 512-character windows and filenames."""
    def __init__(self, texts):
        self.texts = texts
        self.spans, passages = [], []
        for doc, text in sorted(texts.items()):
            for a in range(0, len(text), 512):
                b = min(a + 512, len(text))
                self.spans.append([doc, a, b])
                passages.append(doc + "\n" + text[a:b])
        self.index = BM25Index(passages)

    def predict(self, query):
        return [self.spans[i] for i, _ in self.index.search(query, 4)]


def evidence_spans(citations, truncate=True):
    """Select whole sentences within budget; coalesce adjacent selections in answer order. A sentence that does not
    fit in the remaining budget is cut to fit, as the S3 harness quotes were (eval/s3_quotes.apply_budget), and the
    selection ends there. truncate=False skips such a sentence instead and goes on: the rule of every run scored
    before 2026-12-23 (S8, S9, S10), kept so that those results reproduce."""
    kept, seen, used = [], set(), 0
    for sid, c in citations:
        if sid in seen:
            continue
        doc, a, b = c["doc_id"], c["start"], c["end"]
        # Gaps between sentences belong to the source and consume budget as well.
        merge = (kept and last_sid.rsplit(".", 1)[0] == sid.rsplit(".", 1)[0]
                 and int(last_sid.rsplit(".", 1)[1]) + 1 == int(sid.rsplit(".", 1)[1]) and doc == kept[-1][0])
        cost = b - (kept[-1][2] if merge else a)
        if cost + used > BUDGET:
            if not truncate:
                continue
            room = BUDGET - used
            if merge:
                kept[-1][2] += room
            elif room > 0:
                kept.append([doc, a, a + room])
            break
        if merge:
            kept[-1][2] = b
        else:
            kept.append([doc, a, b])
        seen.add(sid)
        last_sid = sid
        used += cost
    return kept


def gold_hint(case):
    """Stable sentence IDs among those presented that overlap a gold span of `case` (training gold only)."""
    spans = [(nfc(s["file_path"]), *s["span"]) for s in case["snippets"]]
    return lambda sentences: {sid for sid, c in sentences.items()
                              if any(nfc(c["doc_id"]) == d and c["start"] < b and c["end"] > a for d, a, b in spans)}


def prediction(query, mode, k, search=None, rag=None, baseline=None, hint=None):
    started = time.monotonic()
    row = dict(mode=mode, spans=[], answer="", claims=[], citations={}, route=None, ranked_spans=[],
               model_calls=0, prompt_tokens=0, output_tokens=0, errors=[], k=k)
    if mode == "bm25":
        row["spans"] = row["ranked_spans"] = baseline.predict(query)
        raw = baseline.texts.__getitem__
    else:
        raw = search.index.text
        row["route"] = search.index.router.route(query)
        if mode == "search":
            result = search.search(query, k)
            row["route"] = result["route"]
            for p in result["results"]:
                row["ranked_spans"].append([p["doc_id"], p["start"], p["end"]])
                for s in p["sentences"]:
                    row["citations"][s["sid"]] = dict(doc_id=p["doc_id"], title=p["title"], start=s["start"],
                            end=s["end"], text=p["text"][s["start"]-p["start"]:s["end"]-p["start"]])
            selected = row["citations"].items()
        else:
            for event in rag.events(query, mode, hint):
                if event["type"] == "error":
                    row["errors"].append(event["message"])
                elif event["type"] == "trace":
                    row["trace"] = {key: event[key] for key in ("messages", "reply", "retries", "presented", "aliases",
                                                                 "hinted")}
                elif event["type"] == "answer":
                    row.update(claims=event["claims"], citations=event["citations"])
                elif event["type"] == "done":
                    row.update({key: event[key] for key in ("model_calls", "prompt_tokens", "output_tokens")})
            selected = [(sid, row["citations"][sid]) for c in row["claims"] if c["supported"] for sid in c["sids"]]
        row["spans"] = evidence_spans(selected)
    row["answer"] = "\n\n".join(f"FILE: {d}\nQUOTE: {raw(d)[a:b]}" for d, a, b in row["spans"])
    row["seconds"] = time.monotonic() - started
    return row


@contextmanager
def locked(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def shard_arg(value):
    match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", value)
    if not match or int(match[1]) > int(match[2]):
        raise argparse.ArgumentTypeError("Use a one-based shard I/N")
    return tuple(map(int, match.groups()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=Path)
    group.add_argument("--corpus", type=Path, help="manifest, for the BM25 baseline")
    p.add_argument("--documents", type=Path, help="fixed corpus membership, for the historical mini BM25 run")
    p.add_argument("--mode", required=True, choices=["bm25", "search", "pipeline", "agent"])
    p.add_argument("--model-url")
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--shard", type=shard_arg, default=(1, 1))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--gpus", type=int, default=0, help="allocated GPUs exclusively running this sequential runner")
    p.add_argument("--trace", action="store_true", help="store the exact prompt and reply (post-training data)")
    p.add_argument("--thinking", action="store_true", help="S10 arm A3: Gemma reasoning on (answer modes)")
    p.add_argument("--max-tokens", type=int, default=1600, help="output limit per model call (raise with --thinking)")
    p.add_argument("--variant", help="label of the served model when it is not the base Q8_0 file (e.g. a looped GGUF)")
    p.add_argument("--hint-gold", type=Path, help="<splits>/gold/train.jsonl only: add the gold sentence IDs to the "
                   "prompt (STaR rationalization for post-training data)")
    route_flags(p)
    args = p.parse_args()
    if args.mode in ("pipeline", "agent") and not args.model_url:
        p.error("Answer modes require --model-url")
    if args.mode != "bm25" and (not args.index or args.documents):
        p.error("Learned retrieval requires an index and searches its complete corpus")
    if not 1 <= args.k <= 100 or args.gpus < 0 or not 16 <= args.max_tokens <= 16384:
        p.error("Invalid k, GPU count or output limit")
    hints = {}
    if args.hint_gold:
        if args.hint_gold.name != "train.jsonl" or args.hint_gold.parent.name != "gold" or args.mode != "pipeline":
            p.error("--hint-gold accepts <splits>/gold/train.jsonl in pipeline mode only")
        hints = {case["id"]: gold_hint(case) for case in read_rows(args.hint_gold)}
    cases = read_rows(args.questions)
    if hints and set(r["id"] for r in cases) - set(hints):
        p.error("Every hinted question needs a training gold row")
    ids = [r["id"] for r in cases]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[a-zA-Z0-9_]+/[a-zA-Z0-9_]+", q) for q in ids):
        p.error("Question IDs must be unique source/id pairs")
    if any(set(case) != {"id", "query"} for case in cases):
        p.error("Runner expects a query-only file")
    config = dict(mode=args.mode, k=4 if args.mode == "bm25" else args.k, rerank=args.rerank, threshold=args.threshold,
                  questions=digest(args.questions.read_bytes()), documents=digest(args.documents.read_bytes()) if args.documents else None,
                  index=digest((args.corpus or args.index / "manifest.json").read_bytes()), gpus=args.gpus)
    if args.trace or hints:  # older run directories keep their configuration unchanged
        config.update(trace=args.trace, hinted=bool(hints))
    if args.mode not in {"bm25", "search"}:  # runs before 2026-12-23 skipped over-long sentences (no field)
        config.update(evidence="truncate")
    if args.mode != "bm25":  # the BM25 baseline does not route
        config.update(route_min_score=args.route_min_score, route_min_margin=args.route_min_margin)
    if args.thinking or args.max_tokens != 1600 or args.variant:  # recorded only when set, as for trace
        config.update(thinking=args.thinking, max_tokens=args.max_tokens, variant=args.variant)
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out / ".config.lock"):
        path = args.out / "config.json"
        if path.exists() and json.loads(path.read_bytes()) != config:
            p.error("Output directory belongs to a different run configuration")
        atomic_write(path, json.dumps(config, indent=2).encode())
    search = rag = baseline = None
    if args.mode == "bm25":
        if args.corpus:
            texts = {d.doc_id: d.text for d in load_manifest(args.corpus)}
        else:
            idx = Index(args.index)
            texts = {d: idx.text(d) for d in idx.meta}
        if args.documents:
            texts = {d: texts[d] for d in json.loads(args.documents.read_bytes())}
        baseline = Baseline(texts)
    else:
        search, rag = services(args.index, args.model_url if args.mode != "search" else None,
                               args.rerank, args.threshold, args.k, args.route_min_score, args.route_min_margin,
                               args.thinking, args.max_tokens)
        if rag:
            rag.trace = args.trace
    i, n = args.shard
    for case in cases[i - 1::n]:
        path = args.out / (case["id"] + ".json")
        path.parent.mkdir(exist_ok=True)
        with locked(path.with_suffix(".lock")):
            if path.exists():
                if not args.resume:
                    raise FileExistsError(f"{path} exists; use --resume")
                if not args.retry_errors or not json.loads(path.read_bytes())["errors"]:
                    continue
            started = time.monotonic()
            try:
                row = prediction(case["query"], args.mode, config["k"], search, rag, baseline, hints.get(case["id"]))
            except Exception as exc:
                row = dict(errors=[str(exc)], spans=[], claims=[], citations={}, ranked_spans=[], answer="",
                           route=None, mode=args.mode, k=config["k"], model_calls=0, prompt_tokens=0, output_tokens=0)
            row.update(id=case["id"], seconds=time.monotonic()-started)
            row["gpu_seconds"] = row["seconds"] * args.gpus
            atomic_write(path, json.dumps(row, ensure_ascii=False, allow_nan=False).encode())


if __name__ == "__main__":
    main()
