"""S8 serving-cost analysis (added after the test results; not one of the pre-registered hypotheses): how many test
questions one L40S answers per second when the llama.cpp server handles several requests at once.

    python -m posttrain.throughput --traces <runs>/test-ft-ft-v1 --url http://127.0.0.1:<port>/v1 \\
        --concurrency 4 --every 4 --out <runs>/throughput-ft-c4

The traced prompts of a finished pipeline run are sent again, unchanged, to a running server with the generator's
own request settings (legal_rag.models.Generator: temperature 0, 1,600 output tokens, thinking off), `--concurrency`
at a time. Answers are resolved and retried exactly as in eval/replay.py, so the rows can be scored like any other
run (on the Mac, where the test gold is). The summary records the wall-clock time of the whole batch; one GPU over
that time, divided by the number of questions, is the generator's GPU time per question at that concurrency.
`same_first_reply` counts questions whose first reply equals the traced run's reply, a check that batching did not
change the answers.
`--every N` keeps every N-th question in id order, a fixed subset spread over all four sources.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.replay import replay
from legal_rag.corpus import atomic_write
from legal_rag.models import Generator


def client(url):
    generator = Generator(url)

    def complete(messages):
        message, usage = generator.complete(messages)
        return message.get("content") or "", dict(prompt_tokens=usage.get("prompt_tokens", 0),
                                                  completion_tokens=usage.get("completion_tokens", 0))
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", required=True, type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--concurrency", required=True, type=int)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    source = json.loads((args.traces / "config.json").read_bytes())
    if source["mode"] != "pipeline" or not source.get("trace"):
        p.error("--traces must be a pipeline run made with --trace")
    rows = sorted((json.loads(f.read_bytes()) for f in args.traces.glob("*/*.json")), key=lambda r: r["id"])
    rows = rows[::args.every]
    if args.out.exists():
        p.error(f"{args.out} exists; each measurement gets a new folder")
    complete = client(args.url)
    results = {}

    def one(row):
        started = time.monotonic()
        out = replay(row, complete)
        out["seconds"] = time.monotonic() - started
        reply = (row.get("trace") or {}).get("reply")
        out["same_first_reply"] = bool(out["replies"]) and reply is not None and out["replies"][0] == reply
        results[row["id"]] = out

    started = time.monotonic()
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(one, rows))
    wall = time.monotonic() - started
    for qid, out in results.items():
        target = args.out / (qid + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(target, json.dumps(out, ensure_ascii=False, allow_nan=False).encode())
    summary = dict(concurrency=args.concurrency, questions=len(rows), every=args.every, wall_seconds=wall,
                   gpu_seconds_per_question=wall / len(rows), questions_per_second=len(rows) / wall,
                   output_tokens=sum(r["output_tokens"] for r in results.values()),
                   prompt_tokens=sum(r["prompt_tokens"] for r in results.values()),
                   model_calls=sum(r["model_calls"] for r in results.values()),
                   errors=sum(bool(r["errors"]) for r in results.values()),
                   same_first_reply=sum(r["same_first_reply"] for r in results.values()),
                   source=str(args.traces.name), source_config=source)
    atomic_write(args.out / "config.json", json.dumps(dict(mode="pipeline-replay", k=source.get("k"), **summary),
                                                      indent=2).encode())
    print(json.dumps({k: v for k, v in summary.items() if k != "source_config"}))


if __name__ == "__main__":
    main()
