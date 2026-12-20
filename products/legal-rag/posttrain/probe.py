"""Greedy replies from a running llama-server for a few traced prompts, and an exact comparison of two such files.

    python -m posttrain.probe --sft <sft.jsonl> --server http://127.0.0.1:PORT --n 3 --out base.json
    python -m posttrain.probe --compare base.json step0.json

Used as a control in the feasibility test: the untrained adapter (LoRA B = 0) served on the base weights must give
exactly the base model's replies.
"""
import argparse
import json
from pathlib import Path

from .tokenize_sft import post


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sft", type=Path)
    p.add_argument("--server")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--out", type=Path)
    p.add_argument("--compare", type=Path, nargs=2)
    args = p.parse_args()
    if args.compare:
        a, b = (json.loads(f.read_text()) for f in args.compare)
        same = [x["reply"] == y["reply"] for x, y in zip(a, b)]
        print(json.dumps(dict(compared=len(same), identical=sum(same))))
        raise SystemExit(0 if same and all(same) else 1)
    rows = [json.loads(line) for line in args.sft.read_text().splitlines() if line.strip()][:args.n]
    out = []
    for row in rows:
        r = post(args.server, "/v1/chat/completions", dict(messages=row["messages"][:-1], temperature=0, max_tokens=600,
                                                           chat_template_kwargs={"enable_thinking": False}))
        out.append(dict(id=row["id"], reply=r["choices"][0]["message"]["content"], usage=r["usage"]))
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps([dict(id=o["id"], chars=len(o["reply"])) for o in out]))


if __name__ == "__main__":
    main()
