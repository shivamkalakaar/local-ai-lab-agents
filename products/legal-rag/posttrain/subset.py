"""Fixed random subset of a query-only split, stratified by source (proportional, largest remainders), for S10.

    python -m posttrain.subset --questions dev.jsonl --n 400 --seed 0 --out dev400-s10.jsonl
"""
import argparse
import json
import random
from collections import defaultdict


def subset(rows, n, seed):
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["id"].split("/")[0]].append(row)
    if not 0 < n <= len(rows):
        raise ValueError("Subset size must be between 1 and the split size")
    quota = {s: n * len(r) / len(rows) for s, r in by_source.items()}
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: (take[s] - quota[s], s))[: n - sum(take.values())]:
        take[s] += 1
    rng = random.Random(seed)
    chosen = set()
    for s in sorted(by_source):
        chosen.update(r["id"] for r in rng.sample(by_source[s], take[s]))
    return [r for r in rows if r["id"] in chosen]  # original order


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in open(args.questions) if line.strip()]
    if any(set(r) != {"id", "query"} for r in rows):
        raise SystemExit("Expected a query-only file")
    out = subset(rows, args.n, args.seed)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(len(out), "questions ->", args.out)


if __name__ == "__main__":
    main()
