"""Build the S8 supervised fine-tuning set from traced pipeline runs on the training split (no model calls).

    uv run python -m eval.sft_build --gold <splits>/gold/train.jsonl --plain <runs>/train-plain \\
        --hinted <runs>/train-hinted --out <data>/sft/train.jsonl

Gold sentences are the presented sentences that overlap a gold span. Selection rules (fixed in the S8 v2 plan before
any generation):
  plain answer   kept if gold sentences were presented and its cited sentences reach precision >= 0.5 and
                 recall >= 0.5 against them, or if none were presented and it cites nothing;
  hinted answer  (STaR rationalization) used for the remaining questions, kept only if it cites exactly the gold
                 sentences; the stored prompt is the one without the hint.
Answers with a retry or an error are not used. Replies are stored as canonical JSON.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from legal_rag.cite import parse_answer
from legal_rag.corpus import atomic_write
from .split import nfc, read_rows

THRESHOLD = 0.5


def load(run):
    rows = {}
    for path in Path(run).glob("*/*.json"):
        row = json.loads(path.read_bytes())
        rows[row["id"]] = row
    return rows


def gold_sentences(case, presented):
    spans = [(nfc(s["file_path"]), *s["span"]) for s in case["snippets"]]
    return {sid for sid, (doc, a, b) in presented.items() if any(nfc(doc) == d and a < y and b > x for d, x, y in spans)}


def usable(row):
    trace = row.get("trace")
    return bool(trace) and not row.get("errors") and not trace["retries"]


def cited(row):
    return {sid for c in row.get("claims", []) for sid in c["sids"]}


def example(row, source):
    trace = row["trace"]
    reply = json.dumps(parse_answer(trace["reply"]), ensure_ascii=False)
    return dict(id=row["id"], source=source, messages=[*trace["messages"], dict(role="assistant", content=reply)])


def select(case, plain, hinted):
    """(example or None, reason)."""
    if plain and usable(plain):
        gold, got = gold_sentences(case, plain["trace"]["presented"]), cited(plain)
        if not gold and not got:
            return example(plain, "plain"), "plain-empty"
        if gold and got and len(got & gold) / len(got) >= THRESHOLD and len(got & gold) / len(gold) >= THRESHOLD:
            return example(plain, "plain"), "plain"
    if hinted and usable(hinted) and hinted["trace"]["hinted"]:
        gold = gold_sentences(case, hinted["trace"]["presented"])
        if gold and cited(hinted) == gold:
            return example(hinted, "hinted"), "hinted"
    return None, "dropped"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--plain", required=True, type=Path)
    p.add_argument("--hinted", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.gold.name != "train.jsonl" or args.gold.parent.name != "gold":
        p.error("The fine-tuning set is built from <splits>/gold/train.jsonl only")
    plain, hinted = load(args.plain), load(args.hinted) if args.hinted else {}
    kept, reasons = [], Counter()
    for case in read_rows(args.gold):
        ex, reason = select(case, plain.get(case["id"]), hinted.get(case["id"]))
        reasons[reason] += 1
        if ex:
            kept.append(ex)
    atomic_write(args.out, "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept).encode())
    print(json.dumps(dict(questions=sum(reasons.values()), kept=len(kept), **reasons)))


if __name__ == "__main__":
    main()
