"""Tokenize the S8 fine-tuning set exactly as the serving llama-server renders it (no generation).

    python -m posttrain.tokenize_sft --sft <data>/sft/train.jsonl --server http://127.0.0.1:PORT --out <dir> \\
        [--limit N] [--longest K] [--check 10] [--max-length 16384] [--val 100]

Each example holds the traced prompt (system and user messages) and Gemma's own reply. The prompt is rendered by the
serving llama-server (/apply-template, which applies the server's --jinja template and enable_thinking false) and
tokenized by the same server (/tokenize), so training sees the tokens that serving sees. Labels are -100 on the prompt;
the reply tokens and the end-of-turn token carry the loss. --check N sends N chat requests with max_tokens 1 and
asserts that the server's own prompt_tokens equals our prompt length, which also fixes the BOS handling.
"""
import argparse
import json
import random
import urllib.request
from pathlib import Path


def post(server, path, body):
    req = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


class Renderer:
    def __init__(self, server):
        self.server = server
        self.end = self.tokens("<turn|>", special=True)
        assert len(self.end) == 1, f"<turn|> is not one token: {self.end}"
        self.bos = self.tokens("", add_special=True)
        self.add_special = None  # fixed by the first prompt_tokens check

    def tokens(self, text, special=False, add_special=False):
        return post(self.server, "/tokenize", dict(content=text, add_special=add_special, parse_special=special))["tokens"]

    def prompt(self, messages):
        text = post(self.server, "/apply-template", dict(messages=messages))["prompt"]
        if self.add_special is None:
            return text
        return self.tokens(text, special=True, add_special=self.add_special)

    def served_prompt_tokens(self, messages):
        out = post(self.server, "/v1/chat/completions", dict(messages=messages, max_tokens=1, temperature=0,
                                                             chat_template_kwargs={"enable_thinking": False}))
        return out["usage"]["prompt_tokens"]

    def calibrate(self, messages):
        text, served = self.prompt(messages), self.served_prompt_tokens(messages)
        options = {flag: self.tokens(text, special=True, add_special=flag) for flag in (False, True)}
        match = [flag for flag, toks in options.items() if len(toks) == served]
        assert len(match) == 1, f"neither BOS setting matches the served prompt ({served}): " \
                                f"{ {f: len(t) for f, t in options.items()} }"
        self.add_special = match[0]
        toks = options[self.add_special]
        assert toks.count(self.bos[0]) == 1 if self.bos else True, "the prompt must hold exactly one BOS token"
        return toks

    def example(self, row):
        *prompt_msgs, reply = row["messages"]
        assert reply["role"] == "assistant" and [m["role"] for m in prompt_msgs] == ["system", "user"]
        p = self.prompt(prompt_msgs)
        c = self.tokens(reply["content"]) + self.end
        return dict(id=row["id"], source=row["source"], input_ids=p + c, labels=[-100] * len(p) + c,
                    prompt_tokens=len(p), reply_tokens=len(c))


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sft", required=True, type=Path)
    p.add_argument("--server", required=True, help="llama-server base URL, e.g. http://127.0.0.1:20001")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, help="first N examples only (feasibility test)")
    p.add_argument("--longest", type=int, default=0, help="also include the K longest prompts (feasibility test)")
    p.add_argument("--check", type=int, default=10)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--val", type=int, default=100, help="examples held out for validation loss (monitoring only)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    from datasets import Dataset, DatasetDict

    rows = [json.loads(line) for line in args.sft.read_text().splitlines() if line.strip()]
    if args.limit:
        longest = sorted(rows, key=lambda r: -sum(len(m["content"]) for m in r["messages"]))[:args.longest]
        rows = rows[:args.limit] + [r for r in longest if r not in rows[:args.limit]]
    render = Renderer(args.server)
    first = render.calibrate(rows[0]["messages"][:-1])
    checked = 1
    examples, too_long = [], []
    for i, row in enumerate(rows):
        ex = render.example(row)
        if i == 0:
            assert ex["input_ids"][:ex["prompt_tokens"]] == first
        elif checked < args.check:
            served = render.served_prompt_tokens(row["messages"][:-1])
            assert served == ex["prompt_tokens"], f"{row['id']}: served {served}, ours {ex['prompt_tokens']}"
            checked += 1
        (too_long if len(ex["input_ids"]) > args.max_length else examples).append(ex)
    rng = random.Random(args.seed)
    ids = sorted(e["id"] for e in examples)
    val = set(rng.sample(ids, min(args.val, len(ids) // 10))) if args.val else set()
    split = {"train": [e for e in examples if e["id"] not in val], "val": [e for e in examples if e["id"] in val]}
    DatasetDict({k: Dataset.from_list(v) for k, v in split.items() if v}).save_to_disk(str(args.out))  # no empty splits
    lengths = [len(e["input_ids"]) for e in examples]
    stats = dict(examples=len(rows), kept=len(examples), too_long=[e["id"] for e in too_long],
                 train=len(split["train"]), val=len(split["val"]), add_special=render.add_special,
                 prompt_tokens_checked=checked, end_token=render.end[0],
                 tokens_total=sum(lengths), label_tokens=sum(e["reply_tokens"] for e in examples),
                 length_p50=pct(lengths, .5), length_p90=pct(lengths, .9), length_max=max(lengths, default=0),
                 by_source={s: sum(e["source"] == s for e in examples) for s in ("plain", "hinted")})
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "too_long"} | {"too_long": len(too_long)}))


if __name__ == "__main__":
    main()
