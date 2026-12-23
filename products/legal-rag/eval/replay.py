"""Replay traced Legal RAG prompts to another model through an OpenAI-compatible API (the S8 frontier arm).

    uv run python -m eval.replay --traces <runs>/test-base --out <runs>/test-sonnet \\
        --model anthropic/claude-sonnet-5.5 --env-file ../local-coder/.env --budget-usd 10 [--limit N] [--dry-run]

Each question receives exactly the messages the base model received in the traced run (instruction, question and
the same numbered evidence), at temperature 0 when the model accepts a temperature (Claude Sonnet 5.5 does not, so it
runs at its provider default; recorded in config.json), with the same output limit (1,600 tokens) and the same single
retry, with the same correction message, when the answer is invalid. No reasoning is requested; reasoning tokens are
recorded per row. Citations are resolved offline with the trace's alias
map and turned into evidence spans as in eval/run.py. Every claim is kept, since the frozen support threshold is 0;
MiniCheck scores for the unsupported-claim rate are added separately on FarmShare. Retrieval fields (route, ranked
spans, k) are copied from the traced row, so both arms are scored on identical retrieval.

Spending: --dry-run makes no model call and estimates the cost from the public price list. Otherwise the cost
reported by the API is summed, and no call starts once the total plus the largest single cost seen so far would
exceed --budget-usd. Rows are written per question and finished questions are skipped on a rerun. The API key is
read from --env-file (OPENROUTER_API_KEY) and never printed or written.
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from legal_rag.cite import Evidence
from legal_rag.corpus import atomic_write, digest
from .run import evidence_spans

API = "https://openrouter.ai/api/v1"
MAX_TOKENS = 1600  # legal_rag.models.Generator.complete


class BudgetExhausted(Exception):
    pass


class OpenRouter:
    def __init__(self, model, key, budget, temperature=0):
        self.model, self.key, self.budget, self.temperature = model, key, budget, temperature
        self.spent, self.largest, self.lock = 0.0, 0.0, threading.Lock()

    def reserve(self):
        with self.lock:
            if self.spent + max(self.largest, 0.02) > self.budget:
                raise BudgetExhausted(f"stopped at ${self.spent:.4f} of ${self.budget:.2f}")

    def complete(self, messages):
        self.reserve()
        body = dict(model=self.model, messages=messages, max_tokens=MAX_TOKENS, usage=dict(include=True),
                    provider=dict(allow_fallbacks=True, require_parameters=True))
        if self.temperature is not None:
            body["temperature"] = self.temperature
        r = httpx.post(API + "/chat/completions", json=body, timeout=300,
                       headers={"Authorization": f"Bearer {self.key}", "X-Title": "legal-rag-eval"})
        data = r.raise_for_status().json()
        usage = data.get("usage") or {}
        cost = float(usage.get("cost") or 0.0)
        with self.lock:
            self.spent += cost
            self.largest = max(self.largest, cost)
        message = data["choices"][0]["message"]
        return message.get("content") or "", dict(prompt_tokens=usage.get("prompt_tokens", 0),
                                                  completion_tokens=usage.get("completion_tokens", 0), cost=cost,
                                                  reasoning_tokens=(usage.get("completion_tokens_details") or {}).get(
                                                      "reasoning_tokens", 0),
                                                  provider=data.get("provider"), model=data.get("model"))


def evidence_from(trace):
    """The session's Evidence rebuilt from a trace: aliases and presented sentence offsets (texts are not needed,
    because no verifier runs here)."""
    ev = Evidence()
    ev.stable = dict(trace["aliases"])
    ev.alias = {sid: a for a, sid in ev.stable.items()}
    ev.sentences = {sid: dict(doc_id=d, title=None, start=a, end=b, text="") for sid, (d, a, b) in trace["presented"].items()}
    return ev


def replay(row, complete):
    """One question: the same prompt, one retry on an invalid answer, citations resolved offline."""
    started = time.monotonic()
    out = dict(id=row["id"], mode="pipeline-replay", k=row.get("k"), route=row.get("route"),
               ranked_spans=row.get("ranked_spans", []), spans=[], claims=[], citations={}, errors=[], answer="",
               model_calls=0, prompt_tokens=0, output_tokens=0, reasoning_tokens=0, cost_usd=0.0, replies=[], providers=[])
    trace = row.get("trace")
    if not trace or not trace.get("messages") or "aliases" not in trace:
        out["errors"].append("no replayable trace in the source row")
        return out
    ev = evidence_from(trace)
    messages, retries = [dict(m) for m in trace["messages"]], 0
    while True:
        content, usage = complete(messages)
        out["model_calls"] += 1
        out["prompt_tokens"] += usage["prompt_tokens"]
        out["output_tokens"] += usage["completion_tokens"]
        out["reasoning_tokens"] += usage.get("reasoning_tokens") or 0
        out["cost_usd"] += usage.get("cost", 0.0)
        out["replies"].append(content)
        out["providers"].append(usage.get("provider"))
        try:
            answer = ev.resolve(content, lambda claim, premise: 1.0, 0.0)
        except ValueError as exc:
            if retries:
                out["errors"].append(str(exc))
                break
            retries += 1
            messages += [dict(role="assistant", content=content),
                         dict(role="user", content=f"{exc}. Return the corrected JSON answer.")]  # as legal_rag/rag.py
            continue
        claims = [dict(c, score=None) for c in answer["claims"]]  # the verifier runs later, on FarmShare
        out.update(claims=claims, citations=answer["citations"])
        # The S8 replay arm is compared with runs that skipped over-long sentences, so it keeps that rule.
        out["spans"] = evidence_spans([(sid, answer["citations"][sid]) for c in claims for sid in c["sids"]],
                                      truncate=False)
        break
    out["retries"] = retries
    out["seconds"] = time.monotonic() - started
    return out


def load_key(env_file):
    for line in Path(env_file).read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "OPENROUTER_API_KEY" and value.strip():
            return value.strip().strip('"').strip("'")
    raise SystemExit(f"OPENROUTER_API_KEY not found in {env_file}")


def model_info(model):
    data = httpx.get(API + "/models", timeout=30).raise_for_status().json()["data"]
    return next(m for m in data if m["id"] == model)


def price(model):
    p = model_info(model)["pricing"]
    return float(p["prompt"]), float(p["completion"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", required=True, type=Path, help="traced pipeline run (eval/run.py --trace)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--env-file", type=Path)
    p.add_argument("--budget-usd", type=float)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    source = json.loads((args.traces / "config.json").read_bytes())
    if source["mode"] != "pipeline" or not source.get("trace") or source.get("hinted"):
        p.error("--traces must be an unhinted pipeline run made with --trace")
    rows = sorted((json.loads(f.read_bytes()) for f in args.traces.glob("*/*.json")), key=lambda r: r["id"])
    rows = rows[:args.limit] if args.limit else rows
    if args.dry_run:
        pin, pout = price(args.model)
        chars = sum(sum(len(m["content"]) for m in r["trace"]["messages"]) for r in rows if r.get("trace"))
        est = chars / 3.5 * pin + len(rows) * 300 * pout  # ~3.5 characters per token; 300 output tokens is generous
        print(json.dumps(dict(questions=len(rows), replayable=sum(bool(r.get("trace")) for r in rows),
                              prompt_characters=chars, estimated_usd=round(est, 2))))
        return
    if not args.env_file or args.budget_usd is None:
        p.error("A real run needs --env-file and --budget-usd")
    temperature = 0 if "temperature" in model_info(args.model).get("supported_parameters", []) else None
    config = dict(mode="pipeline-replay", model=args.model, temperature=temperature, max_tokens=MAX_TOKENS,
                  source_config=source, source_config_digest=digest((args.traces / "config.json").read_bytes()))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        p.error("Output directory belongs to a different replay configuration")
    atomic_write(path, json.dumps(config, indent=2).encode())
    client = OpenRouter(args.model, load_key(args.env_file), args.budget_usd, temperature)
    todo = [r for r in rows if not (args.out / (r["id"] + ".json")).exists()]

    def one(row):
        try:
            out = replay(row, client.complete)
        except BudgetExhausted:
            raise
        except Exception as exc:  # network or API errors: no row, so a rerun retries the question
            print(f"{row['id']}: {type(exc).__name__}", flush=True)
            return
        target = args.out / (row["id"] + ".json")
        target.parent.mkdir(exist_ok=True)
        atomic_write(target, json.dumps(out, ensure_ascii=False, allow_nan=False).encode())

    stopped = None
    with ThreadPoolExecutor(args.workers) as pool:
        for future in [pool.submit(one, r) for r in todo]:
            try:
                future.result()
            except BudgetExhausted as exc:
                stopped = str(exc)
    done = sum(1 for _ in args.out.glob("*/*.json"))
    print(json.dumps(dict(questions=len(rows), written=done, spent_usd=round(client.spent, 4), stopped=stopped)))


if __name__ == "__main__":
    main()
