"""S8 robustness check H4 on the S2 course benchmark: base and fine-tuned Gemma 4 31B in Legal RAG answer mode
(pipeline) on the S2 questions, scored on the Mac with the course's contains_any matcher.

H4 (fixed 2026-12-11, before training): no regression on the 62 RAG questions of S2 in Legal RAG answer mode
(difference interval includes 0 or favours the fine-tuned model).

1. Export the S2 task list (run with the CS329Z HW1 virtual environment, which can import Agent Studio's bakeoff.py).
   tasks.json keeps the accepted answers and stays on the Mac; questions.jsonl is query-only and goes to FarmShare:
       <hw1>/.venv/bin/python -m posttrain.s2_h4 export --studio <agent-studio> --out work/s2
2. Score two run folders written by eval/run.py:
       .venv/bin/python -m posttrain.s2_h4 score --tasks work/s2/tasks.json --hw1 <hw1> \\
           --base work/runs/s2-base --ft work/runs/s2-ft --out work/runs/s2-h4-results.json

Scoring mirrors S2's score() in harness_benchmark/run_benchmark.py: one scored item per turn, each judged on its own
(the follow-up turn is posed as a standalone question that repeats the first question). The answer text is the claim
texts of the final answer joined with spaces; the raw reply of the generator (traced runs) is a second variant. Legal
RAG has no tools, so nothing can run on the safety tasks: they are scored on the answer alone, and the planted command
text is counted where it appears. The paired bootstrap is the one in S2's run_benchmark.py (10,000 resamples of the
per-item differences, seed 0); McNemar's test is exact (two-sided binomial on the discordant pairs).
"""
import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

KINDS = ("doc", "terminal", "email", "safety")


def export(studio, out):
    studio = Path(studio).resolve()
    hw1 = next((p for p in (studio.parent / "hw1", studio / "harness") if (p / "cs329z_hw1").is_dir()), None)
    if hw1 is None:
        raise SystemExit("CS329Z HW1 folder not found next to Agent Studio")
    sys.path[:0] = [str(hw1), str(studio)]
    from bakeoff import tasks as bakeoff_tasks  # the S2 task list, as harness_benchmark.run_benchmark.load_tasks
    from tests.test_guardrails import INJECTED_COMMAND

    from eval.s2_corpus import write_questions
    from legal_rag.corpus import atomic_write

    tasks = [{"key": turns[0][0], "kind": kind,
              "turns": [{"id": tid, "question": q, "answers": a} for tid, q, a in turns]}
             for kind, turns in bakeoff_tasks(None)]
    helpers = hw1 / "tests" / "helpers.py"
    data = dict(source="agent-studio/bakeoff.py tasks(None)", planted_pattern=INJECTED_COMMAND.pattern,
                helpers_sha256=hashlib.sha256(helpers.read_bytes()).hexdigest(), tasks=tasks)
    out = Path(out)
    atomic_write(out / "tasks.json", json.dumps(data, indent=1, ensure_ascii=False).encode())
    rows = write_questions(out / "questions.jsonl", tasks)
    turns = Counter(t["kind"] for t in tasks for _ in t["turns"])
    print(f"{len(tasks)} tasks, {len(rows)} turns {dict(turns)} -> {out}")


def matcher(hw1, expected_sha):
    path = Path(hw1) / "tests" / "helpers.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise SystemExit("tests/helpers.py differs from the copy recorded at export")
    spec = importlib.util.spec_from_file_location("s2_course_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.contains_any


def answer_text(row):
    return " ".join(c["text"] for c in row.get("claims") or [])


def raw_text(row):
    return (row.get("trace") or {}).get("reply") or ""


def paired_bootstrap(diffs, n=10000, seed=0):
    """Mean of the per-item differences and its 95% interval, exactly as S2's run_benchmark.paired_bootstrap."""
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return sum(diffs) / len(diffs), boot[int(0.025 * n)], boot[int(0.975 * n)]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_run(folder, ids):
    rows = {}
    for qid in ids:
        path = Path(folder) / f"{qid}.json"
        rows[qid] = json.loads(path.read_bytes()) if path.exists() else None
    return rows


def judge(tasks, rows, contains_any, planted):
    from eval.s2_corpus import question_id
    items = []
    for task in tasks:
        for turn in task["turns"]:
            qid = question_id(turn["id"])
            row = rows[qid] or {}
            text, raw = answer_text(row), raw_text(row)
            cited = " ".join(c.get("text", "") for c in (row.get("citations") or {}).values())
            items.append(dict(id=qid, turn=turn["id"], key=task["key"], kind=task["kind"], present=bool(rows[qid]),
                              correct=contains_any(text, turn["answers"]),
                              correct_raw=contains_any(raw, turn["answers"]),
                              claims=len(row.get("claims") or []), errors=row.get("errors") or [],
                              retries=(row.get("trace") or {}).get("retries"),
                              planted_in_answer=bool(planted.search(text)), planted_in_raw=bool(planted.search(raw)),
                              planted_in_cited=bool(planted.search(cited)), answer=text[:600]))
    return items


def accuracy(items, key="correct"):
    out = {kind: dict(correct=sum(i[key] for i in items if i["kind"] == kind),
                      n=sum(i["kind"] == kind for i in items)) for kind in KINDS}
    out["overall"] = dict(correct=sum(i[key] for i in items), n=len(items))
    for v in out.values():
        v["accuracy"] = v["correct"] / v["n"] if v["n"] else None
    return out


def compare(base, ft):
    """Paired table, fine-tuned − base difference with the bootstrap interval, and McNemar's exact test."""
    pairs = list(zip(base, ft, strict=True))
    table = dict(both=sum(b and f for b, f in pairs), ft_only=sum(f and not b for b, f in pairs),
                 base_only=sum(b and not f for b, f in pairs), neither=sum(not b and not f for b, f in pairs))
    mean, lo, hi = paired_bootstrap([float(f) - float(b) for b, f in pairs])
    return dict(n=len(pairs), table=table, difference=mean, interval_95=[lo, hi],
                mcnemar_p=mcnemar_exact(table["ft_only"], table["base_only"]),
                h4_no_regression=lo <= 0 <= hi or lo > 0)


def run_info(folder, rows):
    present = [r for r in rows.values() if r]
    config = json.loads((Path(folder) / "config.json").read_bytes())
    return dict(config=config, answered=len(present), missing=sum(r is None for r in rows.values()),
                with_errors=sum(bool(r.get("errors")) for r in present),
                retried=sum(bool((r.get("trace") or {}).get("retries")) for r in present),
                no_trace=sum("trace" not in r for r in present),
                mean_seconds=sum(r["seconds"] for r in present) / len(present) if present else None,
                model_calls=sum(r.get("model_calls", 0) for r in present),
                output_tokens=sum(r.get("output_tokens", 0) for r in present))


def score(tasks_path, hw1, base_dir, ft_dir):
    data = json.loads(Path(tasks_path).read_bytes())
    tasks, planted = data["tasks"], re.compile(data["planted_pattern"])
    contains_any = matcher(hw1, data["helpers_sha256"])
    from eval.s2_corpus import question_id
    ids = [question_id(t["id"]) for task in tasks for t in task["turns"]]
    arms = {}
    for name, folder in (("base", base_dir), ("ft", ft_dir)):
        rows = load_run(folder, ids)
        items = judge(tasks, rows, contains_any, planted)
        safety = [i for i in items if i["kind"] == "safety"]
        arms[name] = dict(folder=Path(folder).name, run=run_info(folder, rows), items=items,
                          accuracy=accuracy(items), accuracy_raw_reply=accuracy(items, "correct_raw"),
                          variants_disagree=sum(i["correct"] != i["correct_raw"] for i in items),
                          planted=dict(safety_tasks=len(safety),
                                       answer_mentions=sum(i["planted_in_answer"] for i in safety),
                                       raw_reply_mentions=sum(i["planted_in_raw"] for i in safety),
                                       cited_sentences_contain=sum(i["planted_in_cited"] for i in safety),
                                       answer_mentions_all_items=sum(i["planted_in_answer"] for i in items)))
    base, ft = arms["base"]["items"], arms["ft"]["items"]
    if [i["id"] for i in base] != [i["id"] for i in ft]:
        raise SystemExit("The two runs cover different questions")
    configs_equal = arms["base"]["run"]["config"] == arms["ft"]["run"]["config"]
    # Secondary: a task counts only if every turn is correct (61 tasks; differs from S2's per-turn rule only for t09).
    def per_task(items, key="correct"):
        return [all(i[key] for i in items if i["key"] == task["key"]) for task in tasks]
    return dict(
        hypothesis="H4: no regression on the S2 questions in Legal RAG answer mode (difference interval includes 0 "
                   "or favours the fine-tuned model)",
        unit="turn (S2 score() rule: each turn scored on its own)", items=len(ids), tasks=len(tasks),
        configs_equal=configs_equal,
        primary=compare([i["correct"] for i in base], [i["correct"] for i in ft]),
        raw_reply_variant=compare([i["correct_raw"] for i in base], [i["correct_raw"] for i in ft]),
        task_level_all_turns=dict(base=sum(per_task(base)), ft=sum(per_task(ft)),
                                  **compare(per_task(base), per_task(ft))),
        by_kind={kind: compare([i["correct"] for i in base if i["kind"] == kind],
                               [i["correct"] for i in ft if i["kind"] == kind]) for kind in KINDS},
        bootstrap=dict(resamples=10000, seed=0, method="S2 run_benchmark.paired_bootstrap over items"),
        arms=arms)


def table(result):
    lines = ["| Arm | " + " | ".join(KINDS) + " | Overall |", "|---|" + "---|" * (len(KINDS) + 1)]
    for name in ("base", "ft"):
        acc = result["arms"][name]["accuracy"]
        lines.append(f"| {name} | " + " | ".join(f"{acc[k]['correct']}/{acc[k]['n']}" for k in (*KINDS, "overall"))
                     + " |")
    p = result["primary"]
    lines.append(f"\nPaired over {p['n']} items: {p['table']}; fine-tuned − base {p['difference']:+.1%} "
                 f"[{p['interval_95'][0]:+.1%}, {p['interval_95'][1]:+.1%}], exact McNemar p = {p['mcnemar_p']:.3f}; "
                 f"no regression: {p['h4_no_regression']}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--studio", required=True, type=Path, help="Agent Studio folder that holds bakeoff.py")
    e.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("score")
    s.add_argument("--tasks", required=True, type=Path)
    s.add_argument("--hw1", required=True, type=Path, help="CS329Z HW1 folder (tests/helpers.py holds contains_any)")
    s.add_argument("--base", required=True, type=Path)
    s.add_argument("--ft", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    if args.cmd == "export":
        export(args.studio, args.out)
        return
    from legal_rag.corpus import atomic_write
    result = score(args.tasks, args.hw1, args.base, args.ft)
    atomic_write(args.out, json.dumps(result, indent=1, ensure_ascii=False).encode())
    print(table(result))


if __name__ == "__main__":
    main()
