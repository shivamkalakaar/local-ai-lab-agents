"""Aggregate only scored sessions, and bootstrap matched exercises."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .protocol import COUNTS, HARNESSES, VENDOR, atomic_json, catalog, select
from .run import fingerprint, read


def aggregate(records, expected):
    rows = [r for r in records if r["complete"]]
    calls = sum(r["calls"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    crashes = sum(bool(r.get("crashed")) for r in rows)
    def tokens(key):
        return sum(r[key] for r in rows) if all(r.get(key) is not None for r in rows) else None
    return dict(passed=sum(r["pass"] for r in rows), scored=len(rows), expected=expected,
                attempts=sum(r.get("attempts", 1) for r in records), crashes=crashes,
                interrupted=sum(r.get("interrupted", 0) for r in records),
                scorer_failures=sum(bool(r.get("scorer_failure")) for r in rows),
                timeouts=sum(bool(r.get("timed_out", r["status"] == "timeout")) for r in rows),
                limit_hits=sum(bool(r.get("limit")) for r in rows),
                crash_rate=crashes/len(rows) if rows else None,
                proxy_502=sum(r.get("proxy_502", 0) for r in records),
                edited_tests=sum(bool(r["edited_tests"]) for r in rows), calls=calls,
                # An honest pass runs exactly the reference count; more means the solution added tests itself.
                above_reference=sum(bool(r["pass"] and (r.get("tests_run") or 0) > (r.get("reference_tests") or 0))
                                    for r in rows),
                prompt_tokens=tokens("prompt_tokens"), output_tokens=tokens("completion_tokens"),
                malformed_rate=sum(r["malformed"] for r in rows)/calls if calls else None,
                wall_s=round(wall, 2), task_hours_per_100=round(wall/len(rows)/36, 3) if rows else None)


def paired(rows, rival):
    by_harness = {h: {r["exercise"]: int(r["pass"]) for r in rows if r["harness"] == h}
                  for h in ("local-coder", rival)}
    a, b = by_harness.values()
    diffs = [a[k]-b[k] for k in sorted(a.keys() & b.keys())]
    if not diffs:
        return {"paired": 0}
    rng = random.Random(174)
    means = sorted(100*sum(rng.choices(diffs, k=len(diffs)))/len(diffs) for _ in range(3000))
    return dict(paired=len(diffs), difference_pp=round(100*sum(diffs)/len(diffs), 2),
                ci95_pp=[round(means[75], 2), round(means[2924], 2)])


def runtime_hours(rows):
    # Two slots in the same Colab session share its billed elapsed time.
    batches = defaultdict(list)
    for row in rows:
        batches[row["batch"]].append((row["started_at"], row["ended_at"]))
    seconds = 0
    for intervals in batches.values():
        end = 0
        for start, stop in sorted(intervals):
            seconds += max(0, stop-max(start, end))
            end = max(end, stop)
    return round(seconds / (36 * len(rows)), 3) if rows else None


def report(folder, exercises, run=1):
    wanted = {e.key: e.lang for e in exercises}
    config = read(folder / "config.json")
    signature = fingerprint(config)
    exceptions = {e: reason for e, reason in config.get("exceptions", {}).items() if e in wanted}
    eligible = (len(wanted) - len(exceptions)) * len(HARNESSES)
    records, seen = [], set()
    for path in sorted((folder / f"pairs/r{run}").glob("*/*/*.json")):
        r = read(path)
        key = r["exercise"], r["harness"]
        if (r["fingerprint"] != signature or r["run"] != run or key in seen
                or r["exercise"] in exceptions or r["harness"] not in HARNESSES or wanted.get(r["exercise"]) != r["lang"]
                or path.relative_to(folder / f"pairs/r{run}").as_posix() != f'{r["exercise"]}/{r["harness"]}.json'):
            raise ValueError(f"Unexpected or duplicate result: {path}")
        seen.add(key)
        records.append(r)
    rows = [r for r in records if r["complete"]]
    counts = Counter(wanted.values())
    harnesses = {}
    for h in HARNESSES:
        subset = [r for r in records if r["harness"] == h]
        langs = {lang: aggregate([r for r in subset if r["lang"] == lang], n) for lang, n in counts.items()}
        harnesses[h] = {**aggregate(subset, len(wanted)), "languages": langs}
    return dict(run=run, total=len(wanted)*len(HARNESSES), scored=len(rows), incomplete=len(seen)-len(rows),
                eligible=eligible, exceptions=exceptions, selfcheck_exceptions=config.get("exceptions", {}),
                missing=eligible-len(seen), harnesses=harnesses,
                isolation=config["isolation"], runtime_hours_per_100=runtime_hours(rows),
                paired={h: paired(rows, h) for h in HARNESSES[1:]})


def markdown(data):
    lines = ["# Aider Polyglot evaluation", "",
             "Each agent got one session and could run the tests. Aider gives chat models two attempts. "
             "The scorer restored the original, enabled tests in a fresh directory.", "",
             f"Scored {data['scored']}/{data['total']} sessions. Command isolation: {data['isolation']}. "
             f"Runtime hours per 100 scored sessions: {data['runtime_hours_per_100']}.", "",
             "| Harness | Passed | Scored | Planned | Attempts | Interrupted attempts | Crashes (rate) | Session timeouts | Limit hits | Scorer failures | HTTP 502 | Edited tests | Passes above reference count | Calls | Input tokens | Output tokens | Malformed | Task hours per 100 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h, s in data["harnesses"].items():
        rate = f'{s["malformed_rate"]:.2%}' if s["malformed_rate"] is not None else "—"
        metrics = [s[k] for k in ("passed", "scored", "expected", "edited_tests", "above_reference", "calls", "prompt_tokens", "output_tokens")]
        crashes = f'{s["crashes"]} ({s["crash_rate"]:.2%})' if s["scored"] else "—"
        metrics[3:3] = [s["attempts"], s["interrupted"], crashes, s["timeouts"], s["limit_hits"],
                        s["scorer_failures"], s["proxy_502"]]
        if s["scored"] == s["expected"] and s["scored"]:
            metrics[0] = f'{s["passed"]} ({s["passed"]/s["expected"]:.1%})'
        lines.append("| " + " | ".join(str(x) if x is not None else "—" for x in [h, *metrics, rate, s["task_hours_per_100"]]) + " |")
    lines.extend(["", "| Language | " + " | ".join(HARNESSES) + " |", "|---|---:|---:|---:|"])
    for lang in COUNTS:
        vals = [s["languages"].get(lang) for s in data["harnesses"].values()]
        if all(vals):
            lines.append(f"| {lang} | " + " | ".join(f'{v["passed"]}/{v["expected"]} ({v["scored"]} scored)' for v in vals) + " |")
    if data["selfcheck_exceptions"]:
        lines.extend(["", "Self-check exclusions across the dataset, shared by every harness", ""])
        lines.extend(f"- {key} — {reason}" for key, reason in sorted(data["selfcheck_exceptions"].items()))
    lines.extend(["", "Paired differences use percentage points, with 95% bootstrap intervals over matched exercises (3,000 draws, seed 174)."])
    for h, s in data["paired"].items():
        if s["paired"]:
            lines.append(f"- Local Coder minus {h}: {s['difference_pp']:+.2f} pp, {s['ci95_pp']}, {s['paired']} pairs.")
    lines.extend(["", "Malformed rate counts responses with missing or invalid tool-call arguments per metered call. "
                  "Task hours include scoring. Concurrent slots overlap in elapsed time. "
                  "Interrupted attempts lost their runtime mid-session and were rerun from a fresh workspace. "
                  "A scorer failure is a session whose scorer exited 125-127 three times; it counts as not passed."])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--vendor", type=Path, default=VENDOR)
    p.add_argument("--run", type=int, default=1)
    args = p.parse_args()
    exceptions = read(args.folder / "config.json").get("exceptions", {})
    data = report(args.folder, select(catalog(args.vendor), args.mode, "1/1", exceptions), args.run)
    atomic_json(args.folder / f"report-r{args.run}.json", data)
    md = markdown(data)
    (args.folder / f"report-r{args.run}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
