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
    excluded = len(data["exceptions"])
    lines = ["# Aider Polyglot evaluation of coding-agent harnesses", "",
             "**Protocol.** Each harness receives a single agentic session per exercise and may execute the exercise's "
             "tests during that session. This differs from the Aider leaderboard protocol, which gives chat models two "
             "attempts with test feedback in between. After the session, the scorer restores the original test files, "
             "enables every test and runs the suite in a fresh directory. An exercise counts as passed only if the full "
             f"suite passes. Commands issued by the agents run under {data['isolation']} isolation.", "",
             f"**Coverage.** We scored {data['scored']} of {data['eligible']} eligible sessions ({data['total']} planned, "
             f"of which {data['total'] - data['eligible']} fall on exercises excluded by the self-check described below). "
             + ("No eligible session is missing, and none ended without a model reply. "
                if not data["missing"] and not data["incomplete"] else
                f"Missing eligible sessions: {data['missing']}; sessions without a model reply: {data['incomplete']}. ")
             + f"Elapsed runtime was {data['runtime_hours_per_100']} hours per 100 scored sessions, with concurrent "
             "sessions counted once.", "",
             "**Table 1.** Outcomes by harness. The pass rate (in parentheses) is computed over eligible exercises and is "
             "shown only when every eligible session was scored. Limit hits are terminations by the call cap or the context "
             "limit. The column \"passes above reference count\" flags passing sessions that executed more tests than the "
             "reference solution, which would indicate tests added by the agent.", "",
             "| Harness | Passed | Scored | Planned | Attempts | Interrupted attempts | Crashes (rate) | Session timeouts | Limit hits | Scorer failures | HTTP 502 | Edited tests | Passes above reference count | Calls | Input tokens | Output tokens | Malformed | Task hours per 100 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h, s in data["harnesses"].items():
        rate = f'{s["malformed_rate"]:.2%}' if s["malformed_rate"] is not None else "n/a"
        metrics = [s[k] for k in ("passed", "scored", "expected", "edited_tests", "above_reference", "calls", "prompt_tokens", "output_tokens")]
        crashes = f'{s["crashes"]} ({s["crash_rate"]:.2%})' if s["scored"] else "n/a"
        metrics[3:3] = [s["attempts"], s["interrupted"], crashes, s["timeouts"], s["limit_hits"],
                        s["scorer_failures"], s["proxy_502"]]
        eligible = s["expected"] - excluded
        if s["scored"] == eligible and s["scored"]:
            metrics[0] = f'{s["passed"]} ({s["passed"]/eligible:.1%})'
        lines.append("| " + " | ".join(str(x) if x is not None else "n/a" for x in [h, *metrics, rate, s["task_hours_per_100"]]) + " |")
    lines.extend(["", "**Table 2.** Passed exercises by language, as passed over scored sessions with the pass rate in "
                  "parentheses. Excluded exercises are not counted.", "",
                  "| Language | " + " | ".join(HARNESSES) + " |", "|---|" + "---:|" * len(HARNESSES)])
    for lang in COUNTS:
        vals = [s["languages"].get(lang) for s in data["harnesses"].values()]
        if all(vals):
            lines.append(f"| {lang} | " + " | ".join(
                f'{v["passed"]}/{v["scored"]} ({v["passed"]/v["scored"]:.1%})' if v["scored"] else "n/a" for v in vals) + " |")
    if data["selfcheck_exceptions"]:
        lines.extend(["", "**Exclusions.** An exercise is eligible only if, under the benchmark's test command, its reference "
                      "solution passes and its unmodified stub fails. The exercises below fail this check and are excluded "
                      "for every harness. A stub that already passes typically marks a refactoring exercise.", ""])
        lines.extend(f"- {key}: {reason}" for key, reason in sorted(data["selfcheck_exceptions"].items()))
    lines.extend(["", "**Statistical analysis.** We report paired differences in pass rate in percentage points (pp), with "
                  "95% percentile bootstrap intervals over matched exercises (3,000 resamples, seed 174)."])
    for h, s in data["paired"].items():
        if s["paired"]:
            lo, hi = s["ci95_pp"]
            lines.append(f"- Local Coder minus {h}: {s['difference_pp']:+.2f} pp, 95% CI [{lo:.2f}, {hi:.2f}], "
                         f"n = {s['paired']} exercises.")
    lines.extend(["", "**Definitions.** The malformed rate is the share of metered model calls whose tool-call arguments "
                  "were missing or invalid. Task hours are summed session wall-clock times per 100 sessions, including "
                  "scoring; because sessions run concurrently, task hours exceed elapsed runtime. An interrupted attempt "
                  "is a session that lost its runtime and was restarted from a fresh workspace. A scorer failure is a "
                  "session whose scorer exited with code 125 to 127 on three tries; it counts as not passed. Token totals "
                  "are reported as n/a when any session lacks usage data."])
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
