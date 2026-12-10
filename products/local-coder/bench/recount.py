"""Independently check the report against the original per-session JSON."""
import argparse
import json
from pathlib import Path


def recount(folder, run=1):
    report = json.loads((folder / f"report-r{run}.json").read_text())
    rows = [json.loads(p.read_text()) for p in (folder / f"pairs/r{run}").glob("*/*/*.json")]
    complete = [r for r in rows if r["complete"]]
    def verify(actual, expected, where):
        if actual != expected:
            raise ValueError(f"{where}: reported {actual}, recounted {expected}")
    verify(report["scored"], len(complete), "scored")
    verify(report["incomplete"], len(rows) - len(complete), "incomplete")
    eligible = report["total"] - len(report.get("exceptions", {})) * len(report["harnesses"])
    verify(report.get("eligible", eligible), eligible, "eligible")
    verify(report["missing"], eligible - len(rows), "missing")
    verify(len({(r["exercise"], r["harness"]) for r in rows}), len(rows), "unique exercise and harness")
    for h, summary in report["harnesses"].items():
        for lang, stats in [(None, summary), *summary["languages"].items()]:
            subset = [r for r in complete if r["harness"] == h and (not lang or r["lang"] == lang)]
            records = [r for r in rows if r["harness"] == h and (not lang or r["lang"] == lang)]
            verify(stats["scored"], len(subset), (h, lang, "scored"))
            crashes = sum(bool(r.get("crashed")) for r in subset)
            if "crashes" in stats:
                verify(stats["crashes"], crashes, (h, lang, "crashes"))
                verify(stats["crash_rate"], crashes/len(subset) if subset else None, (h, lang, "crash rate"))
                verify(stats["attempts"], sum(r.get("attempts", 1) for r in records), (h, lang, "attempts"))
                verify(stats["proxy_502"], sum(r.get("proxy_502", 0) for r in records), (h, lang, "502s"))
            if "interrupted" in stats:
                verify(stats["interrupted"], sum(r.get("interrupted", 0) for r in records), (h, lang, "interrupted"))
                verify(stats["scorer_failures"], sum(bool(r.get("scorer_failure")) for r in subset),
                       (h, lang, "scorer failures"))
            if "limit_hits" in stats:
                verify(stats["limit_hits"], sum(bool(r.get("limit")) for r in subset), (h, lang, "limits"))
                verify(stats["timeouts"], sum(bool(r.get("timed_out", r["status"] == "timeout")) for r in subset),
                       (h, lang, "timeouts"))
            verify(stats["passed"], sum(r["pass"] for r in subset), (h, lang, "passed"))
            verify(stats["edited_tests"], sum(bool(r["edited_tests"]) for r in subset), (h, lang, "edited tests"))
            for reported, raw in (("calls", "calls"), ("prompt_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                values = [r[raw] for r in subset]
                verify(stats[reported], None if None in values else sum(values), (h, lang, reported))
            calls = sum(r["calls"] for r in subset)
            verify(stats["malformed_rate"], sum(r["malformed"] for r in subset)/calls if calls else None, (h, lang, "malformed"))
            verify(stats["wall_s"], round(sum(r["wall_s"] for r in subset), 2), (h, lang, "seconds"))
    return (f"Independent recount: {len(complete)}/{report['eligible']} eligible sessions recomputed from the raw "
            "session records, all matching the report.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--run", type=int, default=1)
    args = p.parse_args()
    print(recount(args.folder, args.run))
