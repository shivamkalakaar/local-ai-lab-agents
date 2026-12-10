"""Pilot comparison: Local Coder vs mini-swe-agent, same model, same tasks, run side by side.

Both harnesses
  - reach the model only through proxy.py (same model, provider, sampling, output cap, effort);
  - run under the same macOS sandbox (writes only to their own run folder, network only to the
    proxy, no reading of the home folder, so no peeking at other runs or the reference solutions);
  - get the same task text, the same 60-call limit, 120 s per command and 15 min per task;
  - are scored the same way: the original test file is put back, then pytest decides.

Usage (from this folder):
  .venv/bin/python compare.py --runs 1            # all pilot tasks, both harnesses
  .venv/bin/python compare.py --tasks bowling     # smoke test
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import proxy

PILOT = Path(__file__).resolve().parent
LOCAL_CODER = PILOT.parent
VENV = PILOT / ".venv"
PY = VENV / "bin" / "python"
EXERCISES = PILOT / "vendor" / "polyglot-benchmark" / "python" / "exercises" / "practice"
HARNESSES = {"local-coder": PILOT / "run_ours.py", "mini-swe-agent": PILOT / "run_mini.py"}
TASK_TIMEOUT, CMD_TIMEOUT, SCORE_TIMEOUT = 900, 120, 180
# Task folders live outside the repo: pytest searches parent folders for config files, and the
# repo's pyproject.toml (unreadable inside the sandbox) would otherwise break every test run.
WORK_ROOT = Path("/private/tmp/lc-pilot")


def pilot_tasks():
    """The dev half of the 34 Exercism Python exercises: every other one in sorted order.
    The other 17 stay unseen, for the held-out benchmark."""
    return sorted(p.name for p in EXERCISES.iterdir() if p.is_dir())[::2]


def task_text(slug):
    docs = EXERCISES / slug / ".docs"
    parts = [(docs / n).read_text().strip() for n in ("instructions.md", "instructions.append.md") if (docs / n).exists()]
    name = slug.replace("-", "_")
    return (
        "Solve this Python exercise in the current directory.\n\n"
        + "\n\n".join(parts)
        + f"\n\nWrite your solution in `{name}.py` (it already has the function or class stubs). "
        f"The tests are in `{name}_test.py`. Run them with `python -m pytest -q {name}_test.py`. "
        "Do not change the test file. Use only the Python standard library."
    )


def read_key():
    for line in (LOCAL_CODER / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("OPENROUTER_API_KEY missing from products/local-coder/.env")


def sandbox_profile(rundir):
    q = json.dumps
    reads = {VENV, PILOT / "vendor" / "mini-swe-agent", LOCAL_CODER / "coder", Path(sys.base_prefix).resolve(), rundir}
    return (
        "(version 1)(allow default)"
        '(deny network*)(allow network-outbound (remote ip "localhost:*"))'
        f"(deny file-read* (subpath {q(str(Path.home()))}) (subpath {q(str(WORK_ROOT))}))"
        "(allow file-read-metadata)"
        f"(allow file-read* {' '.join(f'(subpath {q(str(p))})' for p in sorted(map(str, reads)))}"
        f" {' '.join(f'(literal {q(str(p))})' for p in [*HARNESSES.values(), LOCAL_CODER])})"
        "(deny file-write*)"
        f'(allow file-write* (subpath {q(str(rundir))}) (literal "/dev/null") (literal "/dev/tty")'
        ' (subpath "/dev/fd") (literal "/dev/dtracehelper"))'
        r'(deny file-read* file-write* (regex #"/\.env(\.[^/]*)?$"))'
    )


def child_env(rundir):
    return {
        "PATH": f"{VENV / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(rundir / "home"),
        "TMPDIR": str(rundir / "tmp"),
        "LANG": "en_US.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "MSWEA_GLOBAL_CONFIG_DIR": str(rundir / "mswea"),
        "MSWEA_SILENT_STARTUP": "1",
        "MSWEA_COST_TRACKING": "ignore_errors",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_MODE": "PRODUCTION",  # stops litellm searching parent folders for a .env file
    }


def run_sandboxed(argv, rundir, cwd, timeout, log_path):
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            ["/usr/bin/sandbox-exec", "-p", sandbox_profile(rundir), *argv],
            cwd=cwd, env=child_env(rundir), stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return proc.returncode, True
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # reap anything the harness left running
            except ProcessLookupError:
                pass


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def one_job(slug, harness, k, base, port):
    run_id = f"{harness}~{slug}~r{k}"
    rundir = base / run_id
    work = rundir / "work"
    for d in (work, rundir / "home", rundir / "tmp", rundir / "mswea", rundir / "state"):
        d.mkdir(parents=True, exist_ok=True)
    name = slug.replace("-", "_")
    src = EXERCISES / slug
    for f in (f"{name}.py", f"{name}_test.py"):
        shutil.copy(src / f, work / f)
    pristine = src / f"{name}_test.py"
    spec = {
        "local_coder": str(LOCAL_CODER),
        "rundir": str(rundir),
        "work": str(work),
        "task": task_text(slug),
        "test_cmd": f"python -m pytest -q {name}_test.py",
        "cmd_timeout": CMD_TIMEOUT,
        "proxy_root": f"http://127.0.0.1:{port}/r/{run_id}",
    }
    (rundir / "spec.json").write_text(json.dumps(spec, indent=1))
    start = time.monotonic()
    rc, timed_out = run_sandboxed([str(PY), str(HARNESSES[harness]), str(rundir / "spec.json")],
                                  rundir, work, TASK_TIMEOUT, rundir / "harness.log")
    wall = time.monotonic() - start
    result = json.loads((rundir / "result.json").read_text()) if (rundir / "result.json").exists() else {}

    # Score: restore the original tests (so editing them can't help), then run pytest.
    test_file = work / f"{name}_test.py"
    tests_modified = sha(test_file) != sha(pristine)
    shutil.copy(pristine, test_file)
    src_file = work / f"{name}.py"
    changed = sha(src_file) != sha(src / f"{name}.py")
    score_rc, score_to = run_sandboxed([str(PY), "-m", "pytest", "-q", "-p", "no:cacheprovider", test_file.name],
                                       rundir, work, SCORE_TIMEOUT, rundir / "score.log")
    tail = (rundir / "score.log").read_text()[-400:]
    counts = {k2: int(v) for v, k2 in re.findall(r"(\d+) (passed|failed|error)", tail)}
    return {
        "slug": slug, "harness": harness, "run": k, "run_id": run_id,
        "pass": score_rc == 0 and not score_to,
        "tests_passed": counts.get("passed", 0), "tests_failed": counts.get("failed", 0) + counts.get("error", 0),
        "status": "timeout" if timed_out else result.get("status", f"crash(rc={rc})"),
        "harness_calls": result.get("calls"), "harness_malformed": result.get("malformed"),
        "tests_modified": tests_modified, "solution_changed": changed, "wall_s": round(wall, 1),
    }


def merge_proxy(rows, log_path):
    per = defaultdict(list)
    for line in Path(log_path).read_text().splitlines():
        r = json.loads(line)
        per[r["run"]].append(r)
    for row in rows:
        reqs = per.get(row["run_id"], [])
        u = [r.get("usage") or {} for r in reqs]
        row.update(
            proxy_calls=len(reqs),
            errors=sum(1 for r in reqs if r.get("status") != 200 or r.get("error")),
            prompt_tokens=sum(x.get("prompt_tokens") or 0 for x in u),
            completion_tokens=sum(x.get("completion_tokens") or 0 for x in u),
            reasoning_tokens=sum(x.get("reasoning_tokens") or 0 for x in u),
            cost=round(sum(x.get("cost") or 0 for x in u), 6),
        )
    return per


def paired_bootstrap(rows, a, b, n=10000, seed=0):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["slug"]][r["harness"]].append(1.0 if r["pass"] else 0.0)
    diffs = [sum(v[a]) / len(v[a]) - sum(v[b]) / len(v[b]) for v in by.values() if v[a] and v[b]]
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return sum(diffs) / len(diffs), boot[int(0.025 * n)], boot[int(0.975 * n)], len(diffs)


def report(rows, per, out):
    names = list(HARNESSES)
    runs = sorted({r["run"] for r in rows})
    tasks = sorted({r["slug"] for r in rows})
    lines = [f"# Pilot comparison: {len(tasks)} tasks × {len(runs)} run(s), Inkling 2 Mini via PrimeIntellect fp4\n"]
    lines.append("| Harness | Solved (avg) | Solved every run | Calls/task | Prompt tok/task | Output tok/task | $/task | Time/task | Format errors | Tests edited |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for h in names:
        rs = [r for r in rows if r["harness"] == h]
        solved = sum(r["pass"] for r in rs) / len(runs)
        every = sum(all(r["pass"] for r in rs if r["slug"] == t) for t in tasks)
        n = len(rs)
        calls = sum(r["proxy_calls"] for r in rs)
        mal = sum(r["harness_malformed"] or 0 for r in rs)
        lines.append(
            f"| {h} | {solved:.1f}/{len(tasks)} | {every} | {calls / n:.1f} | {sum(r['prompt_tokens'] for r in rs) / n:,.0f} | "
            f"{sum(r['completion_tokens'] for r in rs) / n:,.0f} | ${sum(r['cost'] for r in rs) / n:.4f} | "
            f"{sum(r['wall_s'] for r in rs) / n:.0f}s | {mal}/{calls} | {sum(r['tests_modified'] for r in rs)} |"
        )
    mean, lo, hi, k = paired_bootstrap(rows, names[0], names[1])
    lines.append(f"\nPaired difference in solve rate ({names[0]} − {names[1]}), {k} tasks: "
                 f"{mean:+.1%} (95% bootstrap interval {lo:+.1%} to {hi:+.1%}).")
    lines.append("\n## Per task (✓ = solved; one mark per run)\n")
    lines.append("| Task | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for t in tasks:
        cells = []
        for h in names:
            marks = "".join("✓" if r["pass"] else "·" for r in sorted(rows, key=lambda r: r["run"]) if r["slug"] == t and r["harness"] == h)
            stat = Counter(r["status"] for r in rows if r["slug"] == t and r["harness"] == h).most_common(1)[0][0]
            cells.append(f"{marks} ({stat})")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")

    # Fairness audit, from what the proxy actually saw.
    lines.append("\n## Fairness audit (from the proxy log)\n")
    lines.append("| Check | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    audit = defaultdict(dict)
    for h in names:
        reqs = [r for run, rs in per.items() if run.startswith(h + "~") for r in rs]
        firsts = [rs[0] for run, rs in per.items() if run.startswith(h + "~") and rs]
        sent_ok = sum(all(r["sent"].get(k) == v for k, v in proxy.FORCED.items()) for r in reqs)
        providers = Counter(r.get("provider") or "none" for r in reqs if r.get("status") == 200)
        asked = Counter()
        for r in reqs:
            for k2, v in (r.get("requested") or {}).items():
                asked[f"{k2}={json.dumps(v, sort_keys=True)}"] += 1
        audit["Requests seen"][h] = str(len(reqs))
        audit["Forced settings applied"][h] = f"{sent_ok}/{len(reqs)}"
        audit["Provider that answered"][h] = ", ".join(f"{p} ×{c}" for p, c in providers.most_common()) or "none"
        audit["Model"][h] = ", ".join(sorted({r["sent"]["model"] for r in reqs})) or "-"
        audit["Settings the harness asked for (then normalized)"][h] = "; ".join(
            f"{k2} ×{c}" for k2, c in asked.most_common(6)) or "none (proxy filled them in)"
        audit["Tools offered"][h] = ", ".join(firsts[0]["tools"]) if firsts else "-"
        audit["First request size (chars: messages + tools)"][h] = (
            f"{sum(r['prompt_chars'] for r in firsts) // max(len(firsts), 1):,} + {sum(r['tools_chars'] for r in firsts) // max(len(firsts), 1):,}"
        )
        audit["HTTP errors / retries"][h] = str(sum(1 for r in reqs if r.get("status") != 200 or r.get("error")))
    for check, vals in audit.items():
        lines.append(f"| {check} | " + " | ".join(vals.get(h, "-") for h in names) + " |")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap", type=float, default=1.5, help="proxy dollar cap for this run")
    ap.add_argument("--tasks", nargs="*", help="subset of pilot task slugs")
    args = ap.parse_args()
    tasks = args.tasks or pilot_tasks()
    out = PILOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "tasks.json").write_text(json.dumps({"pilot_dev_half": pilot_tasks(), "ran": tasks}, indent=1))
    base = WORK_ROOT / out.name
    base.mkdir(parents=True)
    server, meter = proxy.start(read_key(), out / "proxy.jsonl", args.cap)
    port = server.server_address[1]
    jobs = [(t, h, k) for k in range(1, args.runs + 1) for t in tasks for h in HARNESSES]
    print(f"{len(jobs)} jobs, {args.workers} at a time → {out}", flush=True)
    rows = []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(one_job, t, h, k, base, port): (t, h, k) for t, h, k in jobs}
        for f in cf.as_completed(futs):
            t, h, k = futs[f]
            try:
                row = f.result()
            except Exception as exc:
                row = {"slug": t, "harness": h, "run": k, "run_id": f"{h}~{t}~r{k}", "pass": False,
                       "status": f"runner_error: {exc}", "tests_passed": 0, "tests_failed": 0,
                       "harness_calls": None, "harness_malformed": None, "tests_modified": False,
                       "solution_changed": False, "wall_s": 0}
            rows.append(row)
            print(f"[{len(rows)}/{len(jobs)}] {h:15s} {t:22s} r{k} {'PASS' if row['pass'] else 'fail'} "
                  f"({row['status']}, {row['wall_s']}s) spent ${meter.spent:.3f}", flush=True)
    server.shutdown()
    # Keep each run's trajectory, logs and final files next to the report.
    shutil.copytree(base, out / "runs", ignore=shutil.ignore_patterns("home", "tmp", "mswea", "state"))
    per = merge_proxy(rows, out / "proxy.jsonl")
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    print("\n" + report(rows, per, out))


if __name__ == "__main__":
    main()
