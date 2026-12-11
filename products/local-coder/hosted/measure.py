"""Measure the gallery: run Local Coder headless several times on each challenge, in the demonstration's own image and
settings, and write hosted/measurements.json for the demo page (site/lab_home.py).

    uv run --no-project --with modal==1.7.0 python hosted/measure.py --runs 5 --sandboxes 3
    uv run --no-project --with modal==1.7.0 python hosted/measure.py --slugs invoicer --runs 1   # a quick check

Each Sandbox is an L4 with the published demonstration image (publish_image), the same llama-server settings
(llama.sh), package access and Auto mode. The agent receives only the challenge's issue text and its test command.
After each run the original test files are restored and the test command decides whether the run solved the
challenge. Event logs go to hosted/measure-logs/. The GPU time is added to the demonstration's spending ledger.
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modal_app as m  # noqa: E402

LOGS = HERE / "measure-logs"
OUT = HERE / "measurements.json"


def run_group(slugs, runs, limit, results, lock):
    image_id = m.state.get("image_id")
    app = modal.App.lookup(m.APP_NAME, create_if_missing=True)
    sb = modal.Sandbox.create(
        "sleep", "infinity", app=app, image=modal.Image.from_id(image_id), tags={"product": "lc-measure"},
        gpu="L4", cpu=4.0, memory=(8192, 28672), volumes={"/models": m.weights.read_only()},
        outbound_policy=m.PACKAGE_ACCESS, timeout=6 * 3600)
    started = time.time()
    try:
        sb.filesystem.write_text((HERE / "measure_runner.py").read_text(), "/tmp/measure_runner.py")
        sb.exec("bash", "-c", "bash /opt/lc/llama.sh >/tmp/llama.log 2>&1 &").wait()
        sb.exec("bash", "-c", "for i in $(seq 1 300); do curl -sf http://127.0.0.1:8080/health | grep -q ok && exit 0; "
                              "sleep 1; done; exit 1", timeout=320).wait()
        proc = sb.exec("python", "/tmp/measure_runner.py", "--slugs", ",".join(slugs), "--runs", str(runs),
                       "--limit", str(limit), "--logs", "/tmp/measure", timeout=6 * 3600 - 600)
        for line in proc.stdout:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            with lock:
                results.append(row)
                print(f"{row['slug']:<24} run {row['run']}  solved={row['solved']}  {row.get('seconds')} s  "
                      f"calls={row.get('calls')}  status={row.get('status')}", flush=True)
        proc.wait()
        for slug in slugs:
            for index in range(1, runs + 1):
                try:
                    data = sb.filesystem.read_text(f"/tmp/measure/{slug}-{index}.jsonl")
                except Exception:
                    continue
                (LOGS / slug).mkdir(parents=True, exist_ok=True)
                (LOGS / slug / f"run-{index}.jsonl").write_text(data)
    finally:
        sb.terminate()
        seconds = time.time() - started
        with lock:
            book = m.state.get(f"ledger:{m.month()}") or m.empty_book()
            book["dollars"] += seconds * m.DOLLARS_PER_SECOND
            book.setdefault("measurement_seconds", 0)
            book["measurement_seconds"] += round(seconds)
            m.state.put(f"ledger:{m.month()}", book)


def summarize(results, runs, limit):
    by_slug = {}
    for row in results:
        by_slug.setdefault(row["slug"], []).append(row)
    challenges = {}
    for slug, rows in by_slug.items():
        challenges[slug] = {
            "runs": len(rows), "solved": sum(r["solved"] for r in rows),
            "median_seconds": round(statistics.median(r.get("seconds") or limit for r in rows), 1),
            "median_calls": statistics.median(r.get("calls") or 0 for r in rows),
            "timeouts": sum(bool(r.get("timed_out")) for r in rows),
        }
    return {
        "measured": time.strftime("%Y-%m-%d"),
        "conditions": {
            "runs_per_challenge": runs, "time_limit_seconds": limit,
            "setup": (f"Inkling 2 Mini (UD-Q4_K_XL) served by llama.cpp b12931 on one NVIDIA L4 GPU, with a "
                      f"65,536-token context, Auto mode, access to package registries and a limit of {limit // 60} minutes per run"),
        },
        "challenges": challenges,
        "runs": [{k: v for k, v in r.items() if k != "test_tail"} for r in results],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slugs", help="comma-separated; default: every challenge in the manifest")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=900, help="seconds per run")
    parser.add_argument("--sandboxes", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    manifest = json.loads((HERE.parent / "gallery" / "manifest.json").read_text())
    slugs = args.slugs.split(",") if args.slugs else [c["slug"] for c in manifest]
    groups = [slugs[i::args.sandboxes] for i in range(min(args.sandboxes, len(slugs)))]
    estimate = len(slugs) * args.runs * 6 * 60 * m.DOLLARS_PER_SECOND
    print(f"{len(slugs)} challenges x {args.runs} runs in {len(groups)} Sandboxes; rough cost ${estimate:.2f}", flush=True)
    results, lock = [], threading.Lock()
    threads = [threading.Thread(target=run_group, args=(g, args.runs, args.limit, results, lock)) for g in groups]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    report = summarize(results, args.runs, args.limit)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for slug, c in report["challenges"].items():
        print(f"{slug:<24} {c['solved']} of {c['runs']}  median {c['median_seconds']} s")


if __name__ == "__main__":
    main()
