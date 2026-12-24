"""Run a resumable one-session Polyglot benchmark, or its model-free self-check."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from pilot import proxy
from coder.harness_config import HarnessConfig
from coder.model_profile import PROFILES, get_profile
from coder.tools.shell import detect_tests
from .counts import test_command, tests_run
from .execution import command, isolation, seed
from .protocol import CONFIG, HARNESSES, ROOT, VENDOR, atomic_json, catalog, parse_exercises, select


def read(path):
    return json.loads(path.read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def variant_settings(harness_config=None, profile=None):
    """Manifest entries for a harness variant and a model profile, so both enter the run fingerprint.

    A flag that is not given adds nothing, so a default run keeps its earlier fingerprint and resumes.
    The resolved config travels whole to the agent process; its sha256 is the variant ID.
    """
    extra = {}
    if harness_config is not None:
        config = HarnessConfig.load(harness_config)
        extra["harness_config"] = dict(name=config.name, sha256=config.digest(), config=config.to_dict())
    if profile is not None:
        chosen = get_profile(profile)
        proxy_forced(chosen)  # refuses stub profiles and profiles without a model before any run starts
        extra["profile"] = chosen.name if chosen.name in PROFILES else chosen.to_dict()
    return extra


def proxy_forced(profile=None):
    """Settings the metering proxy forces on every harness's requests.

    Without a profile (or with inkling-2-mini) this is config.json's proxy table, unchanged. With another profile
    it is that profile's served model, sampling, output cap, effort field and stop strings, so every harness runs
    the chosen model with the same settings. Stub profiles and profiles without a model name are refused.
    """
    if profile is None:
        return CONFIG["proxy"]
    chosen = get_profile(profile)
    if chosen == PROFILES["inkling-2-mini"]:
        return CONFIG["proxy"]
    if chosen.stub:
        raise ValueError(f"Profile {chosen.name} is a stub: fill in its formats before benchmarking with it.")
    if not chosen.model:
        raise ValueError(f"Profile {chosen.name} names no served model; set its model field.")
    forced = {"model": chosen.model, **chosen.sampling, "max_tokens": chosen.max_output_tokens}
    if chosen.effort != "none":
        forced.update(chosen.effort_fields(CONFIG["proxy"].get("reasoning_effort", "high")))
    if chosen.stop:
        forced["stop"] = list(chosen.stop)
    return forced


def chosen_harnesses(value):
    if value is None:
        return list(HARNESSES)
    names = [n.strip() for n in value.split(",") if n.strip()]
    unknown = set(names) - set(HARNESSES)
    if not names or unknown:
        raise ValueError(f"--harnesses takes names from: {', '.join(HARNESSES)}")
    return [h for h in HARNESSES if h in names]


def _serve_proxy(pipe, log, upstream, run_id, call_cap, forced):
    server, meter = proxy.start(os.environ.get("BENCH_API_KEY", ""), log, float("inf"),
                                upstream=upstream.rstrip("/") + "/chat/completions", forced=forced,
                                call_cap=call_cap, run_id=run_id)
    try:
        pipe.send(server.server_port)
        pipe.recv()
    finally:
        server.shutdown()
        server.server_close()
        meter.log.close()


@contextmanager
def metering_proxy(log, upstream, run_id, forced=None):
    # A buffered upstream response can outlive the agent. Closing its process
    # releases all sockets and bounds teardown even when the server stops answering.
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_serve_proxy, daemon=True,
                         args=(child, log, upstream, run_id, CONFIG["calls"], forced or CONFIG["proxy"]))
    worker.start()
    child.close()
    try:
        if not parent.poll(20):
            raise RuntimeError("Metering proxy did not start.")
        yield parent.recv()
    finally:
        try:
            parent.send("stop")
        except (BrokenPipeError, EOFError):
            pass
        parent.close()
        worker.join(2)
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()


def request_rows(log):
    if not log.exists():
        return []
    # An interrupted write can leave the last record without a newline.
    with log.open() as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def metered_totals(calls):
    totals = dict(calls=len(calls), malformed=sum(bool(c.get("malformed")) for c in calls))
    for key in ("prompt_tokens", "completion_tokens"):
        values = [c.get("usage", {}).get(key) for c in calls if c.get("status") == 200]
        totals[key] = sum(values) if values and all(isinstance(v, int) for v in values) else None
    return totals


def context_error(call):
    error = call.get("error", "").lower()
    return call.get("status") in {400, 413} and any(
        phrase in error for phrase in ("context_length_exceeded", "exceed_context_size_error",
                                       "context window", "maximum context length", "exceeds the available context"))


def received_reply(log, calls):
    return (log / "proxy.accepted").exists() or any(c.get("accepted", c.get("status") == 200) for c in calls)


SCORER_INFRA_EXITS = {125, 126, 127}
# Exits 125-127 come from the executor, not from the tests. Resume re-scores
# the saved input, up to this many tries in total. Then the row is final.
SCORER_TRIES = 3
# A runtime that disconnects mid-session loses the workspace. Resume reruns
# the session from a fresh workspace, up to this many interrupted attempts.
INTERRUPTED_LIMIT = 3


def score(row, clean, tmp, cache, evidence, path, tests):
    start = time.monotonic()
    scratch = tmp / "score-cache"
    seed(clean, cache, scratch)
    with (tmp / "score.log").open("wb") as log:
        rc, reason = command(clean, cache, scratch, row["isolation"], test_command(row["lang"], clean, tests), log,
                             CONFIG["command_seconds"])
    shutil.copyfile(tmp / "score.log", evidence / "score.log")
    wall = round(row["wall_s"] + time.monotonic() - start, 3)
    output = (tmp / "score.log").read_text(errors="replace")
    count = tests_run(row["lang"], clean, output, tests)
    # The tries are logged next to the attempt on Drive, so the cap holds across runtimes.
    with (evidence / "score-tries.jsonl").open("a") as log:
        log.write(json.dumps(dict(exit=rc, reason=reason, t=time.time())) + "\n")
    tries = len(request_rows(evidence / "score-tries.jsonl"))
    infra = rc in SCORER_INFRA_EXITS
    scorer_failure = infra and tries >= SCORER_TRIES
    if scorer_failure:
        last = next((line.strip() for line in reversed(output.splitlines()) if line.strip()), "no output")
        reason = f"Scorer failed {tries} times. Last exit {rc}: {last[:200]}"
    elif rc == 0 and (count is None or count < row["reference_tests"]):
        reason = f"Fewer tests ran than in the reference: expected at least {row['reference_tests']}, observed {count}."
    row = dict(row, tests_run=count, score_exit=rc, score_reason=reason, score_tries=tries,
               scorer_failure=scorer_failure, complete=not infra or scorer_failure,
               score_tail=output[-2500:],
               ended_at=row["started_at"] + wall, wall_s=wall)
    row["pass"] = rc == 0 and not reason
    if row["complete"]:
        atomic_json(evidence / "result.json", row)
    atomic_json(path, row)
    return row


def selfcheck(exercise, cache, mode, out, signature):
    path = out / "checks" / exercise.lang / (exercise.slug + ".json")
    if path.exists() and (old := read(path)).get("fingerprint") == signature and "exception" in old:
        # Only a pass or a failure that repeated is final for this freeze.
        if old["ok"] or old.get("attempts", 1) >= 2:
            return old
    checks, problems = check_once(exercise, cache, mode)
    first = None
    if problems:
        # A one-off timeout or executor exit must not exclude the exercise. Check once more.
        first = dict(checks, problems=problems)
        checks, problems = check_once(exercise, cache, mode)
    row = dict(exercise=exercise.key, fingerprint=signature, isolation=mode, attempts=1 if first is None else 2,
               first_attempt=first, ok=not problems, exception="; ".join(problems) or None, **checks)
    atomic_json(path, row)
    return row


def check_once(exercise, cache, mode):
    checks = {}
    for name in ("stub", "reference"):
        try:
            tests = exercise.tests()
            with tempfile.TemporaryDirectory() as directory:
                tmp = Path(directory).resolve()
                tmp.chmod(0o711)
                work = tmp / exercise.slug
                exercise.prepare(work, reference=name == "reference")
                seed(work, cache, tmp / "home")
                with (tmp / "test.log").open("wb") as log:
                    rc, reason = command(work, cache, tmp / "home", mode, test_command(exercise.lang, work, tests), log,
                                         CONFIG["command_seconds"])
                output = (tmp / "test.log").read_text(errors="replace")
                checks[name] = dict(exit=rc, reason=reason, tests_run=tests_run(exercise.lang, work, output, tests),
                                    tail=output[-1400:])
        except Exception as exc:
            # An individual exercise can fail in preparation, execution or report parsing.
            checks[name] = dict(exit=None, reason=f"{type(exc).__name__}: {exc}", tests_run=None, tail="")
    problems = []
    for name, result in checks.items():
        rc = result["exit"]
        problem = result["reason"]
        if not problem and (rc in SCORER_INFRA_EXITS or (rc == 0) != (name == "reference")):
            problem = f"unexpected exit {rc}"
        if not problem and name == "reference" and not result["tests_run"]:
            problem = "no executed tests confirmed"
        if problem:
            problems.append(f"{name}: {problem}")
    return checks, problems


def child_env(tmp, cache):
    return dict(PATH=os.pathsep.join([str(cache / "bin"), str(Path(sys.executable).parent), os.environ["PATH"]]),
                HOME=str(tmp / "home"), TMPDIR=str(tmp / "tmp"), LANG="C.UTF-8", PYTHONPATH=str(ROOT),
                PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                MSWEA_GLOBAL_CONFIG_DIR=str(tmp / "mswea"), MSWEA_SILENT_STARTUP="1",
                MSWEA_COST_TRACKING="ignore_errors", LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_MODE="PRODUCTION")


def session(argv, spec_path, cache, work, timeout):
    tmp = spec_path.parent
    with (tmp / "harness.log").open("wb") as log:
        proc = subprocess.Popen([*argv, str(spec_path)], env=child_env(tmp, cache), cwd=work,
                                start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            import psutil
            try:
                children = psutil.Process(proc.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return proc.returncode, True


def trial(exercise, harness, run, cache, isolation_mode, out, upstream, manifest, argv=None, batch=None):
    signature = fingerprint(manifest)
    path = out / "pairs" / f"r{run}" / exercise.lang / exercise.slug / (harness + ".json")
    if path.exists():
        old = read(path)
        if old.get("fingerprint") != signature:
            raise ValueError(f"Run settings differ at {path}. Use a separate results directory.")
        if old["complete"]:
            return old
    history = out / "logs" / f"r{run}" / exercise.key / harness
    prior = sorted(history.glob("*/attempt.json"))
    prior_502s = 0
    interrupted = []
    for attempt in prior:
        meta = read(attempt)
        if meta["fingerprint"] != signature:
            raise ValueError(f"Run settings differ at {attempt}")
        calls = request_rows(attempt.parent / "proxy.jsonl")
        prior_502s += sum(c.get("status") == 502 for c in calls)
        if (attempt.parent / "result.json").exists():
            row = read(attempt.parent / "result.json")
            atomic_json(path, row)
            return row
        if (attempt.parent / "session.json").exists():
            # The session ended and its workspace was saved, so it is final.
            row = read(attempt.parent / "session.json")
            with tempfile.TemporaryDirectory() as directory:
                tmp = Path(directory).resolve()
                tmp.chmod(0o711)
                shutil.unpack_archive(attempt.parent / "score-tree.tar.gz", tmp, filter="data")
                return score(row, tmp / exercise.slug, tmp, cache, attempt.parent, path, exercise.tests())
        if received_reply(attempt.parent, calls):
            # The runtime disconnected after a reply but before the session
            # ended and saved its workspace. That is an infrastructure failure.
            interrupted.append((meta, calls))
    if len(interrupted) >= INTERRUPTED_LIMIT:
        # A session that keeps taking its runtime down gets no further attempts.
        meta, calls = interrupted[-1]
        row = dict(meta, **metered_totals(calls), complete=True, crashed=True, status="interrupted",
                   attempts=len(prior), interrupted=len(interrupted), proxy_502=prior_502s, edited_tests=[],
                   score_exit=None, score_reason=f"Runtime disconnected in {len(interrupted)} attempts",
                   score_tail="", harness_malformed=None)
        row["pass"] = False
        last = max([row["started_at"], *(c["t"] + c["ms"]/1000 for c in calls)])
        row.update(ended_at=last, wall_s=round(last-row["started_at"], 3))
        atomic_json(path, row)
        return row
    start = time.monotonic()
    started_at = time.time()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory).resolve()
        tmp.chmod(0o711)
        work = tmp / "work" / exercise.slug
        exercise.prepare(work)
        for name in ("tmp", "home"):
            (tmp / name).mkdir()
        seed(work, cache, tmp / "tool-cache")
        run_id = uuid.uuid4().hex
        evidence = history / run_id
        meta = dict(exercise=exercise.key, lang=exercise.lang, slug=exercise.slug, harness=harness, run=run,
                    reference_tests=manifest["reference_tests"][exercise.key],
                    fingerprint=signature, batch=batch or run_id, started_at=started_at, isolation=isolation_mode,
                    logs=str(evidence.relative_to(out)))
        atomic_json(evidence / "attempt.json", meta)
        forced = proxy_forced(manifest.get("profile"))
        with metering_proxy(evidence / "proxy.jsonl", upstream, run_id, forced=forced) as port:
            spec = dict(harness=harness, task=exercise.prompt(work), test_cmd=detect_tests(work),
                        calls=CONFIG["calls"], command_seconds=CONFIG["command_seconds"],
                        work=str(work), scratch=str(tmp / "tool-cache"), cache=str(cache),
                        isolation=isolation_mode, counting=manifest["counting"],
                        proxy=f"http://127.0.0.1:{port}/r/{run_id}")
            for key in ("harness_config", "profile"):
                if key in manifest:
                    spec[key] = manifest[key]
            atomic_json(tmp / "spec.json", spec)
            rc, timed_out = session(argv or [sys.executable, "-P", "-m", "bench.harness"],
                                    tmp / "spec.json", cache, work, CONFIG["task_seconds"])
        outcome = read(tmp / "outcome.json") if (tmp / "outcome.json").exists() else {}
        calls = request_rows(evidence / "proxy.jsonl")
        wall = round(time.monotonic() - start, 3)
        status = "timeout" if timed_out else outcome.get("status", f"crash({rc})")
        complete = received_reply(evidence, calls)
        limit = None
        if status in {"LimitsExceeded", "max_calls"} or (evidence / "proxy.call-cap").exists():
            limit = "call_cap"
        elif status == "context_full" or any(context_error(c) for c in calls[-1:]):
            limit = "context_full"
        crashed = complete and not (limit or timed_out) and (
            rc != 0 or not outcome or status in {"model_error", "stream_error", "unknown", "error"}
            or status.startswith("pi_error"))
        row = dict(meta, **metered_totals(calls), attempts=len(prior)+1, interrupted=len(interrupted), complete=complete,
                   status=status, crashed=crashed, timed_out=timed_out, limit=limit, wall_s=wall, ended_at=started_at+wall,
                   proxy_502=prior_502s + sum(c.get("status") == 502 for c in calls),
                   harness_malformed=outcome.get("harness_malformed"))
        for name in ("harness.log", "trajectory.json", "events.jsonl", "spec.json", "harness.json"):
            if (tmp / name).exists():
                shutil.copyfile(tmp / name, evidence / name)
        if not complete:
            row.update(edited_tests=[], score_exit=None, score_reason="No model reply", score_tail="")
            row["pass"] = False
            atomic_json(path, row)
            return row
        # Publish the clean score input before running the scorer. On resume
        # the accepted session is immutable, even if its scorer never finished.
        clean = tmp / "score" / exercise.slug
        row["edited_tests"] = exercise.scoring_tree(work, clean)
        shutil.make_archive(str(evidence / "score-tree"), "gztar", clean.parent, clean.name)
        atomic_json(evidence / "session.json", row)
        return score(row, clean, tmp, cache, evidence, path, exercise.tests())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "smoke", "full"], default="check")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--vendor", type=Path, default=VENDOR)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--counting", choices=["llama.cpp", "portable"], default="llama.cpp")
    parser.add_argument("--server-record", type=Path)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--exercises", help="only these exercises: a file of lang/slug lines or a comma list")
    parser.add_argument("--harnesses", help="only these harnesses, comma-separated (default: all in config.json)")
    parser.add_argument("--harness-config", type=Path, help="Local Coder harness variant (.toml or .json)")
    parser.add_argument("--profile", help="Local Coder model profile: a built-in name or a .toml/.json file")
    args = parser.parse_args()
    try:
        only = parse_exercises(args.exercises)
        harnesses = chosen_harnesses(args.harnesses)
        variant = variant_settings(args.harness_config, args.profile)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    cache, out = args.cache.resolve(), args.out.resolve()
    mode = isolation(cache)
    dataset = catalog(args.vendor)
    if only is not None:
        try:
            select(dataset, "full", "1/1", only=only)
        except ValueError as error:
            parser.error(str(error))
    stamp = read(cache / "toolchains.json")
    baseline = dict(protocol=CONFIG, isolation=mode, toolchains=stamp)
    checks = out / "selfcheck"
    if args.mode == "check":
        rows = [selfcheck(e, cache, mode, checks, fingerprint(baseline))
                for e in select(dataset, "full", args.shard, only=only)]
        bad = [r for r in rows if not r["ok"]]
        current = [r for path in sorted((checks/"checks").glob("*/*.json"))
                   if (r := read(path))["fingerprint"] == fingerprint(baseline)]
        atomic_json(checks / ("report-"+args.shard.replace("/", "-")+".json"),
                    dict(expected=len(dataset), covered=len(current), verified=sum(r["ok"] for r in current),
                         exceptions=[r for r in current if not r["ok"]], exercises=[r["exercise"] for r in current]))
        print(json.dumps(dict(checked=len(rows), ok=len(rows)-len(bad), exceptions=[r["exercise"] for r in bad])))
        return
    if not CONFIG["coder_snapshot"]:
        parser.error("Freeze the coder snapshot before starting a benchmark.")
    server = read(args.server_record) if args.server_record else {"parallel": 1, "server": args.base_url}
    missing = [e.key for e in dataset if not (checks / "checks" / (e.key+".json")).exists()]
    if missing:
        parser.error(f"Self-check records missing for {len(missing)} exercises.")
    reference_tests, exceptions = {}, {}
    for e in dataset:
        check = read(checks / "checks" / (e.key+".json"))
        if check["fingerprint"] != fingerprint(baseline):
            parser.error(f"Stale self-check for {e.key}")
        if check["ok"]:
            reference_tests[e.key] = check["reference"]["tests_run"]
        else:
            exceptions[e.key] = check["exception"]
    manifest = dict(**baseline, counting=args.counting, server=server,
                    reference_tests=reference_tests, exceptions=exceptions, **variant)
    target = out / args.mode
    metadata = target / "config.json"
    if metadata.exists():
        if read(metadata) != manifest:
            parser.error("The saved configuration differs. Choose another output folder.")
    else:
        atomic_json(metadata, manifest)
    selected = select(dataset, args.mode, args.shard, exceptions, only=only)
    jobs = [(e, h) for e in selected if e.key not in exceptions for h in harnesses]
    batch = uuid.uuid4().hex
    def one(job):
        e, h = job
        row = trial(e, h, args.run, cache, mode, target, args.base_url, manifest, batch=batch)
        print(f'{e.key} {h}: {row["status"]}, score={row["pass"]}, complete={row["complete"]}', flush=True)
        return row["complete"]
    with ThreadPoolExecutor(max_workers=server["parallel"]) as pool:
        finished = list(pool.map(one, jobs))
    if not all(finished):
        raise SystemExit("Incomplete sessions saved. Inspect their logs and resume the same shard.")


if __name__ == "__main__":
    main()
