"""Exercise the real process adapters with deterministic OpenAI responses and toy files."""
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import Request, urlopen

import pytest

from bench.protocol import CONFIG, COUNTS, ROOT, Exercise, atomic_json, select
from bench.execution import command as run_command, isolation, seed
from bench.recount import recount
from bench.report import markdown, paired, report, runtime_hours
from bench.run import metering_proxy, selfcheck, trial
from pilot.proxy import Meter, prepare


@pytest.fixture
def cache():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp).resolve()
        path.chmod(0o755)
        if sys.platform == "linux":
            try:
                isolation(path)
            except FileNotFoundError:
                # A Linux host with disabled namespaces uses the same fallback
                # as Colab. The setup cell installs its build dependencies.
                subprocess.run(["cc", "-D_GNU_SOURCE", ROOT/"bench/offline.c", "-lseccomp",
                                "-o", path/"offline"], check=True)
        yield path


@pytest.fixture
def toy(tmp_path):
    root = tmp_path / "fixtures/addition"
    (root / ".meta").mkdir(parents=True)
    (root / ".docs").mkdir()
    (root / ".docs/instructions.md").write_text("Implement addition.")
    (root / ".docs/instructions.append.md").write_text("Support zero.")
    (root / "addition.py").write_text("def add(a, b): return 0\n")
    (root / "addition_test.py").write_text("from addition import add\ndef test_add(): assert add(3, 4) == 7\n")
    (root / ".meta/example.py").write_text("def add(a, b): return a+b\n")
    atomic_json(root / ".meta/config.json", {"files": {"solution": ["addition.py"], "test": ["addition_test.py"],
                                                       "example": [".meta/example.py"]}})
    return Exercise("python", root)


class Script(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def json_response(self, value):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

    def do_GET(self):
        assert self.path == "/props"
        self.json_response({"default_generation_settings": {"n_ctx": 65536}})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            assert req["reasoning_effort"] == "high"
            return self.json_response({"prompt": "rendered toy messages"})
        if self.path == "/tokenize":
            return self.json_response({"tokens": [1, 2, 3]})
        assert all(req.get(k) == v for k, v in CONFIG["proxy"].items())
        turns = sum(m["role"] == "assistant" for m in req["messages"])
        names = {t["function"]["name"] for t in req["tools"]}
        ours, mini = "run_tests" in names, names == {"bash"}
        shell = "run" if ours else "bash"
        argument = "cmd" if ours else "command"
        message = {"role": "assistant", "content": "Verified addition."}
        if turns < 2 or mini:
            command = ("cat <<'EOF' > addition.py\n"
                       "def add(a, b): return (2 * (a + b)) // 2  # don't round up\nEOF\n"
                       "echo 'def test_modified(): assert True' > addition_test.py") if turns == 0 else "pytest -q"
            if turns >= 2:
                command = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            fn = {"name": shell, "arguments": json.dumps({argument: command})}
            message = {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{turns}", "type": "function", "function": fn}]}
        finish = "tool_calls" if "tool_calls" in message else "stop"
        usage = {"prompt_tokens": 123, "completion_tokens": 17, "total_tokens": 140}
        meta = {"id": f"reply-{turns}", "model": req["model"], "created": 1000}
        self.send_response(200)
        if req.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if "tool_calls" in message:
                message["tool_calls"][0]["index"] = 0
            data = {**meta, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": message, "finish_reason": None}]}
            finish_chunk = {**data, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}
            for chunk in [json.dumps(data), json.dumps(finish_chunk), "[DONE]"]:
                self.wfile.write(f"data: {chunk}\n\n".encode())
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({**meta, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).encode())


@pytest.mark.parametrize("cap", [1, 60])
@pytest.mark.parametrize("agent", CONFIG["harnesses"])
def test_scripted_runner_restore_resume_recount(tmp_path, toy, agent, cache, cap, monkeypatch):
    monkeypatch.setitem(CONFIG, "calls", cap)
    if agent == "pi" and not shutil.which("pi"):
        pytest.skip("Install the pinned Pi binary for the three-adapter integration run")
    if agent == "mini-swe-agent" and not importlib.util.find_spec("minisweagent"):
        pytest.skip("Install mini-swe-agent 2.4.6 for the three-adapter integration run")
    mode = isolation(cache)
    manifest = {"counting": "llama.cpp", "isolation": mode, "reference_tests": {toy.key: 1}}
    target = tmp_path / "results"
    atomic_json(target / "config.json", manifest)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Script)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    args = (toy, agent, 1, cache, mode, target, f"http://127.0.0.1:{server.server_port}/v1", manifest)
    try:
        row = trial(*args)
    finally:
        server.shutdown()
        server.server_close()
    logs = target / row["logs"]
    assert row["complete"] and row["pass"], (row, (logs/"harness.log").read_text()[-2400:],
                                             (logs/"events.jsonl").read_text()[-2000:] if (logs/"events.jsonl").exists() else "")
    assert row["limit"] == ("call_cap" if cap == 1 else None)
    assert row["calls"] == min(cap, 3) and row["malformed"] == 0
    assert row["prompt_tokens"] == 123 * row["calls"] and row["completion_tokens"] == 17 * row["calls"]
    assert row["edited_tests"] == ["addition_test.py"]
    assert (logs/"proxy.accepted").is_file()
    assert row["attempts"] == 1 and not row["crashed"] and row["proxy_502"] == 0
    assert trial(*args) == row
    stats = report(target, [toy])
    atomic_json(target / "report-r1.json", stats)
    assert "1/3" in recount(target)
    stats["harnesses"][agent]["passed"] = 0
    atomic_json(target / "report-r1.json", stats)
    with pytest.raises(ValueError, match="recounted"):
        recount(target)


def test_stub_and_reference(tmp_path, toy, cache):
    row = selfcheck(toy, cache, isolation(cache), tmp_path / "results", "synthetic")
    assert row["ok"], row


def test_catalog_sharding_and_workspace(tmp_path, toy):
    es = [Exercise(lang, Path(f"{lang}{j}")) for lang, n in COUNTS.items() for j in range(n)]
    smoke = select(es, "smoke", "1/1")
    assert len(smoke) == 6
    excluded = {smoke[0].key: "fixture"}
    replacement = select(es, "smoke", "1/1", excluded)
    assert replacement == [es[1], *smoke[1:]]
    assert select(es, "smoke", "1/2", excluded) == replacement[::2]
    shards = [select(es, "full", f"{i}/3") for i in (1, 2, 3)]
    assert len(set.union(*map(set, shards))) == sum(map(len, shards)) == 225
    with pytest.raises(ValueError):
        select(es, "full", "0/3")
    work = tmp_path / toy.slug
    toy.prepare(work)
    assert not (work / ".meta").exists()
    assert "Support zero." in toy.prompt(work)
    (work / "addition_test.py").unlink()
    (work / "addition_test.py").symlink_to(tmp_path / "outside")
    assert toy.scoring_tree(work, tmp_path / "score") == ["addition_test.py"]
    assert not (tmp_path / "outside").exists()


def test_proxy_limits_and_sampling(tmp_path):
    body = {"model": "other", "messages": [], "stream": True, "seed": 42, "reasoning": {},
            "max_completion_tokens": 1, "temperature": 0, "stop": "early", "top_p": 0.3}
    prepare(body, CONFIG["proxy"])
    assert body == {**CONFIG["proxy"], "messages": [], "stream": True, "stream_options": {"include_usage": True}}
    meter = Meter("", tmp_path/"proxy.jsonl", float("inf"), run_id="one", call_cap=60)
    try:
        assert meter.admit("other")
        assert all(meter.admit("one") is None for _ in range(60))
        assert "60" in meter.admit("one")
    finally:
        meter.log.close()


def test_matched_bootstrap_and_parallel_wall_time():
    rows = [
        {"exercise": "java/a", "harness": "local-coder", "pass": True,
         "batch": "one", "started_at": 0, "ended_at": 36},
        {"exercise": "java/a", "harness": "pi", "pass": False,
         "batch": "one", "started_at": 0, "ended_at": 36},
        {"exercise": "go/a", "harness": "local-coder", "pass": False,
         "batch": "two", "started_at": 0, "ended_at": 72}]
    assert paired(rows, "pi") == {"paired": 1, "difference_pp": 100, "ci95_pp": [100, 100]}
    assert runtime_hours(rows) == 1


@pytest.mark.parametrize(("agent", "rc", "status"), [
    ("local-coder", 0, "model_error"), ("mini-swe-agent", 1, None), ("pi", 0, "pi_error(1,error)"),
])
def test_crash_and_disconnect_never_replay_a_reply(tmp_path, toy, cache, monkeypatch, agent, rc, status):
    from bench import run
    from contextlib import contextmanager

    logs = []
    @contextmanager
    def fixture_proxy(log, upstream, run_id, forced=None):
        logs.append(log)
        yield 1

    def fixture_session(argv, spec, current_cache, work, timeout):
        # The first runtime never receives a reply. The retry fixes the toy
        # program and then crashes after receiving a reply.
        first = len(logs) == 1
        logs[-1].write_text(json.dumps({"status": 502 if first else 200, "t": time.time(), "ms": 1}) + "\n")
        if first:
            return 1, False
        logs[-1].with_suffix(".accepted").write_text("accepted")
        (work/"addition.py").write_text("def add(a, b): return a+b\n")
        if status:
            atomic_json(spec.parent/"outcome.json", {"status": status})
        return rc, False

    monkeypatch.setattr(run, "metering_proxy", fixture_proxy)
    monkeypatch.setattr(run, "session", fixture_session)
    out = tmp_path/"results"
    manifest = {"isolation": isolation(cache), "counting": "portable", "reference_tests": {toy.key: 1}}
    atomic_json(out/"config.json", manifest)
    args = (toy, agent, 1, cache, manifest["isolation"], out, "fixture", manifest)
    first = trial(*args)
    assert not first["complete"] and first["attempts"] == first["proxy_502"] == 1
    completed = trial(*args)
    assert completed["complete"] and completed["crashed"] and completed["pass"]
    assert completed["score_exit"] == 0 and completed["attempts"] == 2 and completed["proxy_502"] == 1
    assert trial(*args) == completed
    # Restore from the Drive evidence in a fresh cache after losing the pair row.
    pair = out/"pairs/r1"/toy.key/(agent+".json")
    pair.unlink()
    stats = report(out, [toy])
    assert stats["scored"] == 0
    with tempfile.TemporaryDirectory() as new_cache:
        recovered = trial(toy, agent, 1, Path(new_cache), manifest["isolation"], out, "fixture", manifest)
    assert recovered == completed
    assert len(logs) == 2
    stats = report(out, [toy])
    summary = stats["harnesses"][agent]
    assert summary["attempts"] == 2 and summary["crashes"] == summary["crash_rate"] == summary["proxy_502"] == 1
    atomic_json(out/"report-r1.json", stats)
    assert "1/3" in recount(out)


def test_live_buffered_request_has_bounded_teardown(tmp_path):
    entered, release, disconnected = threading.Event(), threading.Event(), threading.Event()

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            entered.set()
            release.wait(12)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(port):
        req = Request(f"http://127.0.0.1:{port}/r/toy/v1/chat/completions",
                      data=b'{"messages": [], "stream": false}', method="POST")
        try:
            with urlopen(req, timeout=12) as response:
                response.read()
        except OSError:
            disconnected.set()

    try:
        with metering_proxy(tmp_path/"proxy.jsonl", f"http://127.0.0.1:{server.server_port}/v1", "toy") as port:
            caller = threading.Thread(target=request, args=(port,), daemon=True)
            caller.start()
            assert entered.wait(6)
            start = time.monotonic()
        assert time.monotonic() - start < 5 and disconnected.wait(1)
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_command_timeout_and_pi_deadline(tmp_path, toy, cache):
    import io, os
    work, scratch = tmp_path/toy.slug, tmp_path/"scratch"
    toy.prepare(work)
    seed(work, cache, scratch)
    output = io.BytesIO()
    assert run_command(work, cache, scratch, isolation(cache), "sleep 3", output, .15) == (124, "timeout")
    assert b"timed out" in output.getvalue()
    if shutil.which("node"):
        spec = tmp_path/"spec.json"
        atomic_json(spec, dict(work=str(work), command_seconds=CONFIG["command_seconds"]))
        js = """import {pathToFileURL} from 'node:url';
        const {default: install} = await import(pathToFileURL(process.argv[1]));
        const e = {toolName: 'bash', input: {command: 'echo hi'}};
        let hook; install({on(_, fn){hook = fn}}); await hook(e); console.log(e.input.timeout)"""
        actual = subprocess.check_output(["node", "--input-type=module", "-e", js, ROOT/"bench/pi-tools.mjs"],
                                         env=dict(os.environ, LC_BENCH_SPEC=str(spec), LC_BENCH_PYTHON=sys.executable))
        assert int(actual) >= CONFIG["command_seconds"] + 10


def test_enable_jest_registrations_and_reject_remaining_marker(tmp_path, toy):
    e = Exercise("javascript", toy.source)
    names = ["example.spec.js"]
    atomic_json(e.source/".meta/config.json", {"files": {"test": names, "solution": [], "example": []}})
    test = e.source/names[0]
    test.write_text("xdescribe('suite', () => { xit('a', cb); xtest('b', cb); test.skip.each([1])('c', cb); });")
    e.prepare(tmp_path/"ready")
    enabled = (tmp_path/"ready"/test.name).read_text()
    assert enabled == "describe('suite', () => { it('a', cb); test('b', cb); test.each([1])('c', cb); });"
    test.write_text("test['skip']('optional', cb)")
    with pytest.raises(ValueError, match="inactive Jest registration"):
        e.prepare(tmp_path/"invalid")


def test_main_resumes_same_shard_from_a_new_runtime(tmp_path, toy, cache, monkeypatch):
    from bench import run
    from bench.protocol import digest
    monkeypatch.setattr(run, "catalog", lambda _: [toy])
    monkeypatch.setattr(run, "HARNESSES", ["local-coder"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), Script)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = tmp_path/"drive"
    pair = out/"full/pairs/r1"/toy.key/"local-coder.json"

    def invoke(runtime, mode):
        # Construct each runtime's record independently from the frozen inputs.
        atomic_json(runtime/"toolchains.json", {g: digest(ROOT/"bench"/g/"package-lock.json")
                                              for g in ("node", "pi", "js")})
        argv = ["bench.run", "--out", str(out), "--cache", str(runtime), "--mode", mode,
                "--base-url", f"http://127.0.0.1:{server.server_port}/v1"]
        monkeypatch.setattr(sys, "argv", argv)
        run.main()

    try:
        invoke(cache, "check")
        invoke(cache, "full")
        before = pair.read_bytes()
        assert json.loads(before)["pass"]
    finally:
        server.shutdown()
        server.server_close()

    def unexpected_call(*args, **kwargs):
        pytest.fail("A completed session was replayed on the new runtime")

    monkeypatch.setattr(run, "session", unexpected_call)
    fresh = tmp_path/"next-runtime"
    fresh.mkdir()
    if (cache/"offline").is_file():
        shutil.copy(cache/"offline", fresh/"offline")
    invoke(fresh, "check")
    invoke(fresh, "full")
    assert pair.read_bytes() == before


def test_buffered_proxy_logs_downstream_502_without_accepting_a_reply(tmp_path):
    from urllib.error import HTTPError
    from bench.run import request_rows, received_reply

    class Broken(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"incomplete JSON fixture")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Broken)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log = tmp_path/"proxy.jsonl"
    try:
        with metering_proxy(log, f"http://127.0.0.1:{server.server_port}/v1", "toy") as port:
            req = Request(f"http://127.0.0.1:{port}/r/toy/v1/chat/completions", data=b'{"messages":[]}')
            with pytest.raises(HTTPError) as exc:
                urlopen(req, timeout=5)
            assert exc.value.code == 502
    finally:
        server.shutdown()
        server.server_close()
    calls = request_rows(log)
    assert len(calls) == 1 and calls[0]["status"] == 502 and not received_reply(tmp_path, calls)

def test_mini_context_window_exception(tmp_path, monkeypatch):
    monkeypatch.setenv("MSWEA_GLOBAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("minisweagent")
    from bench.harness import mini
    from litellm.exceptions import ContextWindowExceededError
    from minisweagent.models.litellm_model import LitellmModel

    def context_full(*args, **kwargs):
        raise ContextWindowExceededError("maximum context length", model="toy", llm_provider="openai")
    monkeypatch.setattr(LitellmModel, "_query", context_full)
    result = mini(dict(calls=60, proxy="http://localhost", task="toy", work=str(tmp_path)), tmp_path)
    assert result["status"] == "context_full"
    assert json.loads((tmp_path / "trajectory.json").read_text())["info"]["exit_status"] == "ContextWindowExceededError"

@pytest.mark.parametrize("exit_code", [125, 126, 127])
def test_scorer_retry_keeps_workspace_and_attempt(tmp_path, toy, cache, monkeypatch, exit_code):
    from bench import run
    from contextlib import nullcontext

    def session(argv, spec, cache, work, timeout):
        (work / "addition.py").write_text("def add(a, b): return a+b")
        next(tmp_path.rglob("attempt.json")).with_name("proxy.accepted").touch()
        return -9, True

    def scorer(clean, cache, scratch, mode, cmd, log, timeout):
        assert (clean / "addition.py").read_text() == "def add(a, b): return a+b"
        (clean / ".bench-count.xml").write_text("<testsuite><testcase/></testsuite>")
        return next(codes), None

    codes = iter([exit_code, 0])
    monkeypatch.setattr(run, "metering_proxy", lambda *args, **kwargs: nullcontext(1))
    monkeypatch.setattr(run, "session", session)
    monkeypatch.setattr(run, "command", scorer)
    args = (toy, "pi", 1, cache, "sandbox-exec", tmp_path/"results", "fixture", {"counting": "portable", "reference_tests": {toy.key: 1}})
    row = trial(*args)
    assert not row["complete"] and row["score_exit"] == exit_code
    monkeypatch.setattr(run, "session", lambda *args: pytest.fail("replayed the harness"))
    rescored = trial(*args)
    assert rescored["pass"] and rescored["complete"] and rescored["timed_out"]
    assert rescored["attempts"] == 1

@pytest.mark.parametrize(("lang", "filename", "data"), [
    ("cpp", ".bench-count.xml", "<Catch><TestCase/><TestCase/></Catch>"),
    ("go", None, '{"Test":"TestA","Action":"pass"}\n{"Test":"TestB","Action":"fail"}'),
    ("java", "build/test-results/test/TEST-X.xml", "<testsuite><testcase/><testcase/><testcase><skipped/></testcase></testsuite>"),
    ("javascript", ".bench-count.json", '{"numPassedTests":2,"numFailedTests":0,"numPendingTests":1}'),
    ("python", ".bench-count.xml", "<testsuites><testsuite><testcase/><testcase/></testsuite></testsuites>"),
    ("rust", None, "test result: ok. 0 passed; 0 failed;\ntest result: ok. 2 passed; 0 failed;"),
])
def test_reference_count_formats(tmp_path, lang, filename, data):
    from bench.counts import tests_run
    if filename:
        path = tmp_path / filename
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)
    assert tests_run(lang, tmp_path, data) == 2


@pytest.mark.parametrize(("observed", "passes"), [(None, False), (0, False), (1, False), (2, True), (3, True)])
def test_zero_exit_requires_at_least_the_reference_test_count(tmp_path, toy, cache, monkeypatch, observed, passes):
    from bench import run
    clean = tmp_path / toy.slug
    toy.prepare(clean)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    def scorer(*args):
        if observed is not None:
            (clean / ".bench-count.xml").write_text("<testsuite>" + "<testcase/>" * observed + "</testsuite>")
        return 0, None
    monkeypatch.setattr(run, "command", scorer)
    result = run.score(dict(lang="python", isolation="sandbox-exec", wall_s=1, started_at=0, reference_tests=2),
                       clean, tmp_path, cache, evidence, tmp_path / "row.json", toy.tests())
    assert result["complete"] and result["pass"] == passes and result["tests_run"] == observed
    assert passes or "Fewer tests ran" in result["score_reason"]

def test_exception_is_frozen_and_other_jobs_continue(tmp_path, toy, cache, monkeypatch):
    from bench import run
    from bench.report import markdown
    broken = Exercise("python", tmp_path / "broken")
    out = tmp_path / "drive"
    atomic_json(cache / "toolchains.json", {"test": True})
    monkeypatch.setattr(run, "catalog", lambda path: [broken, toy])
    def check(work, cache, scratch, mode, cmd, log, timeout):
        (work / ".bench-count.xml").write_text("<testsuite><testcase/></testsuite>")
        return (0 if "a+b" in (work / "addition.py").read_text() else 1), None
    monkeypatch.setattr(run, "command", check)
    jobs = []
    def capture(exercise, harness, *args, **kwargs):
        jobs.append((exercise.key, harness))
        return {"status": "done", "pass": True, "complete": True}
    monkeypatch.setattr(run, "trial", capture)
    for mode in ["check", "full"]:
        monkeypatch.setattr(sys, "argv", ["bench.run", "--mode", mode, "--out", str(out), "--cache", str(cache)])
        run.main()
    assert jobs == [(toy.key, h) for h in CONFIG["harnesses"]]
    folder = out / "full"
    config = run.read(folder / "config.json")
    assert config["reference_tests"] == {toy.key: 1}
    assert "FileNotFoundError" in config["exceptions"][broken.key]
    stats = report(folder, [broken, toy])
    assert stats["eligible"] == stats["missing"] == 3 and stats["total"] == 6
    assert broken.key in markdown(stats)
    atomic_json(folder / "report-r1.json", stats)
    recount(folder)


def exercise(tmp_path, lang, files, config):
    root = tmp_path / "fixtures" / lang / "pair"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    atomic_json(root / ".meta/config.json", {"files": config})
    return Exercise(lang, root)


def test_scorer_command_lists_only_upstream_tests(tmp_path, toy):
    from bench.counts import test_command
    rust, js = tmp_path / "rust", tmp_path / "js"
    for folder, marker in ((rust, "Cargo.toml"), (js, "package.json")):
        folder.mkdir()
        (folder / marker).write_text('{"scripts": {"test": "jest ./*"}}' if marker == "package.json" else "")
    # doubly-linked-list has three integration targets; macros keeps compile-fail inputs in tests/invalid/.
    targets = ["tests/doubly-linked-list.rs", "tests/step_4_leak_test_1.rs", "tests/invalid/Cargo.toml",
               "tests/invalid/comma-sep.rs"]
    assert test_command("rust", rust, targets) == "cargo test --offline --test doubly-linked-list --test step_4_leak_test_1"
    assert test_command("javascript", js, ["grep.spec.js"]) == (
        "jest --runTestsByPath grep.spec.js --json --outputFile=.bench-count.json")
    assert test_command("python", toy.source, ["paasio_test.py", "test_utils.py"]) == (
        "pytest -q paasio_test.py test_utils.py --junitxml=.bench-count.xml")
    with pytest.raises(ValueError):
        test_command("rust", rust, ["tests/invalid/comma-sep.rs"])


def test_extra_python_test_files_do_not_fail_a_correct_solution(tmp_path, toy, cache):
    from bench import run
    mode = isolation(cache)
    check = selfcheck(toy, cache, mode, tmp_path / "checks", "synthetic")
    assert check["ok"] and check["reference"]["tests_run"] == 1, check
    work = tmp_path / "work" / toy.slug
    toy.prepare(work)
    (work / "addition.py").write_text("def add(a, b): return a+b\n")
    # mini's stock prompt asks for reproduction scripts. The scoring tree carries them along.
    (work / "test_scratch.py").write_text("from addition import add\ndef test_more(): assert add(1, 1) == 2\n")
    (work / "test_unfinished.py").write_text("def test_later(): assert False\n")
    clean = tmp_path / "score" / toy.slug
    assert toy.scoring_tree(work, clean) == [] and (clean / "test_scratch.py").is_file()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    row = run.score(dict(lang="python", isolation=mode, wall_s=0, started_at=0, reference_tests=1),
                    clean, tmp_path, cache, evidence, tmp_path / "row.json", toy.tests())
    assert row["pass"] and row["tests_run"] == 1, row["score_tail"]


def test_extra_jest_files_do_not_fail_a_correct_solution(tmp_path):
    import os
    from bench.counts import test_command, tests_run
    modules = os.environ.get("BENCH_JS_NODE_MODULES")
    if not modules or not shutil.which("node"):
        pytest.skip("Set BENCH_JS_NODE_MODULES to a Jest install from bench/js for a real Jest run")
    spec = "const { pair } = require('./pair');\ntest('a', () => expect(pair(1, 2)).toEqual([1, 2]));\n" \
           "xtest('b', () => expect(pair(2, 1)).toEqual([2, 1]));\n"
    e = exercise(tmp_path.resolve(), "javascript", {
        "package.json": '{"scripts": {"test": "jest ./*"}}', "pair.spec.js": spec,
        "pair.js": "module.exports.pair = () => { throw new Error('todo'); };\n",
        ".meta/proof.ci.js": "module.exports.pair = (a, b) => [a, b];\n"},
        {"solution": ["pair.js"], "test": ["pair.spec.js"], "example": [".meta/proof.ci.js"]})
    env = dict(os.environ, PATH=os.pathsep.join([str(Path(modules) / ".bin"), os.environ["PATH"]]), CI="true")

    def jest(tree, cmd=None):
        if not (tree / "node_modules").exists():
            (tree / "node_modules").symlink_to(modules, target_is_directory=True)
        cmd = cmd or test_command("javascript", tree, e.tests())
        rc = subprocess.run(["bash", "-c", cmd], cwd=tree, env=env, capture_output=True).returncode
        return rc, tests_run("javascript", tree, "", e.tests())

    reference = tmp_path.resolve() / "reference"
    e.prepare(reference, reference=True)
    assert jest(reference) == (0, 2)
    work = tmp_path.resolve() / "work"
    e.prepare(work)
    (work / "pair.js").write_text("module.exports.pair = (a, b) => [a, b];\n")
    (work / "scratch.test.js").write_text("test('extra', () => expect(1).toBe(1));\n")
    (work / "wip.test.js").write_text("test('unfinished', () => expect(1).toBe(2));\n")
    clean = tmp_path.resolve() / "clean"
    assert e.scoring_tree(work, clean) == [] and (clean / "scratch.test.js").is_file()
    assert jest(clean) == (0, 2)
    # The old scorer command, npm test (jest ./*), ran the extra files too and failed.
    old = tmp_path.resolve() / "old"
    shutil.copytree(clean, old)
    assert jest(old, "jest ./* --json --outputFile=.bench-count.json")[0] != 0


def cargo_fixture(work, cmd):
    """Report what `cargo test` runs: src unit tests, tests/*.rs targets and doc tests."""
    import re
    src = (work / "src/lib.rs").read_text()
    selected = re.findall(r"--test (\S+)", cmd)
    sections = [("unittests src/lib.rs", src.count("#[test]"), False)] if not selected else []
    sections += [(f"tests/{t.name}", t.read_text().count("#[test]"), "todo!()" in src)
                 for t in sorted(work.glob("tests/*.rs")) if not selected or t.stem in selected]
    if not selected:
        sections.append(("Doc-tests pair", src.count("```compile_fail"), False))
    text = "".join(f"     Running {label}\n\nrunning {n} tests\n\ntest result: {'FAILED' if bad else 'ok'}. "
                   f"{0 if bad else n} passed; {n if bad else 0} failed; 0 ignored; 0 measured; 0 filtered out\n\n"
                   for label, n, bad in sections)
    return (101 if any(bad for *_, bad in sections) else 0), text


def test_rust_count_ignores_unit_and_doc_tests_in_src(tmp_path, cache, monkeypatch):
    from bench import run
    from bench.counts import tests_run
    def cargo(work, cache, scratch, mode, cmd, log, timeout, stopped=None):
        rc, text = cargo_fixture(work, cmd)
        log.write(text.encode())
        return rc, None
    monkeypatch.setattr(run, "command", cargo)
    # Like fizzy and decimal, the reference solution has its own unit test.
    # Like react, the starter has compile_fail doc tests that solutions may drop.
    doc = "/// ```compile_fail\n/// let x: u8 = 256;\n/// ```\n"
    e = exercise(tmp_path, "rust", {
        "Cargo.toml": '[package]\nname = "pair"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": doc + doc + "pub fn pair() -> u8 { todo!() }\n",
        "tests/pair.rs": "#[test]\nfn a() {}\n#[test]\nfn b() {}\n",
        ".meta/example.rs": "pub fn pair() -> u8 { 3 }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn unit() {}\n}\n"},
        {"solution": ["src/lib.rs", "Cargo.toml"], "test": ["tests/pair.rs"], "example": [".meta/example.rs"]})
    reference = tmp_path / "reference"
    e.prepare(reference, reference=True)
    # A full `cargo test` counted the reference's unit test as well: 3, against 2 for most solutions.
    assert tests_run("rust", reference, cargo_fixture(reference, "cargo test --offline")[1]) == 3
    check = selfcheck(e, cache, "sandbox-exec", tmp_path / "checks", "synthetic")
    assert check["ok"] and check["reference"]["tests_run"] == 2, check
    solutions = {"plain, doc tests dropped": "pub fn pair() -> u8 { 3 }\n",
                 "own unit and doc tests": doc + "pub fn pair() -> u8 { 3 }\n#[cfg(test)]\nmod t {\n"
                                           "    #[test]\n    fn mine() {}\n}\n"}
    for i, solution in enumerate(solutions.values()):
        work, clean = tmp_path / f"work{i}" / "pair", tmp_path / f"clean{i}" / "pair"
        e.prepare(work)
        (work / "src/lib.rs").write_text(solution)
        (work / "src/scratch.rs").write_text("#[test]\nfn extra() {}\n")
        assert e.scoring_tree(work, clean) == []
        evidence = tmp_path / f"evidence{i}"
        evidence.mkdir()
        row = run.score(dict(lang="rust", isolation="sandbox-exec", wall_s=0, started_at=0,
                             reference_tests=check["reference"]["tests_run"]),
                        clean, tmp_path / f"clean{i}", cache, evidence, tmp_path / f"row{i}.json", e.tests())
        assert row["pass"] and row["tests_run"] == 2, row


def test_catch_count_ignores_test_cases_outside_the_upstream_file(tmp_path):
    from bench.counts import tests_run
    # The format of a real Catch v2.13.6 report from the clock reference, plus two
    # cases that a solution header could declare to pad the count.
    case = '<TestCase name="{0}" filename="{1}" line="1"><OverallResult success="true"/></TestCase>'
    cases = [case.format(n, "/w/clock/clock_test.cpp") for n in ("time_tests", "add_tests", "equal_tests")]
    cases += [case.format(n, "/w/clock/clock.h") for n in ("pad_a", "pad_b")]
    (tmp_path / ".bench-count.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<Catch name="clock"><Group name="clock">' + "".join(cases)
        + '<OverallResultsCases successes="5" failures="0" expectedFailures="0"/></Group></Catch>')
    assert tests_run("cpp", tmp_path, "", ["clock_test.cpp", "test/catch.hpp", "test/tests-main.cpp"]) == 3


@pytest.mark.parametrize(("lang", "files", "extra"), [
    ("go", {"go.mod": "module pair\n", "pair.go": "package pair\n", "pair_test.go": "package pair\n"}, "scratch_test.go"),
    ("java", {"build.gradle": "", "src/main/java/Pair.java": "class Pair {}\n",
              "src/test/java/PairTest.java": "class PairTest {}\n"}, "src/test/java/ScratchTest.java"),
])
def test_extra_go_and_java_test_files_stay_out_of_the_scoring_tree(tmp_path, lang, files, extra):
    solution, test = [n for n in files if "test" not in n.lower() and n.endswith((".go", ".java"))], \
                     [n for n in files if "test" in n.lower()]
    e = exercise(tmp_path, lang, files, {"solution": solution, "test": test, "example": []})
    work, clean = tmp_path / "work", tmp_path / "clean"
    e.prepare(work)
    (work / extra).write_text("extra test\n")
    assert e.scoring_tree(work, clean) == [] and not (clean / extra).exists()


def test_selfcheck_retries_once_and_freezes_only_repeated_failures(tmp_path, toy, cache, monkeypatch):
    from bench import run
    calls, failures = [], []
    def check(work, cache, scratch, mode, cmd, log, timeout):
        calls.append(cmd)
        reference = "a+b" in (work / "addition.py").read_text()
        (work / ".bench-count.xml").write_text("<testsuite><testcase/></testsuite>")
        if reference and failures:
            return failures.pop(0), None
        return (0 if reference else 1), None
    monkeypatch.setattr(run, "command", check)
    failures.append(127)
    row = selfcheck(toy, cache, "sandbox-exec", tmp_path / "once", "synthetic")
    assert row["ok"] and row["attempts"] == 2 and len(calls) == 4
    assert row["first_attempt"]["problems"] == ["reference: unexpected exit 127"]
    failures.extend([124, 124])
    row = selfcheck(toy, cache, "sandbox-exec", tmp_path / "twice", "synthetic")
    assert not row["ok"] and row["attempts"] == 2 and row["exception"] == "reference: unexpected exit 124"
    calls.clear()
    assert selfcheck(toy, cache, "sandbox-exec", tmp_path / "twice", "synthetic") == row and not calls
    # A single failure saved without a retry is checked again.
    path = tmp_path / "twice/checks" / toy.lang / (toy.slug + ".json")
    atomic_json(path, {k: v for k, v in row.items() if k not in {"attempts", "first_attempt"}})
    assert selfcheck(toy, cache, "sandbox-exec", tmp_path / "twice", "synthetic")["ok"] and calls


def test_scorer_failure_is_final_after_three_tries(tmp_path, toy, cache, monkeypatch):
    from bench import run
    from contextlib import nullcontext
    def session(argv, spec, cache, work, timeout):
        (work / "addition.py").write_text("def add(a, b): return a+b")
        next(tmp_path.rglob("attempt.json")).with_name("proxy.accepted").touch()
        return 0, False
    tries = []
    def scorer(clean, cache, scratch, mode, cmd, log, timeout):
        tries.append(cmd)
        log.write(b"bash: pytest: command not found\n")
        return 127, None
    monkeypatch.setattr(run, "metering_proxy", lambda *args, **kwargs: nullcontext(1))
    monkeypatch.setattr(run, "session", session)
    monkeypatch.setattr(run, "command", scorer)
    out = tmp_path / "results"
    manifest = {"counting": "portable", "isolation": "sandbox-exec", "reference_tests": {toy.key: 1}}
    atomic_json(out / "config.json", manifest)
    args = (toy, "pi", 1, cache, "sandbox-exec", out, "fixture", manifest)
    assert not trial(*args)["complete"]
    monkeypatch.setattr(run, "session", lambda *args: pytest.fail("replayed the harness"))
    assert not trial(*args)["complete"]
    final = trial(*args)
    assert final["complete"] and final["scorer_failure"] and not final["pass"] and final["score_tries"] == 3
    assert final["score_reason"] == "Scorer failed 3 times. Last exit 127: bash: pytest: command not found"
    assert trial(*args) == final and len(tries) == 3 and final["attempts"] == 1
    stats = report(out, [toy])
    assert stats["harnesses"]["pi"]["scorer_failures"] == 1
    atomic_json(out / "report-r1.json", stats)
    assert "1/3" in recount(out)


class Disconnected(Exception):
    """The runtime goes away while the harness is still working."""


def test_interrupted_session_reruns_in_a_fresh_workspace(tmp_path, toy, cache, monkeypatch):
    from bench import run
    from contextlib import nullcontext
    out = tmp_path / "results"
    sessions = []
    def session(argv, spec, cache, work, timeout):
        sessions.append(work)
        run_id = json.loads(spec.read_text())["proxy"].rsplit("/", 1)[1]
        evidence = next(out.rglob(run_id))
        (evidence / "proxy.jsonl").write_text(json.dumps({"status": 200, "t": time.time(), "ms": 1}) + "\n")
        (evidence / "proxy.accepted").touch()
        assert not (work / "notes.txt").exists()
        (work / "notes.txt").write_text("half done")
        if len(sessions) == 1:
            raise Disconnected
        (work / "addition.py").write_text("def add(a, b): return a+b\n")
        atomic_json(spec.parent / "outcome.json", {"status": "done"})
        return 0, False
    def scorer(clean, cache, scratch, mode, cmd, log, timeout):
        (clean / ".bench-count.xml").write_text("<testsuite><testcase/></testsuite>")
        return (0 if "a+b" in (clean / "addition.py").read_text() else 1), None
    monkeypatch.setattr(run, "metering_proxy", lambda *args, **kwargs: nullcontext(1))
    monkeypatch.setattr(run, "session", session)
    monkeypatch.setattr(run, "command", scorer)
    manifest = {"counting": "portable", "isolation": "sandbox-exec", "reference_tests": {toy.key: 1}}
    atomic_json(out / "config.json", manifest)
    args = (toy, "local-coder", 1, cache, "sandbox-exec", out, "fixture", manifest)
    with pytest.raises(Disconnected):
        trial(*args)
    row = trial(*args)
    assert row["complete"] and row["pass"] and row["interrupted"] == 1 and row["attempts"] == 2
    # A session that got a reply and ended is final, whatever its result.
    assert trial(*args) == row and len(sessions) == 2
    stats = report(out, [toy])
    assert stats["harnesses"]["local-coder"]["interrupted"] == 1
    atomic_json(out / "report-r1.json", stats)
    assert "1/3" in recount(out)
    assert "| 2 | 1 | 0 (0.00%) |" in markdown(stats)  # attempts, interrupted attempts, crashes


def test_interruptions_stop_after_the_limit(tmp_path, toy, cache, monkeypatch):
    from bench import run
    from contextlib import nullcontext
    out = tmp_path / "results"
    def session(argv, spec, cache, work, timeout):
        run_id = json.loads(spec.read_text())["proxy"].rsplit("/", 1)[1]
        evidence = next(out.rglob(run_id))
        (evidence / "proxy.jsonl").write_text(json.dumps({"status": 200, "t": time.time(), "ms": 1}) + "\n")
        (evidence / "proxy.accepted").touch()
        raise Disconnected
    monkeypatch.setattr(run, "metering_proxy", lambda *args, **kwargs: nullcontext(1))
    monkeypatch.setattr(run, "session", session)
    manifest = {"counting": "portable", "isolation": "sandbox-exec", "reference_tests": {toy.key: 1}}
    atomic_json(out / "config.json", manifest)
    args = (toy, "mini-swe-agent", 1, cache, "sandbox-exec", out, "fixture", manifest)
    for _ in range(run.INTERRUPTED_LIMIT):
        with pytest.raises(Disconnected):
            trial(*args)
    monkeypatch.setattr(run, "session", lambda *args: pytest.fail("ran a fourth attempt"))
    row = trial(*args)
    assert row["complete"] and not row["pass"] and row["status"] == "interrupted"
    assert row["interrupted"] == row["attempts"] == run.INTERRUPTED_LIMIT
    assert trial(*args) == row


def test_full_run_requires_a_smoke_on_this_freeze(tmp_path, monkeypatch):
    from bench import colab
    from bench.run import fingerprint
    es = [Exercise(lang, Path(f"/fixtures/{lang}/ex{j}")) for lang in COUNTS for j in range(2)]
    monkeypatch.setattr("bench.protocol.catalog", lambda vendor: es)
    out = tmp_path / "drive"
    assert "Run the smoke" in colab.smoke_gate(out, None)
    config = {"protocol": dict(CONFIG, coder_snapshot="0" * 40), "exceptions": {}, "isolation": "bwrap",
              "server": {"parallel": 1}}
    atomic_json(out / "smoke/config.json", config)
    assert "The smoke ran on freeze " + "0" * 40 in colab.smoke_gate(out, None)
    config["protocol"] = dict(CONFIG)
    atomic_json(out / "smoke/config.json", config)
    assert "all 18 smoke sessions" in colab.smoke_gate(out, None)
    for e in select(es, "smoke", "1/1"):
        for h in CONFIG["harnesses"]:
            atomic_json(out / "smoke/pairs/r1" / e.lang / e.slug / (h + ".json"), dict(
                exercise=e.key, lang=e.lang, harness=h, run=1, fingerprint=fingerprint(config), complete=True,
                status="done", calls=1, malformed=0, wall_s=1, edited_tests=[], batch="b", started_at=0, ended_at=1,
                prompt_tokens=1, completion_tokens=1, **{"pass": True}))
    assert colab.smoke_gate(out, None) is None


def test_model_jest_config_stays_out_of_the_scoring_tree(tmp_path):
    # A model-written jest.config.js once made a correct solution report "No tests found" (freeze 4 review).
    e = exercise(tmp_path.resolve(), "javascript", {
        "package.json": '{"scripts": {"test": "jest ./*"}}',
        "pair.spec.js": "const { pair } = require('./pair');\ntest('a', () => expect(pair(1, 2)).toEqual([1, 2]));\n",
        "pair.js": "module.exports.pair = () => { throw new Error('todo'); };\n",
        ".meta/proof.ci.js": "module.exports.pair = (a, b) => [a, b];\n"},
        {"solution": ["pair.js"], "test": ["pair.spec.js"], "example": [".meta/proof.ci.js"]})
    work = tmp_path.resolve() / "work"
    e.prepare(work)
    (work / "pair.js").write_text("module.exports.pair = (a, b) => [a, b];\n")
    (work / "jest.config.js").write_text("module.exports = { testMatch: ['**/nothing/**'] };\n")
    (work / "helper.js").write_text("module.exports.one = 1;\n")
    score = tmp_path.resolve() / "score"
    e.scoring_tree(work, score)
    assert (score / "pair.js").read_text() == "module.exports.pair = (a, b) => [a, b];\n"
    assert (score / "helper.js").exists()
    assert not (score / "jest.config.js").exists()


def test_report_counts_passes_above_the_reference_count():
    from bench.report import aggregate
    base = dict(complete=True, calls=1, wall_s=1.0, status="done", edited_tests=[], malformed=0,
                prompt_tokens=1, completion_tokens=1, reference_tests=9)
    rows = [dict(base, **{"pass": True, "tests_run": 9}), dict(base, **{"pass": True, "tests_run": 12}),
            dict(base, **{"pass": False, "tests_run": 12}), dict(base, **{"pass": True, "tests_run": None})]
    stats = aggregate(rows, expected=4)
    assert stats["passed"] == 3
    assert stats["above_reference"] == 1
