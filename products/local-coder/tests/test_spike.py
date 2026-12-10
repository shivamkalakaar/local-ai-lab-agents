"""Run the Colab launch and probe cells offline with a scripted llama-server."""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "spike.ipynb"


def run_cell(name, scope):
    cell = next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == name)
    exec(compile("".join(cell["source"]), f"spike.ipynb#{name}", "exec"), scope)


def test_server_announces_one_endpoint_for_readiness_and_all_probes(tmp_path):
    # A stale endpoint from an earlier run must never receive a health check.
    log = tmp_path / "llama-server.log"
    log.write_text("listening on http://127.0.0.1:8080\n")
    proc = Mock()
    proc.poll.return_value = None

    def launch(argv, *, stdout, **kwargs):
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert argv[argv.index("--port") + 1] == "0"
        stdout.write(b"srv main: listening on http://127.0.0.1:42")
        return proc

    def complete_announcement(_):
        with log.open("ab") as out:
            out.write(b"015\n")

    local = MagicMock()
    health, props = Mock(ok=True), Mock()
    health.json.return_value = {"status": "ok"}
    props.json.return_value = {"default_generation_settings": {"n_ctx": 32768}}
    local.get.side_effect = [health, props]
    scope = dict(
        work=tmp_path,
        report={"build": {"ok": True}, "host": {"n_ctx": 32768}},
        binary="llama-server",
        server_env={},
        command=lambda *a: "Mem:\nMem: 2048",
        mem_available=lambda: 2048,
        stop_model=Mock(),
        probe=Mock(),
        re=re,
        json=json,
        time=SimpleNamespace(monotonic=iter([0, 1, 2, 3, 601]).__next__, sleep=complete_announcement),
        subprocess=SimpleNamespace(Popen=launch, STDOUT=-2),
        local=local,
        requests=SimpleNamespace(ConnectionError=ConnectionError, Timeout=TimeoutError),
    )
    run_cell("model", scope)
    scope["download_model"] = lambda: ("cached-blob", "model.gguf", "revision")
    model = scope["start_model"]()
    base = "http://127.0.0.1:42015"
    assert model["api"] == base and model["n_ctx"] == 32768
    assert local.get.call_args_list == [call(base + "/health", timeout=2), call(base + "/props", timeout=5)]

    scope["report"]["model"] = {"ok": True, **model}
    run_cell("probes", scope)
    local.post.return_value.__enter__.return_value.iter_lines.return_value = [b"data: [DONE]"]
    scope["post"]("/tokenize", {"content": "hello"})
    scope["capture_stream"]()
    assert [args.args[0] for args in local.post.call_args_list] == [
        base + "/tokenize",
        base + "/v1/chat/completions",
    ]


def test_failed_model_load_skips_every_dependent_check(tmp_path):
    report = {"model": {"ok": False, "error": "model load failed"}}
    scope = dict(report=report, work=tmp_path, json=json, probe=Mock(), stop_model=Mock())
    run_cell("probes", scope)
    scope["probe"].assert_not_called()
    for name in ("initial_prompt", "effort", "native_calls", "window", "sse_fixture"):
        assert report[name]["skipped"] is True and report[name]["ok"] is False
    assert not list(tmp_path.iterdir())


def test_failed_check_without_error_key_is_recorded_and_later_cells_still_run(capsys):
    # check_example returns {"ok": False, ...} without raising; the probe used to crash on report[name]["error"],
    # which stopped the FarmShare run before the probes cell (job 2067284).
    cell = next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "setup")
    source = "".join(cell["source"])
    probe_def = re.search(r"^def probe\(name, fn\):\n(?:    .*\n|\n)+?(?=^\S)", source, re.M).group(0)
    scope = {"report": {}, "json": json}
    exec(probe_def, scope)
    scope["probe"]("coding_task", lambda: {"ok": False, "status": "tests_failed", "calls": 7})
    scope["probe"]("host", lambda: {"gpu": "L40S"})
    scope["probe"]("build", lambda: (_ for _ in ()).throw(RuntimeError("no CUDA device")))
    report = scope["report"]
    assert report["coding_task"]["ok"] is False and "tests_failed" in report["coding_task"]["error"]
    assert report["host"] == {"ok": True, "gpu": "L40S"}
    assert report["build"] == {"ok": False, "error": "RuntimeError: no CUDA device"}
    assert "coding_task check failed" in capsys.readouterr().out
