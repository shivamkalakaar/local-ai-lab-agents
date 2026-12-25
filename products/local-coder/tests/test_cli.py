import json

from conftest import Script, batch, call, final
from coder import cli


def test_run_task_through_cli(tmp_path, monkeypatch, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "total.py"
    source.write_text("def total(xs):\n    return 0\n")
    (root / "test_total.py").write_text("from total import total\ndef test_total(): assert total([2, 3]) == 5\n")
    model = Script([
        batch(call("read_file", {"path": "total.py"})),
        batch(call("edit", {"path": "total.py", "old": "return 0", "new": "return sum(xs)"})),
        batch(call("run_tests", {})),
        final("Fixed and tested."),
    ])
    monkeypatch.setattr(cli, "Client", lambda url: model)
    code = cli.main(["run-task", "--workspace", str(root), "--state-dir", str(tmp_path / "state"),
                     "--json", "Fix the total."])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 0 and events[-1]["status"] == "done"
    assert "return sum(xs)" in source.read_text()
    assert any(e["type"] == "tool_result" and e["name"] == "run_tests" and e["status"] == "ok"
               for e in events)


def test_cli_reports_incomplete_turn(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(cli, "Client", lambda url: Script([final("partial", finish="length")]))
    assert cli.main(["run-task", "--workspace", str(repo), "--state-dir", str(tmp_path / "state"), "Fix it"]) == 1


def test_model_profile_and_harness_config_flags(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    config = tmp_path / "variant.toml"
    config.write_text('[tools.explore]\nenabled = false\n[prompts]\nsystem = "Variant system."\n')
    model = Script([final("Done.")])
    seen = {}

    def make(url, **kwargs):
        seen.update(kwargs, url=url)
        return model

    monkeypatch.setattr(cli, "Client", make)
    stub = tmp_path / "unchecked.toml"
    stub.write_text('name = "unchecked"\nstub = true\neffort = "none"\ncontext = "fixed:8192"\ntokens = "approx"\n')
    code = cli.main(["run-task", "--workspace", str(repo), "--state-dir", str(tmp_path / "state"),
                     "--model", "org/m", "--profile", str(stub), "--allow-stub-profile",
                     "--harness-config", str(config), "Hi"])
    assert code == 0 and seen == {"url": "http://127.0.0.1:8080/v1", "model": "org/m", "profile": str(stub)}
    messages, tools, _ = model.requests[0]
    assert messages[0]["content"] == "Variant system."
    assert "explore" not in {t["function"]["name"] for t in tools}
    assert "is a stub" in capsys.readouterr().err


def test_bad_harness_config_or_profile_exits_cleanly(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"caps": {"batch_size": 0}}')
    monkeypatch.setattr(cli, "Client", lambda url, **kw: Script([]))
    args = ["run-task", "--workspace", str(tmp_path), "--state-dir", str(tmp_path / "s")]
    assert cli.main([*args, "--harness-config", str(bad), "Hi"]) == 1
    assert "positive integer" in capsys.readouterr().err
    assert cli.main([*args, "--profile", "nope", "Hi"]) == 1
    assert "Unknown model profile" in capsys.readouterr().err
    stub = tmp_path / "unchecked.toml"
    stub.write_text('name = "unchecked"\nstub = true\neffort = "none"\ncontext = "fixed:8192"\ntokens = "approx"\n')
    assert cli.main([*args, "--profile", str(stub), "Hi"]) == 1  # stubs need --allow-stub-profile
    assert "--allow-stub-profile" in capsys.readouterr().err


def test_serve_and_chat_accept_the_new_flags(tmp_path, monkeypatch):
    from coder import server
    captured = {}
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(server, "serve", lambda args: captured.setdefault("args", args) and 0)
    cli.main(["serve", "--workspace", str(work), "--model", "org/m", "--profile", "generic-openai",
              "--harness-config", str(_dump_default(tmp_path))])
    args = captured["args"]
    assert args.model == "org/m" and args.profile == "generic-openai" and args.harness is not None
    monkeypatch.setattr(cli, "Client", lambda url, **kw: captured.setdefault("chat", kw) and Script([]))
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(EOFError))
    assert cli.main(["chat", "--workspace", str(work), "--state-dir", str(tmp_path / "s"),
                     "--profile", "generic-openai", "--model", "org/m"]) == 0
    assert captured["chat"] == {"model": "org/m", "profile": "generic-openai"}


def _dump_default(tmp_path):
    from coder.harness_config import HarnessConfig
    return HarnessConfig().dump(tmp_path / "default.json")
