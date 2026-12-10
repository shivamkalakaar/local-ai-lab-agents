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
