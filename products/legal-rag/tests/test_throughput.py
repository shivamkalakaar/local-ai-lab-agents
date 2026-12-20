import json
import sys

from posttrain import throughput
from test_replay import traced_row
from fakes import APPLE, cites


def test_replays_traced_prompts_and_records_throughput(engine, tmp_path, monkeypatch):
    runs = tmp_path / "run"
    (runs / "cuad").mkdir(parents=True)
    (runs / "config.json").write_text(json.dumps(dict(mode="pipeline", k=10, trace=True)))
    rows = []
    for i in range(3):
        row = traced_row(engine, cites(APPLE, 2))
        row["id"] = f"cuad/{i}"
        rows.append(row)
        (runs / "cuad" / f"{i}.json").write_text(json.dumps(row))
    sent = []

    def complete(self, messages, tools=None, max_tokens=None):
        sent.append(messages)
        return dict(content=rows[0]["trace"]["reply"]), dict(prompt_tokens=50, completion_tokens=5)
    monkeypatch.setattr(throughput.Generator, "complete", complete)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["throughput", "--traces", str(runs), "--url", "http://x/v1",
                                      "--concurrency", "2", "--every", "1", "--out", str(out)])
    throughput.main()
    summary = json.loads((out / "config.json").read_text())
    assert summary["questions"] == 3 and summary["errors"] == 0 and summary["same_first_reply"] == 3
    assert summary["concurrency"] == 2 and summary["wall_seconds"] > 0 and summary["mode"] == "pipeline-replay"
    assert sorted(p.name for p in (out / "cuad").iterdir()) == ["0.json", "1.json", "2.json"]
    assert all(m == rows[0]["trace"]["messages"] for m in sent)
    written = json.loads((out / "cuad" / "1.json").read_text())
    assert written["spans"] == rows[1]["spans"]
