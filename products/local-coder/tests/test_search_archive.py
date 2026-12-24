"""S11 archive: the seeded default, baseline import, results, the job ledger and the lock."""

import json
import os
import threading

import pytest

from coder.harness_config import HarnessConfig
from search import drive, fake
from search.archive import DEFAULT_ID, Incomplete, content_hash, read_splits, write_json


@pytest.fixture
def archive(tmp_path):
    return drive.init(tmp_path / "s11", fake.config())


def test_init_freezes_the_preregistered_splits_and_seeds_the_default(archive):
    config = archive.config()
    assert len(config["splits"]["search"]) == 80 and len(config["splits"]["gate"]) == 60
    assert config["preregistered"]["MAX_ITERATIONS"] == 25
    assert archive.stage_tasks("stage1") == config["splits"]["search"][:15]
    assert archive.state()["phase"] == "baseline"  # no Phase 1 results were imported
    loaded = HarnessConfig.load(archive.harness_file(DEFAULT_ID))
    assert loaded.digest() == HarnessConfig().digest()  # prompts moved to files, same resolved harness
    assert sorted(p.name for p in (archive.harness_dir(DEFAULT_ID) / "prompts").iterdir())[0] == "cleared.txt"
    assert archive.meta(DEFAULT_ID)["content_hash"] == content_hash(archive.harness_dir(DEFAULT_ID))
    with pytest.raises(FileExistsError):
        drive.init(archive.root, fake.config())


def test_split_checksums_are_enforced(tmp_path):
    code = tmp_path / "code"
    splits = code / "bench" / "swe" / "splits"
    splits.mkdir(parents=True)
    for f in (fake.CODE / "bench" / "swe" / "splits").iterdir():
        (splits / f.name).write_bytes(f.read_bytes())
    assert len(read_splits(code)["search"]) == 80
    (splits / "gate.txt").write_text("changed\n")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        read_splits(code)


def test_baseline_import_records_stage2_and_gate_for_the_default(tmp_path):
    splits = read_splits(fake.CODE)
    run_a = fake.write_baseline(tmp_path / "base-A", splits["search"] + splits["gate"], set(splits["search"][:30]))
    run_b = fake.write_baseline(tmp_path / "base-B", splits["search"] + splits["gate"], set(splits["gate"][:6]))
    archive = drive.init(tmp_path / "s11", fake.config(baseline_runs={"A": run_a, "B": run_b}))
    assert archive.state()["phase"] == "propose" and archive.state()["iteration"] == 1
    assert archive.results(DEFAULT_ID, "stage2", "A")["resolved"] == 30
    assert archive.results(DEFAULT_ID, "gate", "B")["resolved"] == 6
    first = splits["search"][0]
    assert archive.results(DEFAULT_ID, "stage2", "A")["per_task"][first]["trace"] == \
        f"variants/v000/runs/A/search/{first}/events.jsonl"
    assert archive.resolved_on(DEFAULT_ID, "stage2", "A", archive.stage_tasks("stage1")) == 15


def test_baseline_import_refuses_another_harness_or_profile(tmp_path):
    splits = read_splits(fake.CODE)
    ids = splits["search"] + splits["gate"]
    run = fake.write_baseline(tmp_path / "base", ids, set())
    r = json.loads((run / ids[0] / "result.json").read_text())
    r["harness_config"]["sha256"] = "0" * 64
    (run / ids[0] / "result.json").write_text(json.dumps(r))
    other = fake.write_baseline(tmp_path / "other", ids, set(), profile="inkling-2-mini")
    with pytest.raises(ValueError, match="not the default"):
        drive.init(tmp_path / "x", fake.config(baseline_runs={"A": run, "B": other}))
    with pytest.raises(ValueError, match="profile inkling-2-mini"):
        drive.init(tmp_path / "y", fake.config(baseline_runs={"A": other, "B": other}))


def test_results_need_every_task_and_the_ledger_sums_gpu_hours(archive):
    tasks = archive.stage_tasks("stage1")
    run = archive.run_dir("v001", "A", "search")
    for iid in tasks[:14]:
        write_json(run / iid / "result.json", dict(resolved=True, status="done"))
    with pytest.raises(Incomplete):
        archive.record_results("v001", "stage1", "A")
    write_json(run / tasks[14] / "result.json", dict(resolved=False, status="task_timeout"))
    data = archive.record_results("v001", "stage1", "A", job="7", gpu_hours=1.5)
    assert data["resolved"] == 14 and data["expected"] == 15 and data["per_task"][tasks[14]]["status"] == "task_timeout"
    archive.record_job("7", kind="eval", variant="v001", gpu_hours=1.5)
    archive.record_job("8", kind="propose", gpu_hours=2.0)
    archive.record_job("7", kind="eval", variant="v001", gpu_hours=1.5)  # re-recording a job does not double count
    assert archive.gpu_hours() == 1.5 and archive.gpu_hours("propose") == 2.0 and archive.gpu_hours("eval", "v002") == 0


def test_lock_serializes_concurrent_callers(archive):
    order = []

    def worker(name):
        with archive.lock():
            order.append(f"{name}+")
            order.append(f"{name}-")

    threads = [threading.Thread(target=worker, args=(n,)) for n in "abc"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(order[i][0] == order[i + 1][0] for i in range(0, 6, 2))
    stale = archive.root / ".lock"
    stale.mkdir()
    os.utime(stale, (0, 0))  # a lock left by a crashed call is broken after 30 minutes
    with archive.lock():
        pass
