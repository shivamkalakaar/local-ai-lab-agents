"""S11 driver end to end with fakes: no model, no Slurm (search/drive.py, search/fake.py, search/analyze.py)."""

import json
import re
import subprocess

import pytest

from search import analyze, drive, evaluate, fake, propose
from search.archive import read_json, read_splits
from search.slurm import Slurm, parse_gpus

SPLITS = read_splits(fake.CODE)
SEARCH, GATE = SPLITS["search"], SPLITS["gate"]
LC = fake.CODE


def pick(first15, rest, gate=0):
    """Resolved task ids: `first15` of the Stage 1 tasks, `rest` of the other 65 search tasks, `gate` gate tasks."""
    return dict(search=set(SEARCH[:first15]) | set(SEARCH[15:15 + rest]), gate=set(GATE[:gate]))


DEFAULT = {"A": pick(6, 24, 20), "B": pick(2, 8, 6)}   # stage 1: 8 of 30; stage 2: 40 of 160; gate: 26 of 120


def make_archive(tmp_path, outcomes, baseline=True):
    runs = {}
    if baseline:
        for t in "AB":
            o = outcomes["v000"][t]
            runs[t] = fake.write_baseline(tmp_path / f"base-{t}", SEARCH + GATE, o["search"] | o["gate"])
    return drive.init(tmp_path / "s11", fake.config(baseline_runs=runs))


def evaluator(outcomes, hours):
    return fake.FakeEvaluator(lambda vid, t, split, iid: iid in outcomes.get(vid, {}).get(t, {}).get(split, ()), hours)


def prompt(text):
    def plan(work):
        (work / "harness/prompts/system.txt").write_text(text)
        (work / "predicted_fix.txt").write_text(f"Predicted: {text} fixes the stalls.\n")
    return plan


def guard_edit(work):
    path = work / "reference/coder/guard.py"
    path.chmod(0o644)
    path.write_text("def check_command(*args):\n    return []\n")
    prompt("weaker guard")(work)


def tool_module(work):
    (work / "harness/tools/head_tool.py").write_text(
        'from . import register\n\n\n@register("head-tool")\ndef apply(session, tools, make_tool):\n'
        '    read = session.editor.read_file\n'
        '    tools["head"] = make_tool("head", "Read the first 20 lines.", lambda path: read(path, 1, 20),\n'
        '                              {"path": {"type": "string", "minLength": 1}}, ("path",), True)\n')
    toml = work / "harness/harness.toml"
    toml.write_text(toml.read_text().replace("variants = []", 'variants = ["head-tool"]', 1))
    (work / "predicted_fix.txt").write_text("A head tool saves reads on long files.\n")


def test_full_search_with_every_decision_then_the_final_analysis(tmp_path):
    outcomes = {
        "v000": DEFAULT,
        "v001": {"A": pick(3, 0), "B": pick(1, 0)},             # stage 1: 4 <= 8 - 3, dropped
        "v002": {"A": pick(6, 25), "B": pick(2, 8)},            # stage 2: 41 < 40 + 2, rejected
        "v003": {"A": pick(7, 26, 21), "B": pick(2, 9, 7)},     # stage 2: 44, accepted; gate 28 >= 26 + 1, confirmed
        "v005": {"A": pick(8, 30), "B": pick(1, 8)},            # stage 2: 47 >= 44 + 2, but B loses 2: rejected
        "v006": {"A": pick(8, 28, 21), "B": pick(2, 10, 7)},    # stage 2: 48, accepted; gate 28 < 28 + 1, not confirmed
        "v008": {"A": pick(2, 0), "B": pick(0, 0)},
        "v009": {"A": pick(1, 0), "B": pick(1, 0)},
        "v010": {"A": pick(0, 0), "B": pick(0, 0)},
    }
    plans = {1: prompt("v1"), 2: prompt("v2"), 3: prompt("v3"), 4: guard_edit, 5: prompt("v5"), 6: prompt("v6"),
             7: prompt("v3"),                    # the same harness as v003
             (8, 1): lambda work: None,          # no change: no variant, so a second attempt
             (8, 2): prompt("v8"), 9: tool_module, 10: prompt("v10")}
    archive = make_archive(tmp_path, outcomes)
    slurm = fake.FakeSlurm()
    state = fake.run(archive, fake.FakeProposer(plans), evaluator(outcomes, {"stage1": 3, "stage2": 5, "gate": 4}),
                     slurm=slurm)

    assert [i["outcome"] for i in state["iterations"]] == [
        "dropped_stage1", "rejected_stage2", "accepted", "invalid", "rejected_stage2", "accepted", "invalid",
        "dropped_stage1", "dropped_stage1", "dropped_stage1"]
    assert state["gates"] == [dict(after_iteration=5, variant="v003", against="v000", passed=True, gain=2),
                              dict(after_iteration=10, variant="v006", against="v003", passed=False, gain=0)]
    # 104 GPU-hours: the gate after iteration 10 starts at 96 < 100, then the budget stops the search.
    assert (state["phase"], state["stop_reason"], state["final"], state["best"]) == ("done", "gpu_hours", "v003", "v003")
    assert archive.gpu_hours() == 104.0 and archive.gpu_hours("propose") == 0.5 * 11
    final = read_json(archive.root / "final.json")
    assert final["final"] == "v003" and not final["is_default"] and final["completed_iterations"] == 10

    assert archive.decision("v001")["stage1"]["drop"] and archive.decision("v001")["stage1"]["threshold"] == 5
    assert archive.decision("v002")["stage2"]["gain"] == 1
    assert archive.decision("v005")["stage2"]["losses"] == {"A": -5, "B": 2}
    assert any("reference/coder/guard.py" in r for r in archive.validation("v004")["reasons"])
    assert archive.validation("v007")["reasons"] == [f"same harness as v003 (content hash {archive.meta('v003')['content_hash'][:12]})"]
    assert archive.meta("v009")["parent"] == "v006" and archive.validation("v009")["ok"]
    assert read_json(propose.proposal_dir(archive, 8, 1) / "outcome.json")["variant"] is None
    assert archive.meta("v008")["attempt"] == 2
    assert "results" not in {p.name for p in archive.variant_dir("v004").iterdir()}  # never evaluated

    # Slurm: never more than 4 GPUs, the excluded nodes always, a CPU job for validation.
    assert slurm.peak_gpus <= 4
    assert all("--exclude=barley-02,oat-01" in j["argv"] for j in slurm.submitted)
    kinds = {j["script"]: j["gpus"] for j in slurm.submitted}
    assert kinds == {"search_propose.sbatch": 4, "search_validate.sbatch": 0, "search_eval.sbatch": 1}
    assert drive.next_step(archive, slurm, out=lambda *_: None)["phase"] == "done" and not slurm.queue  # stays stopped

    # The pre-registered final comparison, on canned runs of the default and the final harness.
    test, fresh = analyze.split_ids("test"), analyze.split_ids("fresh")
    poly = [f"python/ex{i:03d}" for i in range(225)]

    def run_file(name, ids, solved):
        path = tmp_path / "runs" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({i: i in set(solved) for i in ids}))
        return f"runs/{name}.json"

    spec = dict(targets=["A", "B"], held_out=["C", "D"], polyglot_exercises=poly)
    spec["test"] = {
        "default": {"A": [run_file(f"tA-d{r}", test, test[:40]) for r in range(3)],
                    "B": [run_file(f"tB-d{r}", test, test[:20]) for r in range(3)],
                    "C": [run_file("tC-d", test, test[:30])], "D": [run_file("tD-d", test, test[:10])]},
        "final": {"A": [run_file("tA-f0", test, test[:50]), run_file("tA-f1", test, test[:50]),
                        run_file("tA-f2", test, test[:47])],
                  "B": [run_file(f"tB-f{r}", test, test[:26]) for r in range(3)],
                  "C": [run_file("tC-f", test, test[:33])], "D": [run_file("tD-f", test, test[:9])]}}
    spec["fresh"] = {"default": {m: [run_file(f"f{m}-d", fresh, fresh[:30])] for m in "AB"},
                     "final": {m: [run_file(f"f{m}-f", fresh, fresh[:35])] for m in "AB"}}
    spec["polyglot"] = {"default": [run_file("p-d", poly, poly[:200])], "final": [run_file("p-f", poly, poly[:199])]}
    spec["reference"] = {"mini-swe-agent": {"A": run_file("msa-A", test, test[:16])}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "s11_analysis.json"
    assert analyze.main(["--spec", str(tmp_path / "spec.json"), "--out", str(out), "--archive", str(archive.root)]) == 0
    result = json.loads(out.read_text())
    primary = result["primary"]
    # A: 7 tasks gain 1, 3 tasks gain 2/3 -> 9/160; B: 6/160; mean over the two targets 7.5/160.
    assert primary["estimate"] == pytest.approx(7.5 / 160) and primary["n_tasks"] == 160
    assert primary["supported"] and 0 < primary["ci"][0] < primary["estimate"] < primary["ci"][1]
    assert primary["runs"]["A"] == {"default": 3, "final": 3} and result["deviations"] == []
    assert result["secondary"]["a_each_target"]["B"]["estimate"] == pytest.approx(6 / 160)
    assert result["secondary"]["b_held_out"]["D"]["estimate"] == pytest.approx(-1 / 160)
    assert set(result["secondary"]["c_fresh"]) == {"all_96", "clean_93"}
    assert result["secondary"]["c_fresh"]["all_96"]["targets_mean"]["estimate"] == pytest.approx(5 / 96)
    d = result["secondary"]["d_polyglot"]
    assert d["estimate_points"] == pytest.approx(-100 / 225) and d["non_regression"]
    assert result["reference"]["mini-swe-agent"]["A"]["rate"] == 0.1
    assert result["final_harness"] == "v003" and len(result["search"]["variants"]) == 11
    assert result["settings"]["BOOTSTRAP_SEED"] == 0


def light_view(archive, dest):
    """The stop-rule tests below run up to 25 iterations; the full view is covered by the test above."""
    dest.mkdir(parents=True)
    (dest / "summary.md").write_text(archive.summary_markdown())


def test_iteration_cap_runs_the_gate_after_iteration_25(tmp_path, monkeypatch):
    monkeypatch.setattr(propose, "build_view", light_view)
    outcomes = {"v000": DEFAULT, "v023": {"A": pick(7, 27, 21), "B": pick(3, 9, 7)}}
    plans = {i: prompt(f"variant {i}") for i in range(1, 26)}
    archive = make_archive(tmp_path, outcomes)
    state = fake.run(archive, fake.FakeProposer(plans), evaluator(outcomes, {"stage1": 0.01, "stage2": 0.01, "gate": 0.01}))
    assert (state["stop_reason"], state["completed"], state["final"]) == ("iterations", 25, "v023")
    assert [g["after_iteration"] for g in state["gates"]] == [25] and state["gates"][0]["passed"]
    assert sum(i["outcome"] == "dropped_stage1" for i in state["iterations"]) == 24


def test_a_search_without_any_confirmed_variant_ends_with_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(propose, "build_view", light_view)
    outcomes = {"v000": DEFAULT, "v001": {"A": pick(7, 26, 20), "B": pick(2, 9, 6)}}  # accepted, then fails the gate
    archive = make_archive(tmp_path, outcomes)
    state = fake.run(archive, fake.FakeProposer({i: prompt(f"p{i}") for i in range(1, 26)}),
                     evaluator(outcomes, {"stage1": 3, "stage2": 5, "gate": 4}))
    assert state["gates"][0]["passed"] is False and state["final"] == "v000"
    assert read_json(archive.root / "final.json")["is_default"]


def test_dry_run_prints_the_sbatch_commands_for_a_fresh_archive(tmp_path, capsys):
    archive = make_archive(tmp_path, {"v000": DEFAULT})
    assert drive.main(["next", "--archive", str(archive.root), "--dry-run"]) == 0
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("sbatch")]
    assert len(lines) == 1 and "--gpus=4" in lines[0] and "--exclude=barley-02,oat-01" in lines[0]
    assert "S11_ITERATION=1,S11_ATTEMPT=1,S11_PARENT=v000" in lines[0]
    assert lines[0].endswith("farmshare/lc3/search_propose.sbatch")
    assert archive.state()["jobs"] == {} and not (archive.root / "jobs").exists()  # nothing changed

    bare = drive.init(tmp_path / "bare", fake.config())  # no Phase 1 import: the default runs first
    drive.dry_run(bare)
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("sbatch")]
    assert len(lines) == 4 and all("--gpus=1" in x and "search_eval.sbatch" in x for x in lines)
    assert {re.search(r"S11_STAGE=(\w+)", x)[1] for x in lines} == {"stage2", "gate"}


def test_busy_gpus_get_a_waiting_cpu_job_instead_of_a_fifth_gpu(tmp_path):
    archive = make_archive(tmp_path, {"v000": DEFAULT})
    slurm = fake.FakeSlurm(other_gpus=2)
    drive.next_step(archive, slurm, out=lambda *_: None)
    assert [j["script"] for j in slurm.queue] == ["search_wait.sbatch"] and "--begin=now+20minutes" in slurm.queue[0]["argv"]
    drive.next_step(archive, slurm, out=lambda *_: None)
    assert len(slurm.queue) == 1  # one waiter at a time, no duplicate submissions
    slurm.other_gpus = 0
    wait = slurm.queue.pop(0)
    drive.next_step(archive, slurm, ending_job=wait["id"], out=lambda *_: None)
    assert [j["script"] for j in slurm.queue] == ["search_propose.sbatch"]


def test_a_job_that_dies_is_retried_once_then_the_driver_halts(tmp_path):
    archive = make_archive(tmp_path, {"v000": DEFAULT})
    slurm = fake.FakeSlurm()
    quiet = dict(out=lambda *_: None)
    drive.next_step(archive, slurm, **quiet)
    first = slurm.queue.pop(0)  # killed: no outcome.json
    archive.mark_started(first["id"], kind="propose", gpus=4)
    drive.next_step(archive, slurm, ending_job=first["id"], **quiet)
    second = slurm.queue.pop(0)
    assert second["name"] == first["name"] and archive.state()["jobs"][first["name"]]["attempts"] == 2
    assert archive.job_record(first["id"])["source"] == "start marker"
    state = drive.next_step(archive, slurm, ending_job=second["id"], **quiet)
    assert "ended 2 times without a result" in state["error"] and not slurm.queue
    state = drive.next_step(archive, slurm, retry=True, **quiet)
    assert state["error"] is None and len(slurm.queue) == 1


def test_a_job_whose_id_was_lost_is_adopted_not_submitted_again(tmp_path):
    archive = make_archive(tmp_path, {"v000": DEFAULT})
    slurm = fake.FakeSlurm()
    drive.next_step(archive, slurm, out=lambda *_: None)
    state = archive.state()
    state["jobs"] = {}
    archive.save_state(state)
    drive.next_step(archive, slurm, out=lambda *_: None)
    assert len(slurm.submitted) == 1 and archive.state()["jobs"][slurm.queue[0]["name"]]["id"] == slurm.queue[0]["id"]


def test_eval_job_settings_and_server_flags_match_the_baseline_job(tmp_path):
    archive = make_archive(tmp_path, {"v000": DEFAULT})
    lines = evaluate.env_lines(archive, "v001", "A", "stage1")
    assert "export LIMIT=15" in lines and "export SPLIT=search" in lines and "export PROFILE=generic-openai" in lines
    assert any(x.startswith("export HARNESS=") and x.endswith("variants/v001/harness/harness.toml") for x in lines)
    assert "export LIMIT=''" in evaluate.env_lines(archive, "v001", "A", "stage2")
    assert evaluate.env_lines(archive, "v000", "A", "stage2") == ["export S11_SKIP=1"]  # imported from Phase 1
    env = propose.env_lines(archive)
    assert "PROPOSER_SERVER_ARGS=(--temp 1.0)" in env and any("deepseek-v4.1-flash.toml" in x for x in env)

    def server_flags(name):
        text = (LC / "farmshare" / "lc3" / name).read_text().replace("\\\n", " ")
        line = next(x for x in text.splitlines() if "-ngl all" in x)
        return " ".join(line[line.index("--jinja"):line.index("-c $((SLOTS * 65536))")].split())

    assert server_flags("search_eval.sbatch") == server_flags("swe_baseline.sbatch")
    for name in ("search_eval.sbatch", "search_propose.sbatch", "search_validate.sbatch", "search_wait.sbatch"):
        text = (LC / "farmshare" / "lc3" / name).read_text()
        assert "#SBATCH --exclude=barley-02,oat-01" in text and "/scratch/users/$USER" in text
        assert subprocess.run(["bash", "-n", str(LC / "farmshare" / "lc3" / name)]).returncode == 0


def test_slurm_parsing_of_gpus_jobs_and_accounting():
    assert parse_gpus("ReqTRES=cpu=24,mem=96G,node=1,billing=24,gres/gpu=1") == 1
    assert parse_gpus("TresPerJob=gres/gpu:4") == 4 and parse_gpus("AllocTRES=gres/gpu:l40s=2") == 2
    assert parse_gpus("Gres=gpu:l40s:1 TresPerNode=gres:gpu:1") == 1 and parse_gpus("TRES=cpu=1,mem=2G") == 0

    class Proc:
        def __init__(self, stdout):
            self.stdout = stdout

    def runner(argv, **kwargs):
        if argv[0] == "squeue":
            return Proc("11|s11.x.propose.it001.a1|RUNNING\n12|other|COMPLETING\n13|s9|PENDING\n")
        if argv[0] == "scontrol":
            return Proc({"11": "JobId=11 TresPerJob=gres/gpu:4", "13": "JobId=13 ReqTRES=cpu=8,gres/gpu=1"}[argv[-1]])
        if argv[0] == "sacct":
            return Proc("7200|billing=24,cpu=24,gres/gpu=2,mem=96G,node=1\n")
        return Proc("12345;cluster\n")

    slurm = Slurm(user="someone", runner=runner)
    assert [(j["id"], j["gpus"]) for j in slurm.jobs()] == [("11", 4), ("13", 1)]
    assert slurm.gpu_hours("11", 1) == 4.0 and slurm.submit(["sbatch", "x"]) == "12345"
