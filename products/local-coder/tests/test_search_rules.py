"""S11 decision rules (search/rules.py) at their pre-registered boundaries."""

import re
from pathlib import Path

import pytest

from search import rules

PREREG = Path(__file__).resolve().parents[4] / "handoff" / "tasks" / "S11-preregistration.md"


def test_stage1_drops_at_three_below_the_best_on_the_same_30_runs():
    assert rules.stage1_drop({"a": 4, "b": 1}, {"a": 6, "b": 2})[0]          # 5 <= 8 - 3
    assert not rules.stage1_drop({"a": 4, "b": 2}, {"a": 6, "b": 2})[0]      # 6 > 5
    drop, info = rules.stage1_drop({"a": 0, "b": 5}, {"a": 6, "b": 2})
    assert drop and info["threshold"] == 5 and info["candidate_total"] == 5


def test_stage2_needs_plus_two_overall_and_no_target_losing_more_than_one():
    best = {"a": 30, "b": 10}
    assert rules.stage2_accept({"a": 32, "b": 10}, best)[0]
    assert not rules.stage2_accept({"a": 31, "b": 10}, best)[0]                # +1 only
    assert rules.stage2_accept({"a": 33, "b": 9}, best)[0]                     # b loses exactly 1
    accept, info = rules.stage2_accept({"a": 35, "b": 8}, best)                # +3, but b loses 2
    assert not accept and info["losses"] == {"a": -5, "b": 2} and info["gain"] == 3


def test_gate_every_five_iterations_only_if_the_best_changed():
    assert rules.gate_due(5, "v003", "v000") and rules.gate_due(25, "v020", "v010")
    assert not rules.gate_due(5, "v000", "v000")
    assert not any(rules.gate_due(n, "v003", "v000") for n in (0, 1, 4, 6, 9, 11))


def test_gate_confirms_at_plus_one_over_the_confirmed_harness():
    assert rules.gate_confirm({"a": 21, "b": 6}, {"a": 20, "b": 6})[0]
    assert not rules.gate_confirm({"a": 21, "b": 5}, {"a": 20, "b": 6})[0]


def test_budget_stops_at_25_iterations_or_100_gpu_hours_and_the_final_harness():
    assert rules.budget_stop(24, 99.99) is None
    assert rules.budget_stop(25, 0) == "iterations"
    assert rules.budget_stop(3, 100.0) == "gpu_hours"
    assert rules.final_harness(None, "v000") == "v000" and rules.final_harness("v006", "v000") == "v006"


def test_rules_need_both_targets():
    with pytest.raises(ValueError):
        rules.stage1_drop({"a": 1}, {"a": 1})
    with pytest.raises(ValueError):
        rules.stage2_accept({"a": 1, "b": 1}, {"a": 1, "c": 1})


@pytest.mark.skipif(not PREREG.exists(), reason="the pre-registration lives in the private handoff folder")
def test_constants_match_the_preregistration_text():
    text = PREREG.read_text()
    for phrase in ("first 15 of `search.txt`", "at least 3 below the current best on the same 30 runs",
                   "at least 2 higher than the current best's (out of 160 runs)", "neither target loses more than 1",
                   "after every 5 iterations", "at least 1 higher than the confirmed harness's",
                   "at most 25 iterations, or 100 L40S-hours", "10,000 resamples, seed 0", "3 runs per arm",
                   "above −2 points", "all 225 exercises", "the 93 from repos not in search or gate"):
        assert phrase in text, phrase
    c = rules.preregistered()
    assert (c["STAGE1_TASKS"], c["STAGE1_DROP_MARGIN"], c["STAGE2_ACCEPT_MARGIN"], c["STAGE2_MAX_TARGET_LOSS"]) == (15, 3, 2, 1)
    assert (c["GATE_EVERY"], c["GATE_CONFIRM_MARGIN"], c["MAX_ITERATIONS"], c["MAX_EVAL_GPU_HOURS"]) == (5, 1, 25, 100.0)
    assert (c["BOOTSTRAP_RESAMPLES"], c["BOOTSTRAP_SEED"], c["PRIMARY_RUNS"], c["POLYGLOT_MIN_LOWER_POINTS"]) == (10000, 0, 3, -2.0)
    assert re.search(r"search 80 and gate 60", text) and re.search(r"test 160", text)
