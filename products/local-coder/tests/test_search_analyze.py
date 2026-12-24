"""S11 final comparison (search/analyze.py): bootstrap, run loaders, missing results and deviations."""

import json

import pytest

from search import analyze


def test_percentile_interpolates_like_numpy_default():
    values = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert analyze.percentile(values, 0.25) == 1.0 and analyze.percentile(values, 0.1) == pytest.approx(0.4)
    assert analyze.percentile(values, 1.0) == 4.0 and analyze.percentile([7.0], 0.975) == 7.0


def test_bootstrap_is_seeded_and_has_the_expected_width():
    diffs = [1.0] * 10 + [0.0] * 90
    a, b = analyze.bootstrap(diffs), analyze.bootstrap(diffs)
    assert a == b and a["estimate"] == pytest.approx(0.1) and a["resamples"] == 10000 and a["seed"] == 0
    assert 0.03 < a["ci"][0] < 0.06 and 0.14 < a["ci"][1] < 0.17  # binomial SE 0.03
    assert analyze.bootstrap([0.5] * 20)["ci"] == [0.5, 0.5]
    with pytest.raises(ValueError):
        analyze.bootstrap([])


def test_run_loaders_read_batch_folders_json_files_and_polyglot_pairs(tmp_path):
    for iid, ok in (("a__b-1", True), ("c__d-2", False)):
        (tmp_path / "batch" / iid).mkdir(parents=True)
        (tmp_path / "batch" / iid / "result.json").write_text(json.dumps(dict(resolved=ok, status="done")))
    assert analyze.load_run("batch", tmp_path) == {"a__b-1": True, "c__d-2": False}
    (tmp_path / "map.json").write_text(json.dumps({"x": 1, "y": 0}))
    (tmp_path / "rows.json").write_text(json.dumps([{"instance_id": "x", "resolved": True}]))
    assert analyze.load_run("map.json", tmp_path) == {"x": True, "y": False}
    assert analyze.load_run(str(tmp_path / "rows.json")) == {"x": True}
    pair = tmp_path / "poly" / "full" / "pairs" / "r1" / "go" / "bowling"
    pair.mkdir(parents=True)
    (pair / "local-coder.json").write_text(json.dumps({"pass": True}))
    (pair / "mini.json").write_text(json.dumps({"pass": False}))
    assert analyze.load_run({"polyglot": "poly/full"}, tmp_path) == {"go/bowling": True}


def test_fresh_clean_set_excludes_repos_used_in_search_or_gate():
    assert len(analyze.split_ids("fresh")) == 96 and len(analyze.fresh_clean_ids()) == 93


def spec_with(tmp_path, test, runs_a=3, missing=False):
    def f(name, solved, ids=test):
        data = {i: i in solved for i in ids}
        if missing:
            data.pop(ids[-1])
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
        return f"{name}.json"

    return dict(targets=["A", "B"], held_out=[], test={
        "default": {"A": [f(f"dA{r}", test[:10]) for r in range(runs_a)], "B": [f(f"dB{r}", test[:5]) for r in range(3)]},
        "final": {"A": [f(f"fA{r}", test[:12]) for r in range(runs_a)], "B": [f(f"fB{r}", test[:5]) for r in range(3)]}})


def test_missing_results_fail_unless_allowed_and_run_counts_are_checked(tmp_path):
    test = analyze.split_ids("test")
    with pytest.raises(ValueError, match="results missing"):
        analyze.analyze(spec_with(tmp_path, test, missing=True), base=tmp_path)
    result = analyze.analyze(spec_with(tmp_path, test, missing=True), base=tmp_path, allow_missing=True)
    assert result["missing"]["primary/A/default"] == 3
    result = analyze.analyze(spec_with(tmp_path, test, runs_a=2), base=tmp_path)
    assert result["primary"]["estimate"] == pytest.approx(1 / 160)
    assert any("pre-registered 3" in d for d in result["deviations"])
