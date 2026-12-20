from eval.threshold_sweep import grid, rethreshold


def row():
    citations = {"d.1": dict(doc_id="d", start=0, end=10, text="x" * 10),
                 "d.2": dict(doc_id="d", start=11, end=20, text="y" * 9),
                 "d.7": dict(doc_id="d", start=70, end=80, text="z" * 10)}
    claims = [dict(text="a", sids=["d.1", "d.2"], supported=True, score=0.9),
              dict(text="b", sids=["d.7"], supported=True, score=0.4)]
    return dict(mode="pipeline", claims=claims, citations=citations, spans=[])


def test_low_threshold_keeps_both_claims():
    out = rethreshold(row(), 0.3)
    assert out["spans"] == [["d", 0, 20], ["d", 70, 80]]
    assert all(c["supported"] for c in out["claims"])


def test_high_threshold_drops_weak_claim():
    out = rethreshold(row(), 0.5)
    assert out["spans"] == [["d", 0, 20]]
    assert [c["supported"] for c in out["claims"]] == [True, False]


def test_grid_bounds():
    assert grid()[0] == 0.0 and grid()[-1] == 0.95 and len(grid()) == 20
