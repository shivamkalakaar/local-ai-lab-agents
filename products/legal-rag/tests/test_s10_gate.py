from posttrain.s10_gate import gate


def case(i, source="cuad"):
    return dict(id=f"{source}/{i}", query="q", snippets=[dict(file_path=f"{source}/doc{i % 3}.txt", span=[0, 10])])


def row(c, hit, score=0.9):
    start = 0 if hit else 50
    cites = {"s1": dict(doc_id=c["snippets"][0]["file_path"], start=start, end=start + 10, text="x" * 10)}
    return dict(mode="pipeline", claims=[dict(text="a", sids=["s1"], supported=score >= .5, score=score)],
                citations=cites, spans=[], errors=[], seconds=1.0, route=None)


def test_gate_pass_fail_pending():
    cases = [case(i) for i in range(6)] + [case(i, "maud") for i in range(4)]
    base = {c["id"]: row(c, True, score=0.1) for c in cases}  # low support score still counts at threshold 0
    same = {c["id"]: row(c, True) for c in cases}
    worse = {c["id"]: row(c, i % 2 == 0) for i, c in enumerate(cases)}
    out = gate(cases, base, dict(A1=worse, A2=same))
    assert out["base"]["f1"] == 1.0 and out["gate"] == "pass"
    assert out["arms"]["A2"]["delta_f1"] == 0 and out["arms"]["A1"]["delta_f1"] < -0.02
    assert gate(cases, base, dict(A1=worse, A2=worse))["gate"] == "fail"
    partial = dict(list(same.items())[:5])
    out = gate(cases, base, dict(A1=worse, A2=partial))
    assert out["gate"] == "pending" and out["arms"]["A2"] == dict(complete=False, missing=5)
