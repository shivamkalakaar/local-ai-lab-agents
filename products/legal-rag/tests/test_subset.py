from posttrain.subset import subset


def test_stratified_and_fixed():
    rows = [dict(id=f"{s}/{i}", query="q") for s, n in (("cuad", 839), ("maud", 317), ("contractnli", 154))
            for i in range(n)]
    a = subset(rows, 400, 0)
    assert len(a) == 400 and a == subset(rows, 400, 0) and a != subset(rows, 400, 1)
    counts = {s: sum(r["id"].startswith(s + "/") for r in a) for s in ("cuad", "maud", "contractnli")}
    assert counts == {"cuad": 256, "maud": 97, "contractnli": 47}
