"""Computed claims: code, not the support model, checks the arithmetic."""
import pytest

from local_rag import compute

ROW = "Cloud | 2023: 1,200 | 2022: 1,000 (in millions)"
LOSS = "Net loss | 2023: (12) | 2022: (30)"


def run(op, inputs, result, claim, cited=None, tolerance=.005):
    parsed_op, parsed, value, stated = compute.parse(dict(op=op, inputs=[dict(sid=s, value=v) for s, v in inputs],
                                                          result=result))
    return compute.check(parsed_op, parsed, value, stated, claim, cited or {"A": ROW, "B": LOSS}, tolerance)


def test_numbers_cover_written_scaled_negative_and_percent_forms():
    found = dict(compute.numbers("Sales were $1.2 billion, a loss of (30), up 4.5%."))
    assert 1.2e9 in found["$1.2 billion"] and -30 in found["(30)"] and .045 in found["4.5%"]


@pytest.mark.parametrize("op, inputs, result, claim", [
    ("growth", [("A", 1000), ("A", 1200)], 20, "Cloud revenue grew 20% from 2022 to 2023."),
    ("growth", [("A", 1000), ("A", 1200)], 0.2, "Cloud revenue grew by a factor of 0.2."),
    ("difference", [("A", 1000), ("A", 1200)], 200, "Cloud revenue rose by $200 million."),
    ("ratio", [("A", 1200), ("A", 1000)], 1.2, "2023 revenue was 1.2 times 2022 revenue."),
    ("sum", [("A", 1200), ("A", 1000)], 2200, "Cloud revenue totaled 2,200 over two years."),
    ("average", [("A", 1200), ("A", 1000)], 1100, "Cloud revenue averaged 1,100."),
    ("growth", [("A", 1e9), ("A", 1.2e9)], 20.0, "Cloud grew 20.0%."),  # inputs scaled by "in millions"
    ("difference", [("B", -30), ("B", -12)], 18, "The net loss narrowed by 18."),
    ("growth", [("A", 1000), ("A", 1200)], 20.04, "Growth was 20.04%."),  # inside the 0.5% tolerance
])
def test_correct_arithmetic_is_supported(op, inputs, result, claim):
    record = run(op, inputs, result, claim)
    assert record["ok"], record["reason"]


@pytest.mark.parametrize("op, inputs, result, claim, reason", [
    ("growth", [("A", 1000), ("A", 1300)], 30, "Cloud grew 30%.", "not written"),
    ("growth", [("A", 1000), ("A", 1200)], 25, "Cloud grew 25%.", "differs"),
    ("growth", [("A", 1000), ("A", 1200)], 20, "Cloud grew strongly.", "does not state"),
    ("ratio", [("A", 1200), ("B", 0)], 1, "Ratio 1.", "not written"),
])
def test_wrong_arithmetic_is_not_supported(op, inputs, result, claim, reason):
    record = run(op, inputs, result, claim)
    assert not record["ok"] and reason in record["reason"]


def test_division_by_zero_and_malformed_objects():
    record = run("ratio", [("Z", 5), ("Z", 0)], 1, "Ratio 1.", {"Z": "Values 5 and 0."})
    assert not record["ok"] and record["reason"] == "division by zero"
    for spec in [dict(op="median", inputs=[], result=1), dict(op="growth", inputs=[dict(sid="A", value=1)], result=1),
                 dict(op="sum", inputs=[dict(sid="A", value=True), dict(sid="A", value=1)], result=2),
                 dict(op="sum", inputs=[dict(sid="A")], result=1), "growth"]:
        with pytest.raises(ValueError):
            compute.parse(spec)
