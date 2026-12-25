"""Checks for computed claims. A claim such as "Revenue grew 2.8% in 2023" may state a number that the model
computed from cited numbers. The model then names the operation, the input numbers with the sentence or table row
each comes from, and the result. Code, not the support model, checks that

1. each input number is written in its cited unit (as written, or scaled by a unit such as "in millions", or a
   percentage as a fraction); the sign is not checked, because filings write losses in parentheses,
2. the operation applied to the inputs gives the result, within a relative tolerance or the rounding of the stated
   result, whichever is larger, and
3. the claim text states the result.

Operations, with inputs in the order given: sum and average of two or more inputs; difference (second minus first),
ratio (first divided by second) and growth ((second minus first) divided by the absolute first) of two inputs.
A ratio or growth may be stated as a fraction or as a percentage.
"""
import math
import re
from decimal import Decimal, InvalidOperation

OPS = ("sum", "difference", "ratio", "growth", "average")
SCALES = {"thousand": 1e3, "thousands": 1e3, "million": 1e6, "millions": 1e6, "billion": 1e9, "billions": 1e9,
          "trillion": 1e12, "trillions": 1e12}
NUMBER = re.compile(r"(?P<open>\()?\s*(?P<sign>[-–−])?\s*[$€£]?\s*"
                    r"(?P<value>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(?P<close>\))?\s*"
                    r"(?P<percent>%|percent\b)?\s*(?P<scale>thousands?|millions?|billions?|trillions?)?", re.I)
UNIT_SCALE = re.compile(r"\bin\s+(thousands|millions|billions)\b", re.I)


def numbers(text):
    """Every number written in a text, with the values it may stand for: as written, negated in accounting
    parentheses, scaled by an adjacent scale word, and divided by 100 for a percentage."""
    found = []
    for m in NUMBER.finditer(text or ""):
        value = float(m["value"].replace(",", ""))
        negative = bool(m["sign"]) or (bool(m["open"]) and bool(m["close"]))
        values = {value, -value} if negative else {value}
        if m["scale"]:
            values |= {v * SCALES[m["scale"].lower()] for v in list(values)}
        if m["percent"]:
            values |= {v / 100 for v in list(values)}
        found.append((m[0].strip(), values))
    return found


def close(a, b, tolerance, stated=None):
    """Whether a equals b within a relative tolerance, or within half a unit of the last stated decimal place."""
    room = tolerance * abs(b)
    if stated is not None:
        try:
            exponent = Decimal(repr(float(stated)) if isinstance(stated, float) else str(stated)).as_tuple().exponent
            room = max(room, .5 * 10 ** min(0, exponent))
        except (InvalidOperation, TypeError, ValueError):
            pass
    return abs(a - b) <= max(room, 1e-9 * max(1.0, abs(b)))


def as_number(value):
    if isinstance(value, bool):
        raise ValueError("Each computed value must be a number")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("Each computed value must be finite")
        return value
    if isinstance(value, str):
        m = NUMBER.fullmatch(value.strip())
        if m:
            number = float(m["value"].replace(",", ""))
            return -number if m["sign"] or (m["open"] and m["close"]) else number
    raise ValueError("Each computed value must be a number")


def parse(spec):
    """Validate the "compute" object of a claim; a malformed object is a ValueError that earns one retry."""
    if not isinstance(spec, dict) or set(spec) - {"op", "inputs", "result"} or spec.get("op") not in OPS:
        raise ValueError(f'A computed claim needs "op" (one of {", ".join(OPS)}), "inputs" and "result"')
    inputs = spec.get("inputs")
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("A computed claim needs 1 to 8 inputs")
    parsed = []
    for item in inputs:
        if not isinstance(item, dict) or set(item) != {"sid", "value"} or not isinstance(item["sid"], str):
            raise ValueError('Each input needs a "sid" and a "value"')
        parsed.append((item["sid"], as_number(item["value"])))
    two = spec["op"] in ("difference", "ratio", "growth")
    if (two and len(parsed) != 2) or (not two and len(parsed) < 2):
        raise ValueError(f"The operation {spec['op']} takes {'two' if two else 'two or more'} inputs")
    return spec["op"], parsed, as_number(spec["result"]), spec["result"]


def expected(op, values):
    a = values[0]
    if op == "sum":
        return sum(values)
    if op == "average":
        return sum(values) / len(values)
    b = values[1]
    if op == "difference":
        return b - a
    if op == "ratio":
        return a / b if b else None
    return (b - a) / abs(a) if a else None


def check(op, inputs, result, stated, claim, cited, tolerance):
    """`inputs` are (stable ID, value) pairs and `cited` maps each stable ID to the text the model saw for it.
    Returns the record reported with the claim; `ok` decides whether the claim is supported."""
    record = dict(op=op, inputs=[dict(sid=sid, value=value) for sid, value in inputs], result=result,
                  expected=None, ok=False, reason="")
    for sid, value in inputs:
        text = cited[sid]
        scale = UNIT_SCALE.search(text)
        options = set()
        for _, values in numbers(text):
            options |= values
            if scale:
                options |= {v * SCALES[scale[1].lower()] for v in values}
        if not any(close(value, option, 1e-9) or close(abs(value), abs(option), 1e-9) for option in options):
            record["reason"] = f"the input {value:g} is not written in its cited sentence"
            return record
    value = expected(op, [v for _, v in inputs])
    if value is None:
        record["reason"] = "division by zero"
        return record
    record["expected"] = value
    targets = [value, value * 100] if op in ("ratio", "growth") else [value]
    if not any(close(result, target, tolerance, stated) for target in targets):
        record["reason"] = f"the stated result {result:g} differs from the computed {value:g}"
        return record
    stated_in_claim = {v for _, values in numbers(claim) for v in values}
    if not any(close(v, result, tolerance, stated) or close(abs(v), abs(result), tolerance, stated)
               for v in stated_in_claim):
        record["reason"] = "the claim text does not state the result"
        return record
    record["ok"] = True
    return record
