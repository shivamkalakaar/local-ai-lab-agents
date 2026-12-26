"""Offline tests for parsing filings with the product's ingest and widening gold spans to the product's row units."""
import pytest

from bench.align import Haystack
from bench.layout import RowUnits, product_parser

HTML = """<html><body><h2>Item 7. Results</h2><p>Revenue grew in the Americas.</p>
<table><tr><th>Segment</th><th>2023</th><th>2022</th></tr>
<tr><td>Americas</td><td>812</td><td>760</td></tr><tr><td>Europe</td><td>401</td><td>388</td></tr></table>
<p>Costs were flat.</p></body></html>"""


@pytest.fixture(scope="module")
def parsed():
    parse = product_parser("finance")
    text, layout = parse(HTML, "html")
    return parse, text, layout


def piece(text, s):
    return [text[a:b] for _, a, b in s]


def test_product_parser_records_its_settings(parsed):
    parse, text, layout = parsed
    assert parse.settings["preset"] == "finance" and parse.settings["table_rows"] is True
    assert len(parse.settings["ingest_sha256"]) == 64 and parse.settings["section_patterns"]
    assert "Americas | 812 | 760" in text and "text" not in layout
    assert {"table_header", "table_row", "heading"} <= {r["kind"] for r in layout["regions"]}


def test_span_in_a_cell_becomes_the_row_plus_headers(parsed):
    _, text, layout = parsed
    m = Haystack(text).locate("Europe 401")
    assert m is not None
    spans, rows = RowUnits(layout).expand("d", [("d", m.start, m.end)])
    assert rows == 1 and piece(text, spans) == ["Segment | 2023 | 2022", "Europe | 401 | 388"]


def test_span_across_two_rows_and_header_only_spans(parsed):
    _, text, layout = parsed
    units = RowUnits(layout)
    a, b = text.index("812"), text.index("401") + 3
    spans, rows = units.expand("d", [("d", a, b)])
    assert rows == 2
    assert piece(text, spans) == ["Segment | 2023 | 2022", "Americas | 812 | 760\nEurope | 401 | 388"]
    a = text.index("2023")
    spans, rows = units.expand("d", [("d", a, a + 4)])
    assert rows == 0 and piece(text, spans) == ["Segment | 2023 | 2022"]


def test_spans_outside_tables_are_unchanged(parsed):
    _, text, layout = parsed
    units = RowUnits(layout)
    a = text.index("Costs")
    assert units.expand("d", [("d", a, a + 5)]) == ([("d", a, a + 5)], 0)
    assert units.row_at(a) is None
    assert units.row_at(text.index("Europe"))["kind"] == "table_row"
    assert RowUnits(None).expand("d", [("d", 0, 3)]) == ([("d", 0, 3)], 0)
