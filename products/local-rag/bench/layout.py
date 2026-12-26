"""Parse filings with the product's own ingest, and map gold spans in tables to the product's row units.

The product (local_rag.ingest) turns an HTML or Markdown file into a text and a layout whose regions mark headings,
paragraphs, table header rows and table rows. One table row together with the header rows of its table is one
citable unit. A gold span that touches a table row therefore becomes that whole row plus the table's header rows,
so that a system citing the row unit can reach full precision and recall. A gold span that touches only a header row
becomes that header row.
"""
import hashlib
import tempfile
from bisect import bisect_right
from pathlib import Path

from .common import merge_spans

TABLE_KINDS = ("table_row", "table_header")


def product_parser(preset_name="finance"):
    """parse(data, fmt) -> (text, layout) with the product's ingest and the preset's index settings. The limits are
    raised above the visitor limits, because a 10-K can exceed the per-session caps of the hosted app."""
    from local_rag import ingest, preset  # the product package beside bench/

    index = preset.load(preset_name).index
    limits = ingest.Limits(file_bytes=500 * 2**20, session_pages=100_000, session_chars=200_000_000,
                           html_tags=50_000_000, zip_bytes=2**31)
    version = hashlib.sha256(Path(ingest.__file__).read_bytes()).hexdigest()

    def parse(data, fmt):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"document.{fmt}"
            path.write_bytes(data if isinstance(data, bytes) else data.encode())
            result = ingest.parse_file(path, fmt, parser="fallback", patterns=index["section_patterns"],
                                       table_rows=index["table_rows"], max_pages=100_000, limits=limits)
        text = result.pop("text")
        return text, result

    parse.settings = dict(parser="local_rag.ingest (fallback parsers)", preset=preset_name,
                          section_patterns=list(index["section_patterns"]), table_rows=index["table_rows"],
                          ingest_sha256=version)
    return parse


class RowUnits:
    """Table regions of one layout, for expanding gold spans to whole rows plus header rows."""

    def __init__(self, layout):
        regions = [r for r in (layout or {}).get("regions", []) if r.get("kind") in TABLE_KINDS]
        self.regions = sorted(regions, key=lambda r: r["start"])
        self.starts = [r["start"] for r in self.regions]
        self.headers = {}
        for r in self.regions:
            if r["kind"] == "table_header":
                self.headers.setdefault(r.get("table"), []).append((r["start"], r["end"]))

    def expand(self, doc, spans):
        """(spans, rows): the merged spans with every touched row unit added, and how many rows were touched."""
        out, rows = list(spans), 0
        for _, a, b in spans:
            k = bisect_right(self.starts, b - 1) - 1  # regions are lines: sorted and disjoint
            while k >= 0 and self.regions[k]["end"] > a:
                r = self.regions[k]
                if r["start"] < b:
                    out.append((doc, r["start"], r["end"]))
                    if r["kind"] == "table_row":
                        rows += 1
                        out += [(doc, s, e) for s, e in self.headers.get(r.get("table"), [])]
                k -= 1
        return merge_spans(out), rows

    def row_at(self, offset):
        """The table region that contains a character offset, or None."""
        k = bisect_right(self.starts, offset) - 1
        if k >= 0 and self.regions[k]["start"] <= offset < self.regions[k]["end"]:
            return self.regions[k]
        return None
