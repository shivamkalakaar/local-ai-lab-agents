"""Citable units with stable identifiers and half-open Unicode character spans.

A unit is a sentence of a text region (NUPunkt), a heading, or one table row (or table header or caption). Each unit
keeps the page it starts on (0 when the format has no pages), its section path, its table number (-1 outside tables)
and, for a table row, a display form that pairs each cell with its column header. A document without a layout is
one text region, so its sentences are exactly those of one NUPunkt pass over the whole text, as in the legal corpora.
"""
import hashlib
from bisect import bisect_right

from nupunkt import sent_spans

KINDS = {"text": "sentence", "heading": "heading", "table_row": "table_row", "table_header": "table_header",
         "table_caption": "table_caption"}


def at(marks, offset, default):
    """The value of the last [offset, value] mark at or before an offset."""
    i = bisect_right([m[0] for m in marks], offset)
    return marks[i - 1][1] if i else default


def trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def cap(text, start, end, limit):
    """Split a span longer than the limit at the last line break, else the last space, before the limit."""
    while limit and end - start > limit:
        window = text[start:start + limit]
        cut = window.rfind("\n")
        if cut < limit // 3:
            cut = window.rfind(" ")
        if cut < limit // 3:
            cut = limit
        piece = trim(text, start, start + cut)
        if piece[0] < piece[1]:
            yield piece
        start = trim(text, start + cut, end)[0]
    if start < end:
        yield start, end


def sentences(doc, max_chars=0):
    # A stable document namespace makes IDs independent of corpus iteration order.
    key = hashlib.sha256((doc.doc_id + "\0" + doc.text).encode()).hexdigest()[:24]
    layout = doc.layout or {}
    regions = layout.get("regions") or [dict(start=0, end=len(doc.text), kind="text")]
    pages, sections = layout.get("pages") or [], layout.get("sections") or []
    number = 0
    for region in regions:
        if region["kind"] == "text":
            offset = region["start"]
            spans = ((offset + a, offset + b) for a, b in sent_spans(doc.text[region["start"]:region["end"]]))
        else:
            spans = [(region["start"], region["end"])]
        for raw in spans:
            start, end = trim(doc.text, *raw)
            for start, end in (cap(doc.text, start, end, max_chars) if start < end else ()):
                number += 1
                yield dict(doc_id=doc.doc_id, sid=f"S{key}.{number}", number=number, start=start, end=end,
                           kind=KINDS[region["kind"]], page=int(at(pages, start, 0)),
                           section=at(sections, start, ""), table=int(region.get("table", -1)),
                           display=region.get("display", ""))


def number(sid):
    """One-based position of a unit in its document, the integer after the final dot of its stable ID."""
    return int(sid.rsplit(".", 1)[1])
