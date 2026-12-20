"""Stable sentence identifiers and half-open Unicode character spans."""
import hashlib

from nupunkt import sent_spans


def sentences(doc):
    # A stable document namespace makes IDs independent of corpus iteration order.
    key = hashlib.sha256((doc.doc_id + "\0" + doc.text).encode()).hexdigest()[:24]
    number = 0
    for start, end in sent_spans(doc.text):
        while start < end and doc.text[start].isspace():
            start += 1
        while end > start and doc.text[end - 1].isspace():
            end -= 1
        if start < end:
            number += 1
            yield dict(doc_id=doc.doc_id, sid=f"S{key}.{number}", number=number, start=start, end=end)


def number(sid):
    """One-based position of a sentence in its document, the integer after the final dot of its stable ID."""
    return int(sid.rsplit(".", 1)[1])
