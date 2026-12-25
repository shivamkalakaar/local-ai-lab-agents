"""Passages for search: consecutive units up to a target length, never splitting a unit.

A passage starts again at a new section or table, so that a table's rows are never mixed with prose or with another
table. A passage of table rows repeats the table's header lines, and a passage inside a section names the section,
so that both are searchable. The document summary prefixes every passage and stays outside citation coordinates.
For plain text without sections, as in the legal corpora, a passage is exactly the summary, a line break and the
text.
"""


def block(unit):
    return unit.get("section", ""), unit.get("table", -1)


def chunks(doc, units, summary, target=500):
    group, headers = [], {}
    for unit in units:
        if unit.get("kind") in ("table_header", "table_caption"):
            headers.setdefault(unit["table"], []).append(doc.text[unit["start"]:unit["end"]])
        if group and (unit["end"] - group[0]["start"] > target or block(unit) != block(group[0])):
            yield chunk(doc, group, summary, headers)
            group = []
        group.append(unit)
    if group:
        yield chunk(doc, group, summary, headers)


def chunk(doc, group, summary, headers=None):
    start, end = group[0]["start"], group[-1]["end"]
    first = group[0]
    context = [first["section"]] if first.get("section") else []
    table = first.get("table", -1)
    if table >= 0 and first.get("kind") == "table_row":
        context += (headers or {}).get(table, [])
    return dict(chunk_id=first["sid"], doc_id=doc.doc_id, start=start, end=end, page=first.get("page", 0),
                section=first.get("section", ""),
                content=summary + "\n" + "".join(line + "\n" for line in context) + doc.text[start:end])
