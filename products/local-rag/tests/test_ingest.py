"""File checks, layout (pages, sections, table rows) and limits of ingest.py. Only the built-in parsers run here:
no model runs in the tests."""
import io
import zipfile

import pytest

from local_rag import ingest
from local_rag.corpus import Document
from local_rag.ingest import IngestError, Limits, detect, parse, parse_file
from local_rag.sentences import sentences

FINANCE = [r"(?i)^part\s+[ivx]+\b", r"(?i)^item\s+\d+[a-z]?\b"]


def tiny_pdf(pages):
    """A minimal PDF with a text layer, one page per string."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objects)} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def units(result, name="doc"):
    doc = Document(name, name, "test", "", result["text"],
                   {k: result[k] for k in ("regions", "pages", "sections", "page_count")})
    return list(sentences(doc, 1200))


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


@pytest.mark.parametrize("name, data, message", [
    ("a.pdf", b"hello", "does not match"),
    ("a.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest", "Unsupported file type"),
    ("a.docx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest", "Legacy Word"),
    ("a.txt", b"text\x00binary", "binary"),
    ("a.html", b"just text", "not HTML"),
    ("a.txt", b"%PDF-1.4 really a pdf", "does not match"),
    ("a.exe", b"MZ", "Unsupported file type"),
])
def test_file_type_comes_from_the_signature(name, data, message):
    with pytest.raises(IngestError, match=message) as error:
        detect(data, name)
    assert error.value.status == 415


def test_markdown_sections_and_table_rows(tmp_path):
    text = ("# Annual report\n\nRevenue grew in 2023.\n\n## Results\n\nAmounts in millions.\n\n"
            "| Segment | 2023 | 2022 |\n|---|---|---|\n| Cloud | 1,200 | 1,000 |\n| Devices | 800 | 900 |\n")
    result = parse_file(write(tmp_path, "r.md", text), "md")
    rows = units(result)
    kinds = [u["kind"] for u in rows]
    assert kinds == ["heading", "sentence", "heading", "sentence", "table_header", "table_row", "table_row"]
    cloud = rows[5]
    assert result["text"][cloud["start"]:cloud["end"]] == "Cloud | 1,200 | 1,000"
    assert cloud["display"] == "Cloud | 2023: 1,200 | 2022: 1,000 (Amounts in millions)"
    assert cloud["section"] == "Annual report > Results" and cloud["table"] == 1
    assert rows[1]["section"] == "Annual report" and {u["page"] for u in rows} == {0}


def test_sec_html_metadata_items_and_units(tmp_path):
    html = """<html><head><title>x</title><script>var secret = 1;</script></head><body>
    <div style="display:none"><ix:nonNumeric name="dei:EntityRegistrantName">Acme Robotics, Inc.</ix:nonNumeric>
    <ix:nonNumeric name="dei:TradingSymbol">ACME</ix:nonNumeric>
    <ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>
    <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2023</ix:nonNumeric></div>
    <p>PART II</p><p>Item 7. Management's Discussion and Analysis</p>
    <p>Net sales rose. The 10-K covers fiscal 2023.</p>
    <p>(in millions, except per share data)</p>
    <table><tr><th></th><th>2023</th><th>2022</th></tr>
    <tr><td>Net sales</td><td>$</td><td>1,234</td><td>$</td><td>1,100</td></tr>
    <tr><td>Net loss</td><td>(12</td><td>)</td><td>(30</td><td>)</td></tr></table></body></html>"""
    result = parse_file(write(tmp_path, "acme.htm", html), "html", patterns=FINANCE)
    assert result["meta"] == dict(company="Acme Robotics, Inc.", ticker="ACME", form="10-K", fiscal_year="2023")
    assert "secret" not in result["text"]
    rows = units(result)
    sentence = next(u for u in rows if "10-K covers" in result["text"][u["start"]:u["end"]])
    assert sentence["section"] == "PART II > Item 7. Management's Discussion and Analysis"
    row = next(u for u in rows if u["kind"] == "table_row" and "Net sales" in u["display"])
    assert "2023: $1,234" in row["display"] or "2023: 1,234" in row["display"]
    assert row["display"].endswith("(in millions, except per share data)")


def test_html_entity_declarations_are_refused(tmp_path):
    bomb = ('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>'
            "<html><body><p>Text &b; here.</p></body></html>")
    with pytest.raises(IngestError, match="XML entities") as error:
        parse_file(write(tmp_path, "x.html", bomb), "html")
    assert error.value.status == 415


def test_word_headings_paragraphs_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Master Services Agreement", 1)
    document.add_paragraph("The supplier ships monthly. Payment is due in ten days.")
    table = document.add_table(rows=2, cols=3)
    for cell, value in zip(table.rows[0].cells + table.rows[1].cells, ["Item", "Price", "Units", "Widget", "4.00",
                                                                       "100"]):
        cell.text = value
    buffer = io.BytesIO()
    document.save(buffer)
    path = write(tmp_path, "msa.docx", buffer.getvalue())
    result = parse_file(path, "docx", parser="fallback")
    assert result["parser"] == "python-docx"
    rows = units(result)
    assert [u["kind"] for u in rows] == ["heading", "sentence", "sentence", "table_header", "table_row"]
    assert rows[4]["display"] == "Widget | Price: 4.00 | Units: 100"
    assert rows[1]["section"] == "Master Services Agreement" and result["page_count"] == 0


def test_word_zip_limits(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for i in range(30):
            z.writestr(f"word/f{i}.xml", "x")
    path = write(tmp_path, "many.docx", buffer.getvalue())
    with pytest.raises(IngestError, match="more than 10 parts"):
        parse_file(path, "docx", parser="fallback", limits=Limits(zip_entries=10))


def test_pdf_pages_from_the_text_layer(tmp_path):
    path = write(tmp_path, "two.pdf", tiny_pdf(["Revenue rose in 2023.", "Costs fell in 2023."]))
    result = parse_file(path, "pdf", parser="fallback")
    assert result["parser"] == "pypdfium2" and result["page_count"] == 2
    rows = units(result)
    pages = {result["text"][u["start"]:u["end"]]: u["page"] for u in rows}
    assert pages == {"Revenue rose in 2023.": 1, "Costs fell in 2023.": 2}


def test_child_process_applies_page_and_character_limits(tmp_path):
    pdf = write(tmp_path, "two.pdf", tiny_pdf(["Page one.", "Page two."]))
    assert parse(pdf, "pdf", parser="fallback")["page_count"] == 2
    with pytest.raises(IngestError, match="pages") as error:
        parse(pdf, "pdf", parser="fallback", max_pages=1)
    assert error.value.status == 413
    text = write(tmp_path, "long.txt", "A sentence here. " * 100)
    with pytest.raises(IngestError, match="characters"):
        parse(text, "txt", limits=Limits(session_chars=500))
    with pytest.raises(IngestError, match="No text"):
        parse(write(tmp_path, "empty.txt", "   \n "), "txt")


def test_long_sentences_are_capped_at_a_space():
    text = "word " * 600
    doc = Document("d", "d", "t", "", text.strip())
    pieces = list(sentences(doc, 1200))
    assert len(pieces) == 3 and all(p["end"] - p["start"] <= 1200 for p in pieces)
    assert all(not text[p["start"]].isspace() and not text[p["end"] - 1].isspace() for p in pieces)
    assert len(list(sentences(doc, 0))) == 1  # the legal preset keeps long sentences whole


def test_docling_is_off_without_its_models(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCAL_RAG_DOCLING_ARTIFACTS", raising=False)
    assert not ingest.docling_available()
    with pytest.raises(IngestError, match="Docling is not available") as error:
        parse_file(write(tmp_path, "two.pdf", tiny_pdf(["x."])), "pdf", parser="docling")
    assert error.value.status == 503
