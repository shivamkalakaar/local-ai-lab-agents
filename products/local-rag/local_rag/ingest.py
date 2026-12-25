"""Turn PDF, Word, HTML, text and Markdown files into text with a layout: regions (paragraphs, headings and table
rows), the page of each region and the section path (for example "Part II > Item 7").

The file type comes from the file's signature, and the extension must agree with it. Parsing runs in a separate
process with time and memory limits (parse()). Docling (IBM, MIT license) parses PDF and Word files where its models
are installed and pre-downloaded (LOCAL_RAG_DOCLING_ARTIFACTS); OCR stays off. Otherwise built-in parsers read the
PDF text layer (pypdfium2), Word files (python-docx) and HTML (the standard library parser, which never expands
entity declarations). No built-in parser runs a model.

A table becomes one region per row. Each row region keeps a display form that pairs every cell with its column
header and the table's units (for example "in millions"), so that one row is one citable unit.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

CHARS_PER_PAGE = 3000  # page estimate for formats without pages (Word without rendered breaks, HTML, text)
EXTENSIONS = {".pdf": "pdf", ".docx": "docx", ".html": "html", ".htm": "html", ".xhtml": "html", ".txt": "txt",
              ".text": "txt", ".md": "md", ".markdown": "md"}
FORMATS = ("pdf", "docx", "html", "txt", "md")


@dataclass(frozen=True)
class Limits:
    file_bytes: int = 20 * 2**20       # per file
    session_pages: int = 300           # per session, all files together
    session_chars: int = 3_000_000     # per session, all files together
    session_files: int = 50
    zip_entries: int = 2000            # Word files are ZIP archives
    zip_bytes: int = 200 * 2**20       # unpacked size of a Word file
    html_tags: int = 2_000_000
    parse_seconds: float = 180.0
    parse_memory: int = 2 * 2**30      # address space of the parsing process (Linux)


class IngestError(ValueError):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def estimate_pages(characters):
    return max(1, math.ceil(characters / CHARS_PER_PAGE))


def detect(data, name):
    """The format of a file from its signature. The extension must name the same format."""
    ext = Path(name).suffix.lower()
    if ext not in EXTENSIONS:
        raise IngestError("Unsupported file type. Use PDF, Word (.docx), HTML, text or Markdown.", 415)
    expected = EXTENSIONS[ext]
    if data.startswith(b"%PDF-"):
        found = "pdf"
    elif data.startswith(b"PK\x03\x04"):
        found = "docx"
    elif data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raise IngestError("Legacy Word files (.doc) and password-protected documents are not supported.", 415)
    elif b"\x00" in data[:8192]:
        raise IngestError("The file is binary, not text.", 415)
    elif expected == "html":
        if not data[:4096].lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"<"):
            raise IngestError(f"The file content is not HTML, as its {ext} extension says.", 415)
        found = "html"
    elif expected in ("pdf", "docx"):
        raise IngestError(f"The file content does not match its {ext} extension.", 415)
    else:
        found = expected  # text and Markdown
    if found != expected:
        raise IngestError(f"The file content ({found.upper()}) does not match its {ext} extension.", 415)
    return found


def decode(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def clean(text):
    """Collapse whitespace inside each line and drop empty lines."""
    lines = (" ".join(line.split()) for line in (text or "").split("\n"))
    return "\n".join(line for line in lines if line)


UNITS = re.compile(r"\b(?:\$\s*)?(?:dollars\s+|amounts\s+|shares\s+)?in\s+(?:thousands|millions|billions)\b"
                   r"(?:,?\s+except\s[^)\n]{0,60})?", re.I)
NUMERIC = re.compile(r"^\(?[-–−]?[$€£]?\s*\d[\d,]*(?:\.\d+)?\s*%?\)?%?$")
YEAR = re.compile(r"^(?:fy\s*)?(?:19|20)\d{2}$", re.I)


def header_count(rows, th_rows=()):
    """Leading rows that hold column labels: rows of <th> cells, or the rows before the first row with a number
    (other than a year) after the first column."""
    if th_rows and th_rows[0]:
        count = 0
        while count < len(rows) and count < len(th_rows) and th_rows[count]:
            count += 1
        return min(count, 3)
    for i, row in enumerate(rows):
        if any(NUMERIC.match(c) and not YEAR.match(c) for c in row[1:] if c):
            return min(i, 3)
    return 1 if len(rows) > 1 else 0


def column_labels(headers, row):
    """The header label of each filled cell of a body row. SEC tables put currency signs and numbers in cells of
    their own, so the filled cells are matched to the labels of a header row in order when both counts agree, and by
    column position otherwise. A header row with one distinct label (such as "Year ended") prefixes the labels."""
    values = [j for j in range(1, len(row)) if row[j]]
    ordered = [[c for k, c in enumerate(h) if k and c and c != h[k - 1]] for h in headers]
    for depth in range(len(headers) - 1, -1, -1):
        names = ordered[depth]
        if names and len(names) == len(values):
            prefix = " ".join(dict.fromkeys(n for g in ordered[:depth] if len(set(g)) == 1 for n in g))
            return {j: " ".join(f"{prefix} {name}".split()) for j, name in zip(values, names)}
    return {j: " ".join(dict.fromkeys(h[j] for h in headers if j < len(h) and h[j])) for j in values}


class Builder:
    """Assembles the document text block by block and records regions, pages and sections."""

    def __init__(self, patterns=(), table_rows=True):
        self.parts, self.size = [], 0
        self.regions, self.pages, self.sections = [], [], []
        self.patterns = [re.compile(p) for p in patterns]
        self.table_rows = table_rows
        self.stack, self.tables, self.max_page, self.last_text = [], 0, 0, ""

    def append(self, text, page):
        if self.parts:
            self.parts.append("\n\n")
            self.size += 2
        start = self.size
        self.parts.append(text)
        self.size += len(text)
        if page and (not self.pages or self.pages[-1][1] != page):
            self.pages.append([start, page])
        self.max_page = max(self.max_page, page or 0)
        return start

    def level(self, line):
        line = line.strip()
        if 0 < len(line) <= 150:
            for i, pattern in enumerate(self.patterns, 1):
                if pattern.search(line):
                    return i
        return 0

    def heading(self, text, level, page=0):
        text = " ".join(clean(text).split())
        if not text:
            return
        start = self.append(text, page)
        self.regions.append(dict(start=start, end=start + len(text), kind="heading"))
        level = max(1, min(int(level), 6))
        self.stack = (self.stack + [""] * level)[:level - 1] + [text[:120]]
        self.sections.append([start, " > ".join(s for s in self.stack if s)])

    def paragraph(self, text, page=0):
        text = clean(text) if "\n" not in text.strip() else "\n".join(clean(t) for t in text.strip().split("\n")
                                                                       if clean(t))
        if not text:
            return
        if not self.patterns:
            return self.text(text, page)
        lines = []
        for line in text.split("\n"):
            level = self.level(line)
            if level:
                if lines:
                    self.text("\n".join(lines), page)
                    lines = []
                self.heading(line, level, page)
            else:
                lines.append(line)
        if lines:
            self.text("\n".join(lines), page)

    def text(self, text, page=0):
        start = self.append(text, page)
        self.regions.append(dict(start=start, end=start + len(text), kind="text"))
        self.last_text = text[-300:]

    def table(self, rows, headers=0, page=0, caption="", units=""):
        rows = [[" ".join(clean(c).split()) for c in row] for row in rows]
        keep = [i for i, row in enumerate(rows) if any(row)]
        headers = sum(1 for i in keep if i < headers)
        rows = [rows[i] for i in keep]
        if not rows:
            return
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        columns = [j for j in range(width) if any(r[j] for r in rows)]
        rows = [[r[j] for j in columns] for r in rows]
        if len(columns) <= 1 or not self.table_rows:  # a layout table, or tables kept as plain text
            body = "\n".join(" | ".join(c for c in r if c) for r in rows)
            return self.paragraph(body, page) if len(columns) <= 1 else self.text(body, page)
        caption = " ".join(clean(caption).split())
        if not units:
            found = UNITS.search(" ".join([caption, *(" ".join(r) for r in rows[:headers]), self.last_text]))
            units = found[0].strip(" ,") if found else ""
        self.tables += 1
        lines = []
        if caption:
            lines.append(("table_caption", caption, ""))
        for i, row in enumerate(rows):
            line = " | ".join(c for k, c in enumerate(row) if c and (i >= headers or c != row[k - 1] or k == 0))
            if i < headers:
                lines.append(("table_header", line, ""))
                continue
            labels = column_labels(rows[:headers], row)
            cells = [row[0]] if row[0] else []
            cells += [f"{labels[j]}: {row[j]}" if labels[j] else row[j] for j in range(1, len(row)) if row[j]]
            lines.append(("table_row", line, " | ".join(cells) + (f" ({units})" if units else "")))
        start = self.append("\n".join(line for _, line, _ in lines), page)
        for kind, line, display in lines:
            region = dict(start=start, end=start + len(line), kind=kind, table=self.tables)
            if display:
                region["display"] = display
            self.regions.append(region)
            start += len(line) + 1
        self.last_text = ""

    def finish(self, pages_known=True):
        return dict(text="".join(self.parts), regions=self.regions, pages=self.pages if pages_known else [],
                    sections=self.sections, page_count=self.max_page if pages_known else 0)


def text_sections(text, patterns):
    """Section starts for plain text, from lines that match the section patterns. Regions stay untouched."""
    builder, sections, offset = Builder(patterns), [], 0
    for line in text.split("\n"):
        level = builder.level(line)
        if level:
            start = offset + len(line) - len(line.lstrip())
            label = " ".join(line.split())[:120]
            builder.stack = (builder.stack + [""] * level)[:level - 1] + [label]
            sections.append([start, " > ".join(s for s in builder.stack if s)])
        offset += len(line) + 1
    return sections


def parse_plain(text, patterns):
    """The whole text as one region, split into sentences in one pass as in the legal corpora."""
    return dict(text=text, regions=[dict(start=0, end=len(text), kind="text")], pages=[],
                sections=text_sections(text, patterns), page_count=0)


def parse_txt(text, builder):
    for paragraph in re.split(r"\n\s*\n", text):
        builder.paragraph(paragraph)
    return builder.finish(pages_known=False)


MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
MD_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def md_cells(line):
    line = line.strip()
    return [c.strip() for c in line.strip("|").split("|")]


def parse_md(text, builder):
    lines, i, buffer = text.split("\n"), 0, []

    def flush():
        if buffer:
            builder.paragraph("\n".join(buffer))
            buffer.clear()
    while i < len(lines):
        line = lines[i]
        heading = MD_HEADING.match(line)
        if heading:
            flush()
            builder.heading(heading[2], len(heading[1]))
        elif "|" in line and i + 1 < len(lines) and MD_RULE.match(lines[i + 1]):
            flush()
            rows = [md_cells(line)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(md_cells(lines[i]))
                i += 1
            builder.table(rows, 1)
            continue
        elif not line.strip():
            flush()
        else:
            buffer.append(line)
        i += 1
    flush()
    return builder.finish(pages_known=False)


VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track",
        "wbr"}
BLOCKS = {"p", "div", "li", "ul", "ol", "section", "article", "blockquote", "pre", "dl", "dt", "dd", "center",
          "header", "footer", "main", "aside", "nav", "figure", "figcaption", "form", "address", "body", "html",
          "caption"}
SKIP = {"script", "style", "head", "noscript", "template", "svg", "math", "object", "iframe"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
DEI = {"dei:entityregistrantname": "company", "dei:tradingsymbol": "ticker", "dei:documenttype": "form",
       "dei:documentfiscalyearfocus": "fiscal_year", "dei:documentperiodenddate": "period_end"}
SPAN = object()  # a grid position covered by a cell to its left


class HtmlReader(HTMLParser):
    """Blocks of an HTML file, including SEC inline XBRL filings: hidden elements (such as the ix:header) are left
    out, CSS page breaks count pages, and the dei facts give the company, ticker, form and fiscal year."""

    def __init__(self, builder, max_tags):
        super().__init__(convert_charrefs=True)
        self.b, self.max_tags, self.tags = builder, max_tags, 0
        self.stack, self.hidden = [], 0
        self.page, self.breaks = 1, 0
        self.buffer, self.heading_level, self.heading_buffer = [], 0, []
        self.table, self.table_depth, self.cell, self.caption = None, 0, None, []
        self.meta, self.fact, self.title, self.title_parts = {}, None, "", None

    def flush(self):
        text = "".join(self.buffer)
        self.buffer = []
        if text.strip():
            self.b.paragraph(text, self.page)

    def page_break(self):
        self.flush()
        self.page += 1
        self.breaks += 1

    def newline(self):
        target = self.cell[0] if self.cell is not None else (
            self.heading_buffer if self.heading_level else self.buffer)
        target.append("\n")

    def handle_starttag(self, tag, attrs):
        self.tags += 1
        if self.tags > self.max_tags:
            raise IngestError(f"The HTML file has more than {self.max_tags:,} elements.", 413)
        attrs = dict(attrs)
        style = (attrs.get("style") or "").lower().replace(" ", "")
        name = (attrs.get("name") or "").lower()
        if tag == "ix:nonnumeric" and name in DEI and DEI[name] not in self.meta and self.fact is None:
            self.fact = [DEI[name], [], len(self.stack) + 1]
        if tag == "title" and not self.title and self.title_parts is None:
            self.title_parts = []
        if tag in VOID:
            if tag == "br" and not self.hidden:
                self.newline()
            elif tag == "hr" and ("page-break-after:always" in style or "page-break-before:always" in style or
                                  "break-after:page" in style or "break-before:page" in style):
                self.page_break()
            return
        hidden = tag in SKIP or "display:none" in style or "hidden" in attrs
        if not self.hidden and not hidden:
            if "page-break-before:always" in style or "break-before:page" in style:
                self.page_break()
            if self.table is None and (tag in BLOCKS or tag in HEADINGS):
                self.flush()
            if tag == "table":
                self.table_depth += 1
                if self.table_depth == 1:
                    self.flush()
                    self.table, self.caption = [], []
            elif self.table is not None and self.table_depth == 1:
                if tag == "tr":
                    self.table.append([])
                elif tag in ("td", "th"):
                    if not self.table:
                        self.table.append([])
                    try:
                        span = max(1, min(50, int(attrs.get("colspan") or 1)))
                    except ValueError:
                        span = 1
                    self.cell = [[], span, tag == "th"]
                    self.table[-1].append(self.cell)
                elif tag == "caption":
                    self.cell = [self.caption, 1, False]
            elif self.table is not None and tag in BLOCKS and self.cell is not None:
                self.cell[0].append(" ")
            if tag in HEADINGS and self.table is None:
                self.heading_level = int(tag[1])
        after = "page-break-after:always" in style or "break-after:page" in style
        self.stack.append((tag, hidden, after))
        if hidden:
            self.hidden += 1

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in VOID or not any(t == tag for t, _, _ in self.stack):
            return
        while self.stack:
            name, hidden, after = self.stack.pop()
            if hidden:
                self.hidden -= 1
            self.end_element(name, hidden, after)
            if name == tag:
                break

    def end_element(self, tag, hidden, after):
        if self.fact and len(self.stack) < self.fact[2]:
            value = " ".join("".join(self.fact[1]).split())
            if value:
                self.meta[self.fact[0]] = value
            self.fact = None
        if tag == "title" and self.title_parts is not None:
            self.title, self.title_parts = " ".join("".join(self.title_parts).split()), None
        if hidden or self.hidden:
            return
        if tag in HEADINGS and self.heading_level:
            text = "".join(self.heading_buffer)
            self.heading_level, self.heading_buffer = 0, []
            if text.strip():
                self.b.heading(text, int(tag[1]), self.page)
        elif tag in ("td", "th", "caption") and self.table_depth == 1:
            self.cell = None
        elif tag == "table":
            self.table_depth -= 1
            if self.table_depth == 0:
                self.emit_table()
        elif tag in BLOCKS and self.table is None:
            self.flush()
        if after:
            self.page_break()

    def handle_data(self, data):
        if self.fact is not None:
            self.fact[1].append(data)
        if self.title_parts is not None and self.stack and self.stack[-1][0] == "title":
            self.title_parts.append(data)
        if self.hidden:
            return
        if self.table is not None:
            if self.cell is not None:
                self.cell[0].append(data)
        elif self.heading_level:
            self.heading_buffer.append(data)
        else:
            self.buffer.append(data)

    def emit_table(self):
        rows, th = [], []
        for row in self.table or []:
            cells, header = [], bool(row) and all(c[2] for c in row)
            for parts, span, _ in row:
                cells.append(" ".join("".join(parts).split()))
                cells.extend([SPAN] * (span - 1))
            rows.append(cells)
            th.append(header)
        caption = " ".join("".join(self.caption).split())
        self.table, self.caption = None, []
        if not rows:
            return
        grid = sec_cells(rows)
        count = header_count([[c if c is not SPAN else "" for c in r] for r in grid], th)
        for i, row in enumerate(grid):  # a header spanning several columns labels each of them
            last = ""
            for j, cell in enumerate(row):
                if cell is SPAN:
                    row[j] = last if i < count else ""
                else:
                    last = cell
        self.b.table(grid, count, self.page, caption)


def sec_cells(rows):
    """Join currency symbols and closing parentheses or percent signs, which SEC tables put in cells of their own,
    to the number they belong to."""
    grid = [list(r) for r in rows]
    for row in grid:
        for j, cell in enumerate(row):
            if cell is SPAN:
                continue
            if cell in ("$", "€", "£"):
                nxt = next((k for k in range(j + 1, len(row)) if row[k] is not SPAN and row[k]), None)
                if nxt is not None:
                    row[nxt], row[j] = cell + row[nxt], ""
            elif cell in (")", "%", ")%", "%)"):
                prev = next((k for k in range(j - 1, -1, -1) if row[k] is not SPAN and row[k]), None)
                if prev is not None:
                    row[prev], row[j] = row[prev] + cell, ""
    return grid


def parse_html(data, builder, limits):
    if re.search(rb"<!entity", data[:2**20], re.I):
        raise IngestError("The file declares XML entities, which are not accepted.", 415)
    reader = HtmlReader(builder, limits.html_tags)
    reader.feed(decode(data))
    reader.close()
    reader.flush()
    result = builder.finish(pages_known=reader.breaks > 0)
    result.update(meta=reader.meta, title=reader.title)
    return result


def check_zip(path, limits):
    """Caps for Word files, which are ZIP archives: the number of entries, the unpacked size and no DTDs or entity
    declarations in their XML. zipfile never returns more bytes than an entry declares."""
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise IngestError("The Word file is damaged.", 415) from None
    with archive:
        infos = archive.infolist()
        if len(infos) > limits.zip_entries:
            raise IngestError(f"The Word file has more than {limits.zip_entries:,} parts.", 413)
        if sum(i.file_size for i in infos) > limits.zip_bytes:
            raise IngestError(f"The Word file unpacks to more than {limits.zip_bytes // 2**20} MB.", 413)
        names = {i.filename for i in infos}
        if "word/document.xml" not in names:
            raise IngestError("The file is a ZIP archive but not a Word document.", 415)
        for info in infos:
            if info.filename.endswith((".xml", ".rels")):
                head = archive.read(info)
                if re.search(rb"<!(doctype|entity)", head, re.I):
                    raise IngestError("The Word file declares a DTD or entities, which are not accepted.", 415)


def parse_docx(path, builder, limits):
    check_zip(path, limits)
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    document = docx.Document(str(path))
    body = document.element.body
    rendered = next(body.iter(qn("w:lastRenderedPageBreak")), None) is not None

    def breaks(element):
        if rendered:
            return sum(1 for _ in element.iter(qn("w:lastRenderedPageBreak")))
        return sum(1 for br in element.iter(qn("w:br")) if br.get(qn("w:type")) == "page")
    page, counted = 1, 0
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            heading = re.match(r"(?:Heading|heading)\s*(\d)", style)
            level = int(heading[1]) if heading else 1 if style == "Title" else 0
            if level:
                builder.heading(paragraph.text, level, page)
            else:
                builder.paragraph(paragraph.text, page)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            rows = []
            for row in table.rows:
                cells, last = [], None
                for cell in row.cells:  # a merged cell repeats; keep its text once
                    cells.append("" if cell._tc is last else cell.text)
                    last = cell._tc
                rows.append(cells)
            builder.table(rows, header_count(rows), page)
        else:
            continue
        n = breaks(child)
        page += n
        counted += n
    return builder.finish(pages_known=counted > 0)


def parse_pdf(path, builder, max_pages):
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError:
        raise IngestError("The PDF could not be opened. It may be damaged or password protected.", 415) from None
    try:
        count = len(pdf)
        if count > max_pages:
            raise IngestError(f"The PDF has {count} pages; {max_pages} remain in this session.", 413)
        for number in range(count):
            page = pdf[number]
            textpage = page.get_textpage()
            text = textpage.get_text_range()
            textpage.close()
            page.close()
            text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "").replace("\x00", "")
            for paragraph in re.split(r"\n\s*\n", text):
                builder.paragraph(paragraph, number + 1)
    finally:
        pdf.close()
    result = builder.finish()
    result["page_count"] = count
    if not result["text"].strip():
        raise IngestError("The PDF has no text layer. Scanned PDFs need OCR, which is not enabled.", 422)
    return result


def docling_available():
    """Docling runs only where it is installed and its models were downloaded in advance, never on a laptop by
    accident and never with a download at parse time."""
    folder = os.environ.get("LOCAL_RAG_DOCLING_ARTIFACTS")
    if not folder or not Path(folder).is_dir():
        return False
    try:
        import docling  # noqa: F401
    except ImportError:
        return False
    return True


def parse_docling(path, fmt, builder, max_pages, limits):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    options = PdfPipelineOptions(artifacts_path=os.environ["LOCAL_RAG_DOCLING_ARTIFACTS"], do_ocr=False,
                                 do_table_structure=True)
    converter = DocumentConverter(allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
                                  format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    result = converter.convert(str(path), max_num_pages=max_pages, max_file_size=limits.file_bytes,
                               max_zip_member_count=limits.zip_entries, max_zip_expanded_size=limits.zip_bytes)
    parsed = from_docling(result.document, builder)
    if fmt == "pdf" and not parsed["text"].strip():
        raise IngestError("The PDF has no text layer. Scanned PDFs need OCR, which is not enabled.", 422)
    return parsed


SKIP_LABELS = {"page_header", "page_footer", "picture", "chart", "formula", "document_index", "empty_value"}


def from_docling(document, builder):
    """Blocks from a DoclingDocument: headings, paragraphs and tables, with the page of each item. Running heads,
    page footers and pictures are left out."""
    pages = 0
    for item, _ in document.iterate_items():
        label = getattr(item.label, "value", item.label)
        prov = getattr(item, "prov", None) or []
        page = prov[0].page_no if prov else 0
        pages = max(pages, page)
        if label in SKIP_LABELS:
            continue
        if label == "table":
            grid = item.data.grid
            count = 0
            while count < len(grid) and grid[count] and all(c.column_header for c in grid[count] if c.text):
                count += 1
            rows = []
            for i, row in enumerate(grid):
                cells, last = [], None
                for cell in row:  # Docling repeats a spanning cell in each position it covers
                    cells.append(cell.text if (cell is not last or i < count) else "")
                    last = cell
                rows.append(cells)
            caption = item.caption_text(document) if hasattr(item, "caption_text") else ""
            builder.table(rows, min(count, 3), page, caption)
        elif label in ("title", "section_header"):
            builder.heading(item.text, 1 if label == "title" else getattr(item, "level", 1), page)
        elif getattr(item, "text", ""):
            builder.paragraph(item.text, page)
    result = builder.finish(pages_known=pages > 0)
    return result


def parse_file(path, fmt, parser="auto", patterns=(), table_rows=True, max_pages=300, limits=Limits()):
    """Parse one file in this process. Use parse() for files from visitors, which adds the process limits."""
    path = Path(path)
    if fmt not in FORMATS:
        raise IngestError(f"Unknown format {fmt}", 415)
    builder = Builder(patterns, table_rows)
    use_docling = fmt in ("pdf", "docx") and (parser == "docling" or (parser == "auto" and docling_available()))
    if parser == "docling" and fmt in ("pdf", "docx") and not docling_available():
        raise IngestError("Docling is not available here; set LOCAL_RAG_DOCLING_ARTIFACTS where its models are.", 503)
    if use_docling:
        result, used = parse_docling(path, fmt, builder, max_pages, limits), "docling"
    elif fmt == "pdf":
        result, used = parse_pdf(path, builder, max_pages), "pypdfium2"
    elif fmt == "docx":
        result, used = parse_docx(path, builder, limits), "python-docx"
    elif fmt == "html":
        result, used = parse_html(path.read_bytes(), builder, limits), "html"
    else:
        text = decode(path.read_bytes())
        if parser == "text":
            result, used = parse_plain(text, patterns), "text"
        elif fmt == "md":
            result, used = parse_md(text, builder), "markdown"
        else:
            result, used = parse_txt(text, builder), "text-paragraphs"
    if not result["text"].strip():
        raise IngestError("No text was found in the file.", 422)
    if len(result["text"]) > limits.session_chars:
        raise IngestError(f"The file has more than {limits.session_chars:,} characters.", 413)
    if result["page_count"] > max_pages:
        raise IngestError(f"The file has {result['page_count']} pages; {max_pages} remain in this session.", 413)
    result.setdefault("meta", {})
    result.setdefault("title", "")
    result.update(format=fmt, parser=used)
    return result


def parse(path, fmt, parser="auto", patterns=(), table_rows=True, max_pages=300, limits=Limits()):
    """Parse one file in a child process with a time limit and, on Linux, a memory limit."""
    command = [sys.executable, "-m", "local_rag.ingest", str(Path(path).resolve()), fmt, "--parser", parser,
               "--patterns", json.dumps(list(patterns)), "--max-pages", str(max_pages),
               "--limits", json.dumps(asdict(limits))]
    if not table_rows:
        command.append("--no-table-rows")
    environment = dict(os.environ, OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    try:
        # The working directory holds the package and no uploaded files, so `-m` imports nothing from uploads.
        done = subprocess.run(command, capture_output=True, timeout=limits.parse_seconds, env=environment,
                              cwd=Path(__file__).resolve().parents[1])
    except subprocess.TimeoutExpired:
        raise IngestError(f"Parsing stopped after the {limits.parse_seconds:g} s limit.", 422) from None
    if done.returncode:
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        try:
            info = json.loads(lines[-1])
            message, status = info["error"], int(info.get("status", 422))
        except (ValueError, IndexError, KeyError, TypeError):
            message, status = "The file could not be parsed within the memory and time limits.", 422
        raise IngestError(message, status)
    return json.loads(done.stdout)


def limit_process(limits, use_docling):
    import resource
    seconds = int(limits.parse_seconds) + 5
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 5))
    except (ValueError, OSError):
        pass
    if not use_docling:  # GPU libraries reserve large address ranges, so Docling relies on the time limit
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limits.parse_memory, limits.parse_memory))
        except (ValueError, OSError):
            pass  # macOS does not enforce address-space limits


def main(argv=None):
    p = argparse.ArgumentParser(description="Parse one file and print its text and layout as JSON.")
    p.add_argument("path", type=Path)
    p.add_argument("format", choices=FORMATS)
    p.add_argument("--parser", default="auto", choices=["text", "auto", "docling", "fallback"])
    p.add_argument("--patterns", default="[]")
    p.add_argument("--max-pages", type=int, default=300)
    p.add_argument("--limits", default="{}")
    p.add_argument("--no-table-rows", action="store_true")
    args = p.parse_args(argv)
    limits = Limits(**json.loads(args.limits))
    limit_process(limits, args.parser in ("docling", "auto") and docling_available())
    try:
        result = parse_file(args.path, args.format, args.parser, json.loads(args.patterns), not args.no_table_rows,
                            args.max_pages, limits)
    except IngestError as error:
        print(json.dumps(dict(error=str(error), status=error.status)), file=sys.stderr)
        sys.exit(2)
    except MemoryError:
        print(json.dumps(dict(error="The file needs more memory to parse than the limit allows.", status=413)),
              file=sys.stderr)
        sys.exit(3)
    except Exception as error:  # report the kind of failure, never file content
        print(json.dumps(dict(error=f"The file could not be parsed ({type(error).__name__}).", status=422)),
              file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
