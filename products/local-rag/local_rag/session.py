"""A private session of uploaded files and the index built from them.

One session serves one visitor (the hosted app gives each visitor a private sandbox). Each upload is checked by its
file signature, parsed in a child process with time and memory limits (ingest.parse), and kept only as text and
layout; the uploaded file itself is deleted after parsing. After every change the index is rebuilt in the session's
private folder. Passage vectors are cached by content, so a rebuild embeds only new passages. close() deletes the
folder, the texts and the index. Nothing from a session is logged or used for training.
"""
import re
import shutil
import tempfile
import threading
from pathlib import Path

from .corpus import Document
from .index import Index, build
from .ingest import EXTENSIONS, IngestError, Limits, detect, estimate_pages, parse
from .rag import Rag
from .search import Search

TITLE_REVISION = "title-v1"  # summaries made from the title and metadata, without a model


def title_summary(doc):
    """A one-line description from the file's title and metadata, used when no summary model is configured."""
    meta = " ".join(str(v) for k, v in sorted(doc.meta.items()) if v)
    return " ".join(f"{doc.title} {meta}".split()) or doc.doc_id


def safe_stem(name):
    stem = re.sub(r"[^\w.-]+", "-", Path(name).stem, flags=re.ASCII).strip("-.")
    return stem[:60] or "document"


class Session:
    def __init__(self, preset, embedder, reranker=None, model=None, verify=None, *, summarize=None, root=None,
                 limits=Limits()):
        self.preset, self.embedder, self.reranker = preset, embedder, reranker
        self.model, self.verify, self.limits = model, verify, limits
        self.summarize = summarize or title_summary
        self.revision = preset.index["summary_revision"] if summarize else TITLE_REVISION
        self.root = Path(tempfile.mkdtemp(prefix="local-rag-session-", dir=root))
        self.root.chmod(0o700)
        self.docs, self.files, self.vectors = {}, {}, {}
        self.search = self.rag = None
        self.current = self.previous = None  # index folders: the one in use and the one before it
        self.count = self.generation = 0
        self.lock = threading.Lock()
        self.closed = False

    @property
    def pages(self):
        return sum(f["pages"] for f in self.files.values())

    @property
    def characters(self):
        return sum(f["characters"] for f in self.files.values())

    def usage(self):
        return dict(files=len(self.files), pages=self.pages, characters=self.characters,
                    limits=dict(file_bytes=self.limits.file_bytes, session_files=self.limits.session_files,
                                session_pages=self.limits.session_pages, session_chars=self.limits.session_chars))

    def listing(self):
        return dict(documents=list(self.files.values()), **self.usage())

    def add(self, name, data):
        """Parse one uploaded file, add it and rebuild the index. Returns the file's row. Raises IngestError."""
        with self.lock:
            if self.closed:
                raise IngestError("This session has ended.", 410)
            if Path(name).suffix.lower() not in EXTENSIONS:
                raise IngestError("Unsupported file type. Use PDF, Word (.docx), HTML, text or Markdown.", 415)
            if len(data) > self.limits.file_bytes:
                raise IngestError(f"Files are limited to {self.limits.file_bytes // 2**20} MB.", 413)
            if len(self.files) >= self.limits.session_files:
                raise IngestError(f"A session holds at most {self.limits.session_files} files.", 413)
            remaining = self.limits.session_pages - self.pages
            if remaining <= 0:
                raise IngestError(f"This session has reached its {self.limits.session_pages}-page limit.", 413)
            fmt = detect(data, name)
            self.count += 1
            upload = self.root / "uploads" / f"{self.count}{Path(name).suffix.lower()}"
            upload.parent.mkdir(mode=0o700, exist_ok=True)
            upload.write_bytes(data)
            index = self.preset.index
            try:
                result = parse(upload, fmt, index["parser"], index["section_patterns"], index["table_rows"],
                               remaining, self.limits)
            finally:
                upload.unlink(missing_ok=True)
            characters = len(result["text"])
            pages = result["page_count"] or estimate_pages(characters)
            if pages > remaining:
                raise IngestError(f"The file has about {pages} pages; {remaining} remain in this session.", 413)
            if self.characters + characters > self.limits.session_chars:
                raise IngestError(f"A session holds at most {self.limits.session_chars:,} characters.", 413)
            doc_id = f"upload/{self.count}-{safe_stem(name)}"
            layout = {k: result[k] for k in ("regions", "pages", "sections", "page_count", "format", "parser")}
            title = result["title"] or Path(name).stem
            doc = Document(doc_id, title[:200], "upload", "uploaded by the user", result["text"], layout,
                           result["meta"])
            row = dict(doc_id=doc_id, title=doc.title, name=Path(name).name[:200], format=fmt,
                       parser=result["parser"], pages=pages, characters=characters, meta=result["meta"])
            self.docs[doc_id], self.files[doc_id] = doc, row
            try:
                self.rebuild()
            except Exception:
                del self.docs[doc_id], self.files[doc_id]  # the index in use is unchanged
                raise
            return row

    def remove(self, doc_id):
        with self.lock:
            if doc_id not in self.docs:
                raise KeyError(doc_id)
            del self.docs[doc_id], self.files[doc_id]
            self.rebuild()

    def rebuild(self):
        """Build a new index from the current documents and switch to it. The previous index is deleted one rebuild
        later, so a query that started on it can finish."""
        search = rag = out = None
        if self.docs:
            self.generation += 1
            out = self.root / f"index-{self.generation}"
            build(list(self.docs.values()), out, "session", self.embedder, self.summarize, self.revision,
                  cache=self.root / "summaries.sqlite", preset=self.preset, vectors=self.vectors)
            q = self.preset.query
            search = Search(Index(out, self.embedder, q["router"], q["route_min_score"], q["route_min_margin"]),
                            self.reranker)
            rag = Rag.from_preset(search, self.model, self.verify, self.preset) if self.model else None
        stale, self.previous, self.current = self.previous, self.current, out
        self.search, self.rag = search, rag
        if stale:
            shutil.rmtree(stale, ignore_errors=True)

    def close(self):
        """End the session: delete every text, vector and index."""
        with self.lock:
            self.closed = True
            self.docs.clear()
            self.files.clear()
            self.vectors.clear()
            self.search = self.rag = None
            shutil.rmtree(self.root, ignore_errors=True)
