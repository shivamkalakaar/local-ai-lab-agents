import sqlite3
from contextlib import closing

from .corpus import digest


def cached_summary(cache, doc, summarize, revision):
    key = digest(("\0".join((revision, doc.doc_id, doc.title, doc.text))).encode())
    with closing(sqlite3.connect(cache, timeout=60)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS summaries (key TEXT PRIMARY KEY, text TEXT NOT NULL)")
        row = db.execute("SELECT text FROM summaries WHERE key=?", (key,)).fetchone()
        if row:
            return row[0]
        summary = " ".join(summarize(doc).split())
        if not summary:
            raise ValueError("Empty document summary")
        db.execute("INSERT OR IGNORE INTO summaries VALUES (?, ?)", (key, summary))
        return summary
