"""Shared helpers: hashing, atomic writes, JSON Lines, streaming JSON arrays, Parquet and TSV records, spans."""
import csv
import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path

CHECKED = "2026-12-24"  # date the pinned revisions, sizes and licenses were checked against their sources


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_blob_sha1(data):
    """The Git object ID of a file's content, which Hugging Face and GitHub list for files kept in Git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def dumps(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False)


def write_jsonl(path, rows):
    atomic_write(path, "".join(dumps(r) + "\n" for r in rows))


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path):
    return list(iter_jsonl(path))


def write_json(path, value):
    atomic_write(path, json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def iter_json_array(path, chunk=1 << 22):
    """Objects of a top-level JSON array, decoded one at a time (DocFinQA's training file is 3.6 GB)."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buffer, i = f.read(chunk), 0

        def skip(chars):
            nonlocal buffer, i
            while True:
                while i < len(buffer) and buffer[i] in chars:
                    i += 1
                if i < len(buffer):
                    return True
                more = f.read(chunk)
                if not more:
                    return False
                buffer, i = more, 0

        if not skip(" \t\r\n") or buffer[i] != "[":
            raise ValueError(f"{path} is not a JSON array")
        i += 1
        while True:
            if not skip(" \t\r\n,"):
                raise ValueError(f"{path} ends inside the array")
            if buffer[i] == "]":
                return
            try:
                value, end = decoder.raw_decode(buffer, i)
            except json.JSONDecodeError:
                more = f.read(chunk)
                if not more:
                    raise
                buffer, i = buffer[i:] + more, 0
                continue
            yield value
            i = end
            if i > chunk:
                buffer, i = buffer[i:], 0


def read_records(path):
    """Rows of a Parquet, JSON Lines, JSON (array, or an object with a "data" list) or tab-separated file."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq  # only needed for Parquet inputs
        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            first = f.read(64).lstrip()
        if first.startswith("["):
            return list(iter_json_array(path))
        data = json.loads(path.read_bytes())
        return data["data"] if isinstance(data, dict) and "data" in data else data
    if path.suffix == ".tsv":
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    raise ValueError(f"Unknown record format: {path.name}")


def nfc(value):
    return unicodedata.normalize("NFC", value)


def merge_spans(spans):
    """Sorted spans with overlapping or touching spans of the same document merged, as the LegalBench-RAG gold
    format requires (it rejects spans that touch)."""
    out = []
    for doc, a, b in sorted((d, int(a), int(b)) for d, a, b in spans if b > a):
        if out and out[-1][0] == doc and a <= out[-1][2]:
            out[-1][2] = max(out[-1][2], b)
        else:
            out.append([doc, a, b])
    return [tuple(s) for s in out]


def snippets(spans):
    """Gold spans in the LegalBench-RAG snippet format that the scorers read."""
    return [dict(file_path=d, span=[a, b]) for d, a, b in merge_spans(spans)]


def spans_of(row):
    return [(s["file_path"], s["span"][0], s["span"][1]) for s in row.get("snippets", [])]
