"""Download pinned source files and record their checksums.

Files are streamed to a temporary file beside the destination, checked against the pinned size and SHA-256 or Git
object ID, then moved into place. A file already present is checked and kept. raw/<source>/FETCH.json records the
repository, revision, URL, size and SHA-256 of every file. No request headers are recorded.
"""
import hashlib
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .common import CHECKED, git_blob_sha1, sha256_file, write_json
from .registry import SOURCES, File

USER_AGENT = "local-rag-bench/0.1 (dataset fetcher)"


class ChecksumError(ValueError):
    pass


def check(path, spec):
    """SHA-256 of a local file after checking it against its pin."""
    size = os.path.getsize(path)
    if size != spec.size:
        raise ChecksumError(f"{path.name}: {size} bytes, expected {spec.size}")
    sha = sha256_file(path)
    if spec.sha256 and sha != spec.sha256:
        raise ChecksumError(f"{path.name}: SHA-256 mismatch")
    if spec.git_sha1:
        h = hashlib.sha1(b"blob %d\0" % size)
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != spec.git_sha1:
            raise ChecksumError(f"{path.name}: Git object ID mismatch")
    return sha


def download(url, dest, spec, opener=urllib.request.urlopen, retries=4, wait=5.0, headers=None):
    dest = Path(dest)
    if dest.exists():
        try:
            return check(dest, spec)
        except ChecksumError:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=dict(headers or {"User-Agent": USER_AGENT}))
    for attempt in range(retries + 1):
        fd, part = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, opener(request, timeout=300) as response:
                shutil.copyfileobj(response, out, 1 << 20)
            sha = check(Path(part), spec)
            os.replace(part, dest)
            return sha
        except (urllib.error.URLError, OSError, ChecksumError) as error:
            os.path.exists(part) and os.unlink(part)
            if attempt == retries or isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404):
                raise
            time.sleep(wait * 2 ** attempt)


def fetch_source(name, raw, opener=urllib.request.urlopen, extra=()):
    """Fetch every pinned file of a source (and `extra` File pins of the same revision) into raw/<name>/."""
    source = SOURCES[name]
    root = Path(raw) / name
    records = []
    for spec in tuple(source.files) + tuple(extra):
        url = source.url(spec.path)
        sha = download(url, root / spec.path, spec, opener)
        records.append(dict(path=spec.path, url=url, size=spec.size, sha256=sha, git_sha1=spec.git_sha1))
        print(f"{name}: {spec.path} ok", flush=True)
    write_json(root / "FETCH.json", dict(source=name, host=source.host, repo=source.repo, revision=source.rev,
                                         license=source.license, checked=CHECKED, files=records))
    return root


def local(raw, name, path):
    """Path of a fetched file; fails clearly when the fetch step has not run."""
    p = Path(raw) / name / path
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run python -m bench fetch first")
    return p


def pin_bytes(path, data):
    """A File pin for bytes already in hand (used by tests and by the FinanceBench PDF list)."""
    return File(path, len(data), git_sha1=git_blob_sha1(data))
