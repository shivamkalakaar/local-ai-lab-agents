"""Offline tests for the pinned registry, the fetcher and the bench command line (no network)."""
import hashlib
import io
import json
import re
import urllib.error

import pytest

from bench import __main__ as cli
from bench import fetch
from bench.common import git_blob_sha1
from bench.registry import DATASETS, SOURCES, File, Source

URL = "https://example.invalid/x"
DATA = b"question\tanswer\nwho\tme\n"


class Opener:
    """Stands in for urllib.request.urlopen: serves fixed bytes or raises, and counts calls."""

    def __init__(self, body=DATA, error=None):
        self.body, self.error, self.calls, self.headers = body, error, 0, []

    def __call__(self, request, timeout):
        self.calls += 1
        self.headers.append(dict(request.header_items()))
        if self.error:
            raise self.error
        return io.BytesIO(self.body)


def leftovers(folder):
    return [p.name for p in folder.rglob("*.part")]


def test_registry_pins_are_complete():
    for name, source in SOURCES.items():
        assert source.host in ("hf", "github") and re.fullmatch(r"[0-9a-f]{40}", source.rev), name
        assert source.license and source.homepage.startswith("https://"), name
        for spec in source.files:
            assert spec.size > 0, (name, spec.path)
            assert spec.sha256 or spec.git_sha1, (name, spec.path)
            assert spec.sha256 is None or re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
            assert spec.git_sha1 is None or re.fullmatch(r"[0-9a-f]{40}", spec.git_sha1)
    for d in DATASETS.values():
        assert d.sources and all(s in SOURCES for s in d.sources), d.name
        assert d.kind in ("spans", "search", "check") and d.license and d.use
    noncommercial = [d.name for d in DATASETS.values() if "NC" in d.license]
    assert noncommercial and all("never train" in DATASETS[n].use for n in noncommercial)


def test_source_urls_pin_the_revision():
    hf = SOURCES["multihoprag"]
    assert hf.url("corpus.json") == f"https://huggingface.co/datasets/{hf.repo}/resolve/{hf.rev}/corpus.json"
    gh = SOURCES["finqa"]
    assert gh.url("dataset/dev.json") == f"https://raw.githubusercontent.com/{gh.repo}/{gh.rev}/dataset/dev.json"


def test_download_checks_size_and_git_object_id(tmp_path):
    spec = fetch.pin_bytes("data/x.tsv", DATA)
    dest = tmp_path / "raw" / "data" / "x.tsv"
    sha = fetch.download("https://example.invalid/x", dest, spec, Opener(), wait=0)
    assert sha == hashlib.sha256(DATA).hexdigest() and dest.read_bytes() == DATA
    assert leftovers(tmp_path) == []


def test_download_checks_sha256_pins(tmp_path):
    good = File("x.bin", len(DATA), sha256=hashlib.sha256(DATA).hexdigest())
    assert fetch.download(URL, tmp_path / "x.bin", good, Opener(), wait=0)
    bad = File("y.bin", len(DATA), sha256="0" * 64)
    with pytest.raises(fetch.ChecksumError, match="SHA-256"):
        fetch.download(URL, tmp_path / "y.bin", bad, Opener(), retries=0, wait=0)


def test_valid_existing_file_is_kept_without_a_request(tmp_path):
    dest = tmp_path / "x.tsv"
    dest.write_bytes(DATA)
    opener = Opener(error=AssertionError("no request expected"))
    assert fetch.download(URL, dest, fetch.pin_bytes("x.tsv", DATA), opener, wait=0)
    assert opener.calls == 0


def test_corrupt_existing_file_is_replaced(tmp_path):
    dest = tmp_path / "x.tsv"
    dest.write_bytes(b"truncated")
    opener = Opener()
    fetch.download(URL, dest, fetch.pin_bytes("x.tsv", DATA), opener, wait=0)
    assert opener.calls == 1 and dest.read_bytes() == DATA


def test_wrong_content_is_retried_then_refused(tmp_path):
    opener = Opener(body=DATA.replace(b"me", b"us"))  # same size, different content
    with pytest.raises(fetch.ChecksumError, match="Git object ID"):
        fetch.download(URL, tmp_path / "x.tsv", fetch.pin_bytes("x.tsv", DATA), opener, retries=2, wait=0)
    assert opener.calls == 3
    assert not (tmp_path / "x.tsv").exists() and leftovers(tmp_path) == []


def test_missing_file_is_not_retried(tmp_path):
    opener = Opener(error=urllib.error.HTTPError(URL, 404, "Not Found", {}, None))
    with pytest.raises(urllib.error.HTTPError):
        fetch.download(URL, tmp_path / "x.tsv", fetch.pin_bytes("x.tsv", DATA), opener, retries=3, wait=0)
    assert opener.calls == 1


def test_fetch_source_records_checksums_but_no_headers(tmp_path, monkeypatch):
    spec = File("data/x.tsv", len(DATA), git_sha1=git_blob_sha1(DATA))
    monkeypatch.setitem(fetch.SOURCES, "tiny", Source("hf", "org/tiny", "a" * 40, (spec,), "CC0", "https://x"))
    opener = Opener()
    root = fetch.fetch_source("tiny", tmp_path, opener)
    record = json.loads((root / "FETCH.json").read_text())
    assert record["revision"] == "a" * 40 and record["license"] == "CC0"
    assert record["files"] == [dict(path="data/x.tsv", url=f"https://huggingface.co/datasets/org/tiny/resolve/{'a' * 40}"
                                    "/data/x.tsv", size=len(DATA), sha256=hashlib.sha256(DATA).hexdigest(),
                                    git_sha1=spec.git_sha1)]
    assert opener.headers[0] == {"User-agent": fetch.USER_AGENT}
    assert "agent" not in json.dumps(record).lower()
    with pytest.raises(FileNotFoundError, match="bench fetch"):
        fetch.local(tmp_path, "tiny", "data/missing.tsv")
    assert fetch.local(tmp_path, "tiny", "data/x.tsv").read_bytes() == DATA


def test_cli_resolves_datasets_to_sources():
    assert cli.source_names(["docfinqa", "finqa", "mteb-nq"]) == ["docfinqa", "finqa", "mteb-nq"]
    assert cli.source_names(["hotpotqa", "beir-hotpotqa"]) == ["hotpot_qa", "mteb-hotpotqa"]
    with pytest.raises(SystemExit, match="Unknown dataset"):
        cli.source_names(["no-such-set"])


def test_cli_list(capsys):
    cli.main(["list"])
    out = capsys.readouterr().out
    assert all(name in out for name in DATASETS) and "GB pinned" in out


def test_cli_fetch_reports_failed_sources(tmp_path, monkeypatch):
    def fake(name, raw):
        if name == "finqa":
            raise fetch.ChecksumError("dev.json: SHA-256 mismatch")
        return tmp_path / name

    monkeypatch.setattr(fetch, "fetch_source", fake)
    with pytest.raises(SystemExit, match="1 of 2 source"):
        cli.main(["fetch", "--raw", str(tmp_path), "docfinqa"])
    cli.main(["fetch", "--raw", str(tmp_path), "multihoprag"])
