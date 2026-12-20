"""Build corpus manifests and a shared, content-addressed UTF-8 text store."""
import hashlib
import json
import os
import tempfile
import unicodedata
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import unquote

CHECKED = "2026-12-11"
CUAD = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
NLI = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
SOURCES = {
    "cuad": ("https://www.atticusprojectai.org/cuad/", "CC BY 4.0"),
    "contractnli": ("https://stanfordnlp.github.io/contract-nli/", "CC BY 4.0"),
    "maud": ("https://www.atticusprojectai.org/maud/", "CC BY 4.0"),
    "privacy_qa": ("https://github.com/AbhilashaRavichander/PrivacyQA_EMNLP", "MIT (repository); policies retain their original terms"),
}
SHA = {
    "cuad": "88b694d99007d39777fa44cd72daf8297773d285dc3eab0091ba32078888d18e",
    "official": "27431be37db9b1db23f8ab790a42d076adb1f72d7f9e7562e36a10573405f88d",
    "contractnli": "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b",
}
RELEASE = "https://github.com/zeroentropy-ai/legalbenchrag#download"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def checked_zip(path, name, url=None):
    path = Path(path)
    if not path.exists() and url:
        with urllib.request.urlopen(url, timeout=180) as response:
            data = response.read()
        if digest(data) != SHA[name]:
            raise ValueError(f"{name} download checksum mismatch")
        atomic_write(path, data)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA[name]:
            raise ValueError(f"{name} archive checksum mismatch")
    return zipfile.ZipFile(path)


@dataclass
class Document:
    doc_id: str
    title: str
    source: str
    license: str
    text: str


def eval_docs(archive):
    with checked_zip(archive, "official") as z:
        for name in sorted(z.namelist()):
            if name.startswith("corpus/") and name.endswith(".txt"):
                doc_id = unicodedata.normalize("NFC", name[7:])
                source = doc_id.split("/")[0]
                # LegalBench-RAG measures spans after universal newline decoding.
                text = z.read(name).decode().replace("\r\n", "\n").replace("\r", "\n")
                yield Document(doc_id, unquote(Path(doc_id).stem), source, SOURCES[source][1], text)


def demo_docs(cuad, contractnli):
    with checked_zip(cuad, "cuad", CUAD) as z:
        for name in sorted(z.namelist()):
            if "/full_contract_txt/" in "/" + name and name.endswith(".txt") and "__MACOSX" not in name:
                title = Path(name).stem
                yield Document("cuad/" + Path(name).name, title, "cuad", "CC BY 4.0",
                               z.read(name).decode("utf-8-sig"))
    with checked_zip(contractnli, "contractnli", NLI) as z:
        for split in ("train", "dev", "test"):
            for d in json.loads(z.read(f"contract-nli/{split}.json"))["documents"]:
                yield Document(f"contractnli/{d['id']}.txt", unquote(d["file_name"]),
                               "contractnli", "CC BY 4.0", d["text"])


def build_manifest(name, documents, root, archives, overlap=None):
    root = Path(root)
    rows, seen, counts, matches = [], {}, {}, {}
    for doc in documents:
        data = doc.text.encode()
        sha = digest(data)
        counts[doc.source] = counts.get(doc.source, 0) + 1
        blob = root / "objects" / sha
        if not blob.exists():
            atomic_write(blob, data)
        row = asdict(doc)
        del row["text"]
        row.update(sha256=sha, characters=len(doc.text), source_url=SOURCES[doc.source][0],
                   license_checked=CHECKED)
        if name == "demo-cc" and sha in seen:
            seen[sha].setdefault("aliases", []).append(row)
            continue
        rows.append(row)
        seen[sha] = row
        if overlap and sha in overlap:
            matches[doc.doc_id] = overlap[sha]
    expected = ({"cuad": 510, "contractnli": 607} if name == "demo-cc" else
                {"cuad": 462, "maud": 150, "contractnli": 95, "privacy_qa": 7})
    if counts != expected or len({r["doc_id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected release contents for {name}: {counts}")
    manifest = dict(corpus=name, document_count=len(rows), source_counts=counts,
                    characters=sum(r["characters"] for r in rows), archives=archives,
                    checked=CHECKED, overlap_with_eval=matches, documents=rows)
    atomic_write(root / (name + ".json"), json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    return manifest


def load_manifest(path):
    path = Path(path)
    data = json.loads(path.read_bytes())
    for r in data["documents"]:
        raw = (path.parent / "objects" / r["sha256"]).read_bytes()
        if digest(raw) != r["sha256"]:
            raise ValueError(f"Text checksum mismatch: {r['doc_id']}")
        yield Document(**{k: r[k] for k in ("doc_id", "source", "title", "license")}, text=raw.decode())
