"""The legal collections behind the Legal version: the LegalBench-RAG corpus (eval-714) and the CC BY 4.0 contract
collection of the hosted demonstration (demo-cc). Copied from the frozen legal research code, so that the Legal
version can be rebuilt without it."""
import hashlib
import json
import unicodedata
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import unquote

from .corpus import Document, atomic_write, digest, store, write_manifest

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
EXPECTED = {"demo-cc": {"cuad": 510, "contractnli": 607},
            "eval-714": {"cuad": 462, "maud": 150, "contractnli": 95, "privacy_qa": 7}}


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
                yield Document("cuad/" + Path(name).name, Path(name).stem, "cuad", "CC BY 4.0",
                               z.read(name).decode("utf-8-sig"))
    with checked_zip(contractnli, "contractnli", NLI) as z:
        for split in ("train", "dev", "test"):
            for d in json.loads(z.read(f"contract-nli/{split}.json"))["documents"]:
                yield Document(f"contractnli/{d['id']}.txt", unquote(d["file_name"]), "contractnli", "CC BY 4.0",
                               d["text"])


def build_manifest(name, documents, root, archives, overlap=None):
    rows, seen, counts, matches = [], {}, {}, {}
    for doc in documents:
        counts[doc.source] = counts.get(doc.source, 0) + 1
        row = store(root, doc)
        row.update(source_url=SOURCES[doc.source][0], license_checked=CHECKED)
        if name == "demo-cc" and row["sha256"] in seen:
            seen[row["sha256"]].setdefault("aliases", []).append(row)
            continue
        rows.append(row)
        seen[row["sha256"]] = row
        if overlap and row["sha256"] in overlap:
            matches[doc.doc_id] = overlap[row["sha256"]]
    if counts != EXPECTED[name]:
        raise ValueError(f"Unexpected release contents for {name}: {counts}")
    return write_manifest(root, name, rows, source_counts=counts, archives=archives, checked=CHECKED,
                          overlap_with_eval=matches)


def build(official, out, cuad=None, contractnli=None):
    out = Path(out)
    evaluation = build_manifest("eval-714", eval_docs(official), out, [dict(url=RELEASE, sha256=SHA["official"])])
    overlap = {}
    for row in evaluation["documents"]:
        overlap.setdefault(row["sha256"], []).append(row["doc_id"])
    demo = demo_docs(cuad or out / "CUAD_v1.zip", contractnli or out / "contract-nli.zip")
    build_manifest("demo-cc", demo, out, [dict(url=url, sha256=SHA[key])
                   for key, url in (("cuad", CUAD), ("contractnli", NLI))], overlap)
