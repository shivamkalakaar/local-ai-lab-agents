"""Repeat parity against the original archives where the private run cache is available."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eval.split import generate
from legal_rag.corpus import SHA, RELEASE, build_manifest, eval_docs

CACHE = Path.home() / "Library/Caches/Tinkering"
OFFICIAL = CACHE / "legalbench-rag/official.zip"


def call(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    train = OFFICIAL.parent / "train-v1"
    if not OFFICIAL.exists() or not train.is_dir():
        pytest.skip("Release archive and c08/c09 are required for the historical parity check")
    out = tmp_path_factory.mktemp("splits")
    sets = generate(OFFICIAL, train, Path(__file__).parents[1] / "eval/subset100.json", out)
    assert (len(sets["dev"]), len(sets["test"])) == (1310, 5579)
    return out


def test_s3_saved_runs(split, tmp_path):
    shards = sorted((CACHE / "legal-runs/gemma").glob("20*-legal-s*of8"))
    if not shards:
        pytest.skip("S3 reference outputs are required")
    out = tmp_path / "score.json"
    call("eval.score", "--gold", split / "gold/mini776.jsonl", "--s3", *shards, "--out", out)
    report = json.loads(out.read_bytes())
    for h, expected in (("ours", ("65.2%", "53.5%")), ("mini", ("68.9%", "59.3%"))):
        r = report["google/gemma-4-31b-it/" + h + "/r1"]
        assert r["missing"] == 0
        assert (f"{r['precision']:.1%}", f"{r['recall']:.1%}") == expected


def test_mini_bm25_shard_resume(split, tmp_path):
    build_manifest("eval-714", eval_docs(OFFICIAL), tmp_path, [dict(url=RELEASE, sha256=SHA["official"])])
    args = ["--questions", split / "mini776.jsonl", "--corpus", tmp_path / "eval-714.json", "--mode", "bm25",
            "--out", tmp_path / "pred", "--documents", split / "mini-documents.json"]
    call("eval.run", *args, "--shard", "1/2")
    previously_done = next((tmp_path / "pred").glob("*/*.json"))
    before = previously_done.stat().st_mtime_ns
    call("eval.run", *args, "--resume")
    assert previously_done.stat().st_mtime_ns == before
    out = tmp_path / "result.json"
    call("eval.score", "--gold", split / "gold/mini776.jsonl", "--predictions", tmp_path / "pred", "--out", out)
    r = json.loads(out.read_bytes())["bm25"]
    assert r["missing"] == 0 and r["errors"] == 0
    assert (f"{r['precision']:.2%}", f"{r['recall']:.2%}") == ("4.10%", "14.26%")
