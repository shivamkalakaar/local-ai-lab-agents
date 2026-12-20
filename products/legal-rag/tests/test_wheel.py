"""The built wheel carries the static interface, and the `legal-rag serve` entry serves it from the wheel.

Run `uv build` first (after `npm run build` in web/). The serve check replaces the model-backed services with the
fake index of tests/fakes.py and captures the application instead of starting uvicorn, so no model is loaded.
"""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
WHEEL = ROOT / "dist" / "legal_rag-0.1.0-py3-none-any.whl"
FONTS = ["source-serif-4-normal.woff2", "instrument-sans-normal.woff2", "jetbrains-mono-normal.woff2"]

SERVE = r'''
import os, sys
from pathlib import Path
from fastapi.testclient import TestClient
import uvicorn
import legal_rag, legal_rag.cli as cli
from fakes import TOKEN, make_engine

site, scratch = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
assert Path(legal_rag.__file__).resolve().is_relative_to(site), legal_rag.__file__
engine = make_engine(scratch)
captured = {}

def services(index, url, rerank, threshold, k=10, route_min_score=None, route_min_margin=None):
    captured["services"] = (index, url, route_min_score, route_min_margin)
    return engine, None

cli.services = services
uvicorn.run = lambda app, **options: captured.update(app=app, options=options)
os.environ["LEGAL_RAG_TOKEN"] = TOKEN
cli.main(["serve", "--index", "fake-index", "--port", "8123", "--route-min-score", "0.3"])
assert captured["services"] == ("fake-index", None, 0.3, 0.07), captured["services"]
assert captured["options"]["host"] == "127.0.0.1" and captured["options"]["port"] == 8123
with TestClient(captured["app"], base_url="http://localhost") as client:
    page = client.get("/")
    assert page.status_code == 200 and "<title>Legal RAG | Local AI Lab</title>" in page.text, page.text[:200]
    for name in sys.argv[3:]:
        font = client.get("/fonts/" + name)
        assert font.status_code == 200 and font.content[:4] == b"wOF2", name
    assert client.get("/api/health").status_code == 401
    assert client.get("/?token=" + TOKEN, follow_redirects=False).status_code == 303
    health = client.get("/api/health").json()
    assert health["documents"] == 2 and health["search_ready"] and not health["model_ready"]
print("served from", Path(legal_rag.__file__).parent)
'''


def built_wheel():
    if not WHEEL.exists():
        pytest.skip("Build the wheel first: npm run build in web/, then uv build")
    archive = zipfile.ZipFile(WHEEL)
    stale = [p.relative_to(ROOT).as_posix() for p in (ROOT / "legal_rag").glob("*.py")
             if archive.read(p.relative_to(ROOT).as_posix()) != p.read_bytes()]
    if stale:
        pytest.skip(f"The wheel predates the source ({', '.join(stale)}); rebuild it with uv build")
    return archive


def test_wheel_contains_static_interface():
    names = set(built_wheel().namelist())
    assert "legal_rag/static/index.html" in names
    assert any(n.startswith("legal_rag/static/_next/static/") and n.endswith(".js") for n in names)
    assert {f"legal_rag/static/fonts/{f}" for f in FONTS} <= names
    assert {f"legal_rag/static/fonts/OFL-{f}.txt" for f in ("sourceserif4", "instrumentsans", "jetbrainsmono")} <= names


def test_cli_serve_uses_interface_from_wheel(tmp_path):
    built_wheel().extractall(tmp_path / "site")
    script = tmp_path / "serve_check.py"
    script.write_text(SERVE)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "site"), str(ROOT / "tests")]))
    result = subprocess.run([sys.executable, script, tmp_path / "site", tmp_path / "index", *FONTS], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert str((tmp_path / "site" / "legal_rag").resolve()) in result.stdout
