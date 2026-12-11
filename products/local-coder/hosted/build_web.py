"""Build the web export (web/out) with Node 22 in a Modal CPU container, for machines without a recent Node.

    modal run hosted/build_web.py        # replaces web/out with the fresh build
"""
import io
import shutil
import tarfile
from pathlib import Path

import modal

WEB = Path(__file__).resolve().parent.parent / "web"
image = (modal.Image.from_registry("node:22-bookworm-slim", add_python="3.12")
         .add_local_dir(WEB, "/web", copy=True, ignore=["node_modules", "out", ".next", "public/editor"]))
app = modal.App("local-coder-web-build")


@app.function(image=image, timeout=900, cpu=4.0, memory=8192)
def build() -> bytes:
    import subprocess
    subprocess.run(["npm", "ci", "--no-audit", "--no-fund"], cwd="/web", check=True)
    subprocess.run(["npm", "run", "build"], cwd="/web", check=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add("/web/out", arcname="out")
    return buffer.getvalue()


@app.local_entrypoint()
def main():
    data = build.remote()
    shutil.rmtree(WEB / "out", ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(WEB, filter="data")
    print("web/out rebuilt:", sum(1 for _ in (WEB / "out").rglob("*")), "files")
