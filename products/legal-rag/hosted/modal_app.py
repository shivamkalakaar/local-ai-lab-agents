"""Hosted Legal RAG demonstration on Modal: one L40S Sandbox per visitor, admitted by invite code.

The commands are listed in hosted/README.md. This file has not been run.

Each visitor's Sandbox runs llama-server with Gemma 4 31B-it (Q8_0) and the Legal RAG server over the prebuilt demo-cc
index (supervisor.py). All outbound traffic is blocked; the visitor reaches the server through Modal's encrypted
tunnel (inbound). Models and the index load from a read-only Volume. The Sandbox ends after SESSION_SECONDS, or after
IDLE_SECONDS without traffic.

Invite codes, sessions and the Sandbox image id live in this demonstration's own Dict (STATE_DICT). Spending is
booked in the ledger shared with the hosted Local Coder demonstration (ledger.SHARED_DICT, key ledger:YYYY-MM), so
the two demonstrations together stay within one monthly cap (ledger.DOLLAR_CAP).
"""
# No `from __future__ import annotations`: FastAPI must resolve the handler types defined inside broker().
import hashlib
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger  # noqa: E402
import supervisor  # noqa: E402

APP_NAME = "legal-rag-demo"
STATE_DICT = "legal-rag-demo-state"
VOLUME = "legal-rag-demo-assets"
PRODUCT = "lr-demo"  # Sandbox tag and invite-code tag; Sandbox names start with "lr-"
WHEEL = HERE / "build" / "legal_rag-0.1.0-py3-none-any.whl"  # uv build --wheel -o hosted/build

GGUF = supervisor.GGUF.name
GGUF_REPO = "unsloth/gemma-4-31B-it-GGUF"
GGUF_REVISION = "c1ac76e99d5513b141e8adde7288b85c3f9c32ec"
GGUF_SHA = "d5808e5874e660a85ab45b2da00c9e3b4a003621249a333772232d1a703e4d67"  # same digest as farmshare/common.sh
# llama.cpp release archives and digests used by the hosted Local Coder demonstration (known to run on Modal).
# FarmShare used build b12949; the smoke run checks that this build loads the Gemma 4 file.
# Same llama.cpp build as the FarmShare summaries and evaluation jobs (b13146, verified loading this GGUF on an L40S).
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13146/"
LLAMA_ARCHIVES = {
    "llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz": "70791e56bc2887a4d1639b2080a86dfd4e47e153d3e7566e84cc75e0105594c0",
    "cudart-llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz": "413ff751602f8c267e48c8836a08092123f1173ef3d1d93e52b673f029908d23",
}

GPU, CPU, MEMORY = "L40S", 4.0, (16384, 32768)  # ledger.DOLLARS_PER_SECOND assumes 4 cores and 16 GiB
IDLE_SECONDS = 5 * 60
MAX_LIVE = 2
# The configuration frozen on the dev split (2026-12-14) and evaluated in Study S9: pipeline mode, routing thresholds
# 0.58 / 0.00 (eval/route_sweep.py), the reranker, k = 20 and support threshold 0.0 (eval/threshold_sweep.py).
CONFIG = {"LR_THRESHOLD": "0", "LR_ROUTE_MIN_SCORE": "0.58", "LR_ROUTE_MIN_MARGIN": "0", "LR_RERANK": "1",
          "LR_K": "20"}  # frozen 2026-12-14 (Study S9); the interface still flags claims scoring below 0.5
# Pages origin(s) are read when deploying, e.g. LR_PAGES_ORIGINS=https://<site host> modal deploy hosted/modal_app.py
PAGES_ORIGINS = [o for o in os.environ.get("LR_PAGES_ORIGINS", "").split(",") if o] + [
    "http://127.0.0.1:8765", "http://localhost:8765"]

app = modal.App(APP_NAME)
assets = modal.Volume.from_name(VOLUME, create_if_missing=True)
state = modal.Dict.from_name(STATE_DICT, create_if_missing=True)
shared = modal.Dict.from_name(ledger.SHARED_DICT, create_if_missing=True)
NO_EGRESS = modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()])

_fetch = " && ".join(
    f"curl -fsSL -o /tmp/{name} {LLAMA}{name} && echo '{digest}  /tmp/{name}' | sha256sum -c - "
    f"&& tar -xzf /tmp/{name} -C /opt/llama && rm /tmp/{name}"
    for name, digest in LLAMA_ARCHIVES.items())
sandbox_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "libgomp1")
    .run_commands(
        "mkdir -p /opt/llama/bin",
        _fetch,
        "ln -sf $(find /opt/llama -name llama-server -type f | head -1) /opt/llama/bin/llama-server",
        "find /opt/llama -name '*.so*' -printf '%h\\n' | sort -u > /etc/ld.so.conf.d/llama.conf && ldconfig",
    )
    .add_local_file(WHEEL, f"/opt/lr/{WHEEL.name}", copy=True)
    .run_commands(f"pip install --no-cache-dir '/opt/lr/{WHEEL.name}[models]'")
    .add_local_file(HERE / "supervisor.py", "/opt/lr/supervisor.py", copy=True)
    .add_local_python_source("ledger", "supervisor")  # modal_app imports both at module level
)
broker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]>=0.115")
    .env({"LR_PAGES_ORIGINS": os.environ.get("LR_PAGES_ORIGINS", "")})
    .add_local_python_source("ledger", "supervisor")
)


def sandbox_env(token):
    return {"LEGAL_RAG_TOKEN": token, "HF_HOME": "/assets/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false", **CONFIG}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


@app.function(image=sandbox_image, volumes={"/assets": assets}, timeout=3 * 3600,
              secrets=[modal.Secret.from_name("huggingface")])
def download_models():
    """Download the generator (SHA-256 checked) and the pinned embedder, reranker and verifier into the Volume.
    EmbeddingGemma is gated, so the Secret "huggingface" holds an HF_TOKEN whose account accepted its terms. The
    token exists only in this function, never in a visitor's Sandbox."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import hf_hub_download, snapshot_download
    from legal_rag.models import EMBEDDER, RERANKER, VERIFIER
    target = supervisor.GGUF
    if not target.exists():
        hf_hub_download(GGUF_REPO, GGUF, revision=GGUF_REVISION, local_dir=str(target.parent))
    if sha256(target) != GGUF_SHA:
        target.unlink()
        assets.commit()
        raise RuntimeError("Checksum mismatch; the file was removed.")
    folders = {name: snapshot_download(name, revision=revision, cache_dir="/assets/hf/hub")
               for name, revision in (EMBEDDER, RERANKER, VERIFIER)}
    assets.commit()
    return {"gguf": GGUF, "bytes": target.stat().st_size, "sha256_ok": True, "snapshots": folders}


@app.function(image=sandbox_image, volumes={"/assets": assets.read_only()}, timeout=1800)
def check_assets(verify_sha: bool = True):
    """Confirm the Volume layout before the smoke run: generator digest, pinned model snapshots, demo-cc index."""
    import json
    from legal_rag.models import EMBEDDER, RERANKER, VERIFIER
    problems, report = [], {}
    if not supervisor.GGUF.is_file():
        problems.append("generator file missing")
    elif verify_sha and sha256(supervisor.GGUF) != GGUF_SHA:
        problems.append("generator checksum mismatch")
    for name, revision in (EMBEDDER, RERANKER, VERIFIER):
        folder = Path("/assets/hf/hub") / ("models--" + name.replace("/", "--")) / "snapshots" / revision
        report[name] = folder.is_dir()
        if not folder.is_dir():
            problems.append(f"{name} at {revision} missing")
    manifest_path = supervisor.INDEX / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_bytes())
        report["index"] = manifest
        if manifest.get("corpus") != "demo-cc" or manifest.get("embedder") != "/".join(EMBEDDER):
            problems.append("index is not the demo-cc build with the pinned embedder")
    else:
        problems.append("demo-cc index missing")
    if problems:
        raise RuntimeError("; ".join(problems))
    return report


@app.local_entrypoint()
def publish_image():
    """Build the Sandbox image from this machine and record its id. The broker cannot rebuild it in the cloud,
    because the build copies local files (the wheel and supervisor.py). Run again after changing either."""
    with modal.enable_output():
        sandbox_image.build(app)
    state.put("image_id", sandbox_image.object_id)
    print("Sandbox image", sandbox_image.object_id)


def create_sandbox(name, token):
    image_id = state.get("image_id")
    if not image_id:
        raise RuntimeError("No Sandbox image recorded; run publish_image.")
    return modal.Sandbox.create(
        "python", "/opt/lr/supervisor.py",
        app=app, name=name, tags={"product": PRODUCT}, image=modal.Image.from_id(image_id),
        gpu=GPU, cpu=CPU, memory=MEMORY, volumes={"/assets": assets.read_only()},
        outbound_policy=NO_EGRESS, encrypted_ports=[8000], env=sandbox_env(token),
        timeout=ledger.SESSION_SECONDS, idle_timeout=IDLE_SECONDS)


@app.function(image=broker_image, max_containers=1, timeout=120)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def broker():
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    class StartBody(BaseModel):
        code: str = ""

    class EndBody(BaseModel):
        session: str = ""

    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=PAGES_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    # One broker container (max_containers=1), so this lock serializes check-and-reserve within Legal RAG. The
    # Local Coder broker writes the same ledger key without this lock; see hosted/README.md.
    lock = threading.Lock()

    def live_count():
        return sum(1 for sb in modal.Sandbox.list(tags={"product": PRODUCT}) if sb.poll() is None)

    def client_ip(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "")
        return (forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown"))[:64]

    def note_failure(ip):
        for key, limit in ((f"fail:{ip}:{int(time.time() // 900)}", 5), (f"fail:all:{int(time.time() // 3600)}", 50)):
            count = (state.get(key) or 0) + 1
            state.put(key, count)
            if count > limit:
                raise HTTPException(429, "Too many unsuccessful attempts. Retry later.")

    @api.get("/api/health")
    def health():
        return {"paused": ledger.would_exceed(shared, ledger.ledger_key()),
                "session_minutes": ledger.SESSION_SECONDS // 60}

    # Plain (non-async) handlers run in a thread pool, where Modal's blocking calls are allowed.
    @api.post("/api/start")
    def start(body: StartBody, request: Request):
        code = body.code[:64]
        ip = client_ip(request)
        if (state.get(f"fail:{ip}:{int(time.time() // 900)}") or 0) >= 5:
            raise HTTPException(429, "Too many unsuccessful attempts. Retry later.")
        digest = ledger.code_hash(code)
        with lock:
            entry = state.get(f"code:{digest}") if code else None
            if not entry or entry.get("revoked") or entry.get("product") != PRODUCT:
                note_failure(ip)
                raise HTTPException(403, "The invite code is not valid.")
            current = state.get(f"live:{digest}")
            if current:  # the same code again, e.g. after a page reload: reconnect to the live session
                record = state.get(f"sess:{current}")
                if record and not record.get("settled") and \
                        modal.Sandbox.from_id(record["sandbox_id"]).poll() is None:
                    return {"session": current}
                if record:
                    ledger.close_session(shared, state, current, record, time.time())
                state.pop(f"live:{digest}", None)
            if entry["used"] >= entry["limit"]:
                raise HTTPException(403, "The invite code has no remaining sessions.")
            if live_count() >= MAX_LIVE:
                raise HTTPException(503, "All demonstration GPUs are in use. Retry in a few minutes.")
            month = ledger.ledger_key()
            try:
                reserved = ledger.reserve(shared, month)
            except ledger.CapReached:
                raise HTTPException(503, "The demonstration is paused until the next calendar month.") from None
            entry["used"] += 1
            state.put(f"code:{digest}", entry)
            key, token = secrets.token_urlsafe(24), secrets.token_urlsafe(32)
            try:
                sandbox = create_sandbox(f"lr-{digest[:16]}-{entry['used']}", token)
            except Exception as error:  # give back the session and the reservation
                print("Sandbox creation failed:", repr(error))
                entry["used"] -= 1
                state.put(f"code:{digest}", entry)
                ledger.refund(shared, month, reserved)
                raise HTTPException(503, "The session could not be started. Retry in one minute.") from None
            state.put(f"sess:{key}", {"sandbox_id": sandbox.object_id, "code": digest, "token": token,
                                      "created": time.time(), "ledger": month, "rate": ledger.DOLLARS_PER_SECOND,
                                      "reserved": reserved, "host": None, "linked": False, "settled": False})
            state.put(f"live:{digest}", key)
        return {"session": key}

    @api.get("/api/status")
    def status(session: str):
        session = session[:64]
        record = state.get(f"sess:{session}")
        if not record:
            raise HTTPException(404, "Unknown session.")
        if record.get("settled"):
            return {"state": "ended"}
        sandbox = modal.Sandbox.from_id(record["sandbox_id"])
        if sandbox.poll() is not None:
            with lock:  # a session that ended before search worked gives the code's use back
                ledger.close_session(shared, state, session, record, time.time(), return_use=not record["linked"])
            return {"state": "ended"}
        if not record["host"]:
            try:
                url = sandbox.tunnels(timeout=5)[8000].url
            except Exception:  # the tunnel is not ready yet
                return {"state": "scheduling"}
            host = urlsplit(url).hostname
            proc = sandbox.exec("sh", "-c", 'mkdir -p /tmp/lr && printf %s "$1" > /tmp/lr/public-host.tmp '
                                '&& mv /tmp/lr/public-host.tmp /tmp/lr/public-host', "sh", host, timeout=20)
            proc.wait()
            record["host"] = host
            state.put(f"sess:{session}", record)
        proc = sandbox.exec("cat", "/tmp/lr/state", timeout=20)
        stage = proc.stdout.read().strip() or "scheduling"
        proc.wait()
        if stage.startswith("failed"):
            sandbox.terminate()
            with lock:
                ledger.close_session(shared, state, session, record, time.time(), return_use=not record["linked"])
            return {"state": "failed", "detail": stage[len("failed: "):]}
        reply = {"state": stage, "remaining_seconds": max(0, int(record["created"] + ledger.SESSION_SECONDS
                                                                 - time.time()))}
        if supervisor.link_ready(stage):  # search works from search-ready on; answers follow at ready
            if not record["linked"]:
                record["linked"] = True
                state.put(f"sess:{session}", record)
            reply["url"] = f"https://{record['host']}/?token={record['token']}"
        return reply

    @api.post("/api/end")
    def end(body: EndBody):
        session = body.session[:64]
        record = state.get(f"sess:{session}")
        if not record:
            raise HTTPException(404, "Unknown session.")
        modal.Sandbox.from_id(record["sandbox_id"]).terminate()
        with lock:
            ledger.close_session(shared, state, session, record, time.time())
        return {"state": "ended"}

    return api


@app.function(image=broker_image, schedule=modal.Period(minutes=10), timeout=300)
def sweep():
    """Settle sessions whose Sandbox ended without an End request, and rewrite invite codes so that inactivity does
    not expire them. The shared ledger entry is kept active by Local Coder's own sweep; this function does not write
    it, to avoid a second writer outside the broker."""
    now = time.time()
    for key in [str(k) for k in state.keys()]:
        value = state.get(key)
        if key.startswith("sess:") and value and not value.get("settled"):
            if now - value["created"] > ledger.RESERVED_SECONDS or \
                    modal.Sandbox.from_id(value["sandbox_id"]).poll() is not None:
                ledger.close_session(shared, state, key[5:], value, now)
        elif key.startswith("code:") and value:
            state.put(key, value)
