"""Hosted Local Coder demonstration on Modal: one L4 Sandbox per visitor, admitted by invite code.

    modal run hosted/modal_app.py::download_weights   # once: Inkling 2 Mini Q4_K_XL into a Volume, SHA-256 checked
    modal deploy hosted/modal_app.py                  # broker + image; prints the broker URL for docs/demo/
    python hosted/codes.py add --label "YC partner" --limit 3

Each visitor's Sandbox runs llama-server and the Local Coder workspace together (entrypoint.sh, prepare.py). The
workspace is the sample project, an empty folder, a gallery challenge, a public GitHub repository or an uploaded zip
archive. The visitor's browser loads the chat page from the Sandbox itself (the wheel includes web/out), so the
workspace API is never called across origins and the Sandbox needs no CORS; only the broker allows PAGES_ORIGINS.
Outbound traffic is limited to package registries and GitHub (PACKAGE_SITES), and the Sandbox ends after
SESSION_SECONDS or IDLE_SECONDS without traffic. The broker keeps codes, sessions and a monthly spending ledger in one Modal Dict and refuses new sessions once the ledger reaches DOLLAR_CAP (below Modal's $30
monthly credit, leaving room for image builds, tests and the broker itself).
"""
# No `from __future__ import annotations`: FastAPI must resolve the handler types defined inside broker().
import hashlib
import io
import json
import re
import secrets
import stat
import zipfile
import threading
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import modal

APP_NAME = "local-coder-demo"
HERE = Path(__file__).resolve().parent
WHEEL = HERE / "build" / "local_coder-0.1.0-py3-none-any.whl"  # uv build --wheel -o hosted/build

GGUF = "Inkling-2-Mini-UD-Q4_K_XL.gguf"
GGUF_REPO = "unsloth/Inkling-2-Mini-GGUF"
# Models a visitor can choose (web/public/models.json has the display details). entrypoint.sh serves GGUF; offering
# another model needs its weights in the Volume and a matching start in entrypoint.sh.
MODELS = {"inkling-2-mini": {"name": "Inkling 2 Mini", "gguf": GGUF}}
DEFAULT_MODEL = "inkling-2-mini"
GGUF_SHA = "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"  # same file as FarmShare check c2_l4_check
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b12931/"
LLAMA_ARCHIVES = {  # notebook cell 3
    "llama-b12931-bin-ubuntu-cuda-12.8-x64.tar.gz": "4567c9258988058e748a36158d93241c247f9ed247e15bedcb441609d73e393e",
    "cudart-llama-b12931-bin-ubuntu-cuda-12.8-x64.tar.gz": "51f8df7acbcacb63292a989f7690e37ca75676f6f26245c4e9671e130dfba28a",
}

# Toolchains for the agent's commands, installed under /usr/local so the jail (which mounts /usr read-only) sees them.
GO = ("https://go.dev/dl/go1.27.5.linux-amd64.tar.gz", "174b28eaedab04ef98bf14ee72d24122d14f66fcde618c76028b61d9f88fff91")
NODE = ("https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.xz",
        "d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2")
RUSTUP = ("https://static.rust-lang.org/rustup/archive/1.29.3/x86_64-unknown-linux-gnu/rustup-init",
          "b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55")
RUST = "1.93.1"  # the benchmark's Rust version
# Destinations reachable from a Sandbox (TLS on port 443, matched by server name); every other connection is blocked.
PACKAGE_SITES = [
    "pypi.org", "files.pythonhosted.org",                                   # pip
    "registry.npmjs.org",                                                   # npm
    "crates.io", "index.crates.io", "static.crates.io",                     # cargo
    "proxy.golang.org", "sum.golang.org",                                   # go
    "repo.maven.apache.org", "repo1.maven.org",                             # maven, gradle
    "services.gradle.org", "downloads.gradle.org", "plugins.gradle.org", "plugins-artifacts.gradle.org",
    "github.com", "codeload.github.com",                                    # clones of public repositories
    "objects.githubusercontent.com", "release-assets.githubusercontent.com",  # gradle wrapper distributions
]
ZIP_BYTES, UNPACKED_BYTES, ZIP_FILES = 10 * 2**20, 50 * 2**20, 5000  # same limits as prepare.py
GITHUB = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}?(\.git)?/?$")

COLD_START_SAMPLES = 20  # recent measured cold starts behind the status estimate (eta_seconds)
SESSION_SECONDS = 20 * 60
IDLE_SECONDS = 5 * 60
MAX_LIVE = 2
DOLLAR_CAP = 25.0
# Upper estimate per Sandbox-second: L4 $0.000206 + 4 cores x $0.0000394 + 16 GiB x $0.0000067 (pricing page,
# 2026-12-10), rounded up. Replace with the measured rate from Modal's usage page after the first sessions.
DOLLARS_PER_SECOND = 0.0005
PAGES_ORIGINS = ["https://shivamkalakaar.github.io", "http://127.0.0.1:8765", "http://localhost:8765"]

app = modal.App(APP_NAME)
weights = modal.Volume.from_name("local-coder-weights", create_if_missing=True)
state = modal.Dict.from_name("local-coder-demo-state", create_if_missing=True)
# Modal refuses block_network together with an open port, so outbound traffic is limited with a policy instead; the
# visitor reaches the workspace through the encrypted tunnel (inbound).
PACKAGE_ACCESS = modal.OutboundPolicy(routes=[modal.OutboundRoute.tls(domains=PACKAGE_SITES),
                                              modal.OutboundRoute.any().block()])

_fetch = " && ".join(
    f"curl -fsSL -o /tmp/{name} {LLAMA}{name} && echo '{digest}  /tmp/{name}' | sha256sum -c - "
    f"&& tar -xzf /tmp/{name} -C /opt/llama && rm /tmp/{name}"
    for name, digest in LLAMA_ARCHIVES.items())
sandbox_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("bubblewrap", "curl", "git", "libgomp1", "xz-utils", "unzip", "build-essential", "cmake",
                 "pkg-config", "libssl-dev", "libboost-dev", "default-jdk-headless", "maven")
    .run_commands(
        "mkdir -p /opt/llama/bin",
        _fetch,
        # One bin path and a linker entry for every folder that holds the build's shared libraries.
        "ln -sf $(find /opt/llama -name llama-server -type f | head -1) /opt/llama/bin/llama-server",
        "find /opt/llama -name '*.so*' -printf '%h\\n' | sort -u > /etc/ld.so.conf.d/llama.conf && ldconfig",
    )
    .run_commands(
        f"curl -fsSL -o /tmp/go.tgz {GO[0]} && echo '{GO[1]}  /tmp/go.tgz' | sha256sum -c - "
        "&& tar -C /usr/local -xzf /tmp/go.tgz && rm /tmp/go.tgz && ln -sf /usr/local/go/bin/go /usr/local/go/bin/gofmt /usr/local/bin/",
        f"curl -fsSL -o /tmp/node.txz {NODE[0]} && echo '{NODE[1]}  /tmp/node.txz' | sha256sum -c - && mkdir -p /usr/local/node "
        "&& tar -C /usr/local/node --strip-components=1 -xJf /tmp/node.txz && rm /tmp/node.txz "
        "&& ln -sf /usr/local/node/bin/node /usr/local/node/bin/npm /usr/local/node/bin/npx /usr/local/bin/",
        # The toolchain's own binaries go on PATH (not rustup's proxies), so nothing needs to write to RUSTUP_HOME.
        f"curl -fsSL -o /tmp/rustup-init {RUSTUP[0]} && echo '{RUSTUP[1]}  /tmp/rustup-init' | sha256sum -c - "
        f"&& chmod +x /tmp/rustup-init && RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo /tmp/rustup-init -y "
        f"--no-modify-path --profile minimal --default-toolchain {RUST} --component rustfmt,clippy && rm /tmp/rustup-init "
        f"&& ln -sf /usr/local/rustup/toolchains/{RUST}-x86_64-unknown-linux-gnu/bin/* /usr/local/bin/",
        # The agent's pip installs go to this venv (first on PATH in the jail); pytest is preinstalled.
        "python -m venv /cache/venv && /cache/venv/bin/pip install --no-cache-dir -q 'pytest>=8,<9'",
    )
    .pip_install("huggingface_hub>=0.24,<2")
    .add_local_file(WHEEL, "/opt/lc/" + WHEEL.name, copy=True)
    .run_commands(f"pip install --no-cache-dir /opt/lc/{WHEEL.name}")
    .add_local_file(HERE / "entrypoint.sh", "/opt/lc/entrypoint.sh", copy=True)
    .add_local_file(HERE / "prepare.py", "/opt/lc/prepare.py", copy=True)
    .add_local_file(HERE / "llama.sh", "/opt/lc/llama.sh", copy=True)
)
broker_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]>=0.115")


@app.function(image=sandbox_image, volumes={"/models": weights}, timeout=3600)
def download_weights():
    """Download the model once into the Volume and check it against the SHA-256 used on FarmShare."""
    from huggingface_hub import HfApi, hf_hub_download
    target = Path("/models") / GGUF
    if not target.exists():
        info = HfApi().model_info(GGUF_REPO, files_metadata=True, token=False)
        hf_hub_download(GGUF_REPO, GGUF, revision=info.sha, local_dir="/models", token=False)
    digest = hashlib.sha256()
    with target.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != GGUF_SHA:
        target.unlink()
        weights.commit()
        raise RuntimeError("Checksum mismatch; the file was removed.")
    weights.commit()
    return {"file": GGUF, "bytes": target.stat().st_size, "sha256_ok": True}


def code_hash(code: str) -> str:
    """Codes look like ABCD-EFGH-JKLM; case, spaces and dashes are ignored. Same function in codes.py."""
    return hashlib.sha256("".join(code.split()).replace("-", "").upper().encode()).hexdigest()


def month() -> str:
    return time.strftime("%Y-%m", time.gmtime())


RESERVED = SESSION_SECONDS + 60  # seconds booked when a session starts; settled to the time used when it ends


def empty_book():
    return {"dollars": 0.0, "sessions": 0}


def settle(key: str, record: dict, ended_at: float) -> None:
    """Replace a session's full reservation with the time it actually ran (at most the reservation)."""
    if record.get("settled"):
        return
    used = min(max(ended_at - record["created"], 0), RESERVED)
    book = state.get(f"ledger:{record['month']}") or empty_book()
    book["dollars"] += (used - RESERVED) * DOLLARS_PER_SECOND
    state.put(f"ledger:{record['month']}", book)
    record.update(settled=True, seconds=round(used))
    state.put(f"sess:{key}", record)
    if state.get(f"live:{record['code']}") == key:
        state.pop(f"live:{record['code']}")


@app.local_entrypoint()
def publish_image():
    """Build the Sandbox image from this machine and record its id. The broker cannot rebuild it in the cloud, because
    the build copies local files (the wheel and entrypoint.sh). Run after changing either: modal run ...::publish_image"""
    with modal.enable_output():
        sandbox_image.build(app)
    state.put("image_id", sandbox_image.object_id)
    print("Sandbox image", sandbox_image.object_id)


def zip_problem(data: bytes):
    """The reason an uploaded archive is refused, or None. prepare.py repeats these checks inside the Sandbox."""
    if len(data) > ZIP_BYTES:
        return "The archive exceeds 10 MB."
    try:
        entries = zipfile.ZipFile(io.BytesIO(data)).infolist()
    except zipfile.BadZipFile:
        return "The upload is not a valid zip archive."
    if len(entries) > ZIP_FILES:
        return "The archive contains more than 5,000 entries."
    if sum(e.file_size for e in entries) > UNPACKED_BYTES:
        return "The archive exceeds 50 MB when unpacked."
    for e in entries:
        name = PurePosixPath(e.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts or re.match(r"^[A-Za-z]:", e.filename):
            return "The archive contains an absolute or parent-relative path."
        if stat.S_ISLNK(e.external_attr >> 16):
            return "The archive contains a symbolic link."
    return None


def source_problem(source: dict, test_command: str):
    """The reason a requested workspace source is refused, or None. "blank" is an empty workspace for a typed task."""
    kind = source.get("kind", "starter")
    if kind not in {"starter", "blank", "gallery", "github", "zip"}:
        return "Unknown workspace source."
    if kind == "gallery" and not re.fullmatch(r"[a-z0-9-]{1,40}", str(source.get("slug", ""))):
        return "Unknown challenge."
    if kind == "github" and not GITHUB.match(str(source.get("url", "")).strip()):
        return "Only public https://github.com/<owner>/<repository> addresses are accepted."
    if len(test_command) > 300 or any(c in test_command for c in "\r\n\0"):
        return "The test command must be a single line of at most 300 characters."
    return None


def model_problem(model: str):
    """The reason a requested model is refused, or None. Only models this deployment serves are accepted."""
    return None if model in MODELS else "This model is not available."


def stage_offsets(stages: str, created: float) -> dict:
    """Seconds from session creation to the first time each stage was reached, read from entrypoint.sh's
    $RUN/stages lines ("<epoch seconds> <stage>")."""
    offsets = {}
    for line in stages.splitlines():
        stamp, _, stage = line.strip().partition(" ")
        try:
            at = float(stamp)
        except ValueError:
            continue
        if stage and stage not in offsets:
            offsets[stage] = round(max(0.0, at - created), 1)
    return offsets


def eta_seconds(history: list, kind: str, stage: str, offsets: dict, elapsed: float):
    """Seconds until the workspace is ready, estimated from earlier measured cold starts: the median time those
    sessions still needed after reaching the current stage, minus the time this session has spent in it. Sessions
    with the same workspace source are used once there are 3 of them. None before any cold start was measured."""
    measured = [h for h in history if "ready" in h]
    same = [h for h in measured if h.get("kind") == kind]
    samples = same if len(same) >= 3 else measured
    start = 0.0 if stage == "scheduling" else offsets.get(stage)
    remaining = [h["ready"] - h.get(stage, 0.0) for h in samples if stage == "scheduling" or stage in h]
    if start is None or not remaining:
        start, remaining = 0.0, [h["ready"] for h in samples]  # an unrecorded stage: use the whole cold start
    if not remaining:
        return None
    remaining.sort()
    middle = len(remaining) // 2
    median = remaining[middle] if len(remaining) % 2 else (remaining[middle - 1] + remaining[middle]) / 2
    return max(0, round(median - (elapsed - start)))


def create_sandbox(name: str, token: str, source: dict, test_command: str) -> modal.Sandbox:
    image_id = state.get("image_id")
    if not image_id:
        raise RuntimeError("No Sandbox image recorded; run publish_image.")
    return modal.Sandbox.create(
        "bash", "/opt/lc/entrypoint.sh",
        app=app, name=name, tags={"product": "lc-demo"}, image=modal.Image.from_id(image_id),
        gpu="L4", cpu=4.0, memory=(8192, 28672),
        volumes={"/models": weights.read_only()},
        outbound_policy=PACKAGE_ACCESS, encrypted_ports=[8000],
        env={"LOCAL_CODER_TOKEN": token, "LC_SOURCE": json.dumps(source), "LC_TEST_COMMAND": test_command},
        timeout=SESSION_SECONDS, idle_timeout=IDLE_SECONDS)


@app.function(image=broker_image, max_containers=1, timeout=120)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def broker():
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    class StartBody(BaseModel):
        code: str = ""
        source: dict = {}
        test_command: str = ""
        model: str = ""

    class EndBody(BaseModel):
        session: str = ""

    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=PAGES_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    lock = threading.Lock()  # one broker container (max_containers=1), so this serializes check-and-reserve

    def ledger():
        return state.get(f"ledger:{month()}") or empty_book()

    def paused():
        return ledger()["dollars"] + SESSION_SECONDS * DOLLARS_PER_SECOND > DOLLAR_CAP

    def live_count():
        return sum(1 for sb in modal.Sandbox.list(tags={"product": "lc-demo"}) if sb.poll() is None)

    def client_ip(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "")
        return (forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown"))[:64]

    def note_failure(ip):
        window = int(time.time() // 900)
        for key, limit in ((f"fail:{ip}:{window}", 5), (f"fail:all:{int(time.time() // 3600)}", 50)):
            count = (state.get(key) or 0) + 1
            state.put(key, count)
            if count > limit:
                raise HTTPException(429, "Too many unsuccessful attempts. Retry later.")

    @api.get("/api/health")
    def health():
        return {"paused": paused(), "session_minutes": SESSION_SECONDS // 60,
                "models": [{"id": key, "name": value["name"]} for key, value in MODELS.items()]}

    def estimate(record: dict, stage: str, offsets: dict):
        return eta_seconds(state.get("coldstart") or [], record["source"], stage, offsets, time.time() - record["created"])

    # Plain (non-async) handlers: FastAPI runs them in a thread pool, where Modal's blocking calls are allowed.
    @api.post("/api/start")
    def start(body: StartBody, request: Request):
        code = body.code[:64]
        source = {k: str(v)[:300] for k, v in body.source.items() if k in {"kind", "slug", "url"}}
        source.setdefault("kind", "starter")
        test_command = body.test_command.strip()
        model = body.model[:64] or DEFAULT_MODEL
        if problem := source_problem(source, test_command) or model_problem(model):
            raise HTTPException(400, problem)
        ip = client_ip(request)
        if (state.get(f"fail:{ip}:{int(time.time() // 900)}") or 0) >= 5:
            raise HTTPException(429, "Too many unsuccessful attempts. Retry later.")
        digest = code_hash(code)
        with lock:
            entry = state.get(f"code:{digest}") if code else None
            if not entry or entry.get("revoked"):
                note_failure(ip)
                raise HTTPException(403, "The invite code is not valid.")
            current = state.get(f"live:{digest}")
            if current:  # same code again, e.g. after a page reload: reconnect to the live session
                record = state.get(f"sess:{current}")
                if record and modal.Sandbox.from_id(record["sandbox_id"]).poll() is None:
                    return {"session": current}
                if record:
                    settle(current, record, time.time())
                state.pop(f"live:{digest}", None)
            if entry["used"] >= entry["limit"]:
                raise HTTPException(403, "The invite code has no remaining sessions.")
            if paused():
                raise HTTPException(503, "The demonstration is paused until the next calendar month.")
            if live_count() >= MAX_LIVE:
                raise HTTPException(503, "All demonstration GPUs are in use. Retry in a few minutes.")
            key, token = secrets.token_urlsafe(24), secrets.token_urlsafe(32)
            book = ledger()
            book["dollars"] += RESERVED * DOLLARS_PER_SECOND  # reserve the full session up front
            book["sessions"] += 1
            state.put(f"ledger:{month()}", book)
            entry["used"] += 1
            state.put(f"code:{digest}", entry)
            try:
                sandbox = create_sandbox(f"lc-{digest[:16]}-{entry['used']}", token, source, test_command)
            except Exception as error:  # give the session and the reservation back
                print("Sandbox creation failed:", repr(error))
                entry["used"] -= 1
                state.put(f"code:{digest}", entry)
                book["dollars"] -= RESERVED * DOLLARS_PER_SECOND
                book["sessions"] -= 1
                state.put(f"ledger:{month()}", book)
                raise HTTPException(503, "The session could not be started. Retry in one minute.")
            state.put(f"sess:{key}", {"sandbox_id": sandbox.object_id, "code": digest, "token": token,
                                      "created": time.time(), "month": month(), "host": None, "settled": False,
                                      "source": source["kind"], "model": model, "uploaded": False})
            state.put(f"live:{digest}", key)
        return {"session": key}

    @api.get("/api/status")
    def status(session: str):
        record = state.get(f"sess:{session[:64]}")
        if not record:
            raise HTTPException(404, "Unknown session.")
        if record.get("settled"):
            return {"state": "ended"}
        sandbox = modal.Sandbox.from_id(record["sandbox_id"])
        if sandbox.poll() is not None:
            with lock:
                settle(session, record, time.time())
            return {"state": "ended"}
        if not record["host"]:
            try:
                url = sandbox.tunnels(timeout=5)[8000].url
            except Exception:  # the tunnel is not ready yet
                return {"state": "scheduling", "eta_seconds": estimate(record, "scheduling", {})}
            host = urlsplit(url).hostname
            proc = sandbox.exec("sh", "-c", 'printf %s "$1" > /tmp/lc/public-host.tmp && mv /tmp/lc/public-host.tmp /tmp/lc/public-host',
                                "sh", host, timeout=20)
            proc.wait()
            record["host"] = host
            state.put(f"sess:{session}", record)
        proc = sandbox.exec("sh", "-c", "cat /tmp/lc/state; echo; cat /tmp/lc/stages", timeout=20)
        current, _, stages = proc.stdout.read().partition("\n")
        stage = current.strip() or "scheduling"
        proc.wait()
        offsets = stage_offsets(stages, record["created"])
        remaining = max(0, int(record["created"] + SESSION_SECONDS - time.time()))
        reply = {"state": stage, "remaining_seconds": remaining}
        if stage != "ready" and not stage.startswith("failed"):
            reply["eta_seconds"] = estimate(record, stage, offsets)
        if stage == "ready" and not record.get("measured") and "ready" in offsets:
            with lock:  # keep this cold start's stage timings for later estimates
                history = (state.get("coldstart") or [])[-(COLD_START_SAMPLES - 1):]
                state.put("coldstart", history + [{"kind": record["source"], **offsets}])
            record["measured"] = True
            state.put(f"sess:{session}", record)
        if stage == "ready":
            token = record["token"]
            reply["url"] = f"https://{record['host']}/?token={token}#access={token}"
        return reply

    @api.post("/api/upload")
    def upload(session: str, archive: UploadFile = File(...)):
        """Receive the visitor's zip archive once, check it, and write it into the session's Sandbox."""
        record = state.get(f"sess:{session[:64]}")
        if not record or record.get("settled"):
            raise HTTPException(404, "Unknown session.")
        if record.get("source") != "zip" or record.get("uploaded"):
            raise HTTPException(409, "This session does not accept an archive.")
        data = archive.file.read(ZIP_BYTES + 1)
        sandbox = modal.Sandbox.from_id(record["sandbox_id"])
        if problem := zip_problem(data):  # end the session and return the invite code's use
            sandbox.terminate()
            with lock:
                settle(session[:64], record, time.time())
                entry = state.get(f"code:{record['code']}")
                if entry and entry["used"] > 0:
                    entry["used"] -= 1
                    state.put(f"code:{record['code']}", entry)
            raise HTTPException(400, problem)
        sandbox.filesystem.write_bytes(data, "/tmp/lc/upload.zip")
        sandbox.filesystem.write_bytes(b"", "/tmp/lc/upload.done")
        record["uploaded"] = True
        state.put(f"sess:{session[:64]}", record)
        return {"received_bytes": len(data)}

    @api.post("/api/end")
    def end(body: EndBody):
        session = body.session[:64]
        record = state.get(f"sess:{session}")
        if not record:
            raise HTTPException(404, "Unknown session.")
        modal.Sandbox.from_id(record["sandbox_id"]).terminate()
        with lock:
            settle(session, record, time.time())
        return {"state": "ended"}

    return api


@app.function(image=broker_image, schedule=modal.Period(minutes=10), timeout=300)
def sweep():
    """Settle sessions whose Sandbox ended without an End click, and touch the ledger so the Dict keeps it."""
    now = time.time()
    for key in list(state.keys()):
        if not str(key).startswith("sess:"):
            continue
        record = state.get(key)
        if not record or record.get("settled"):
            continue
        if now - record["created"] > RESERVED or modal.Sandbox.from_id(record["sandbox_id"]).poll() is not None:
            settle(str(key)[5:], record, now)
    state.put(f"ledger:{month()}", state.get(f"ledger:{month()}") or empty_book())
