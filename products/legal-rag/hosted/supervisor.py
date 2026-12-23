"""Runs inside one visitor's Modal Sandbox: starts llama-server and the Legal RAG server, and reports progress in a
stage file that the broker reads.

Stages, in order (or "failed: <reason>" at any point):
  loading-index  llama-server loads the generator. The Legal RAG server starts once the broker has written the tunnel
                 host name, then loads the demo-cc index, the embedder and the verifier.
  search-ready   /api/health reports search_ready. Search works, and the broker hands out the session link.
  model-ready    llama-server's /health reports that the generator is loaded.
  ready          /api/health also reports model_ready. Answers work.

Only the Python standard library is used here, so that the stage protocol is tested offline with fakes
(tests/test_hosted.py). The Sandbox has no outbound network access; models load from the read-only Volume.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STAGES = ("loading-index", "search-ready", "model-ready", "ready")
LINK_STAGES = frozenset(STAGES[1:])
LIMITS = {"host": 300, "search": 600, "model": 900, "answer": 120}  # seconds allowed for each wait
ASSETS = Path("/assets")
GGUF = ASSETS / "gguf" / "gemma-4-31B-it-Q8_0.gguf"
INDEX = ASSETS / "index" / "demo-cc"
CONTEXT = 32768  # as on FarmShare (farmshare/common.sh); the smoke run reports GPU memory at this setting


class Failed(Exception):
    pass


def is_stage(value):
    return value in STAGES or (isinstance(value, str) and value.startswith("failed: "))


def link_ready(stage):
    """The broker gives the visitor the session link once search works."""
    return stage in LINK_STAGES


class StageFile:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "state"

    def write(self, stage):
        if not is_stage(stage):
            raise ValueError(f"Unknown stage {stage!r}")
        stage = " ".join(stage.split())[:300]
        temporary = self.root / "state.tmp"
        temporary.write_text(stage)
        os.replace(temporary, self.path)  # readers see the old or the new stage, never a partial one
        with (self.root / "stages").open("a") as log:
            log.write(f"{time.time():.1f} {stage}\n")

    def read(self):
        return self.path.read_text() if self.path.exists() else ""


def wait_for(check, processes, seconds, what, now=time.monotonic, sleep=time.sleep):
    deadline = now() + seconds
    while True:
        if check():
            return
        if any(p.poll() is not None for p in processes):
            raise Failed(f"a server exited before {what}")
        if now() >= deadline:
            raise Failed(f"{what} not reached within {seconds} s")
        sleep(1)


def supervise(stages, start_llama, wait_host, start_server, search_ready, model_ready, answer_ready,
              limits=None, now=time.monotonic, sleep=time.sleep):
    """Advance through STAGES. Returns the two processes once ready; on failure writes "failed: ..." and
    returns None."""
    limits = {**LIMITS, **(limits or {})}
    try:
        stages.write("loading-index")
        llama = start_llama()
        host = wait_host(limits["host"])
        if not host:
            raise Failed("no public host")
        server = start_server(host)
        wait_for(search_ready, [server], limits["search"], "search readiness", now, sleep)
        stages.write("search-ready")
        wait_for(model_ready, [llama, server], limits["model"], "model readiness", now, sleep)
        stages.write("model-ready")
        wait_for(answer_ready, [llama, server], limits["answer"], "answer readiness", now, sleep)
        stages.write("ready")
        return llama, server
    except Failed as error:
        stages.write(f"failed: {error}")
        return None


def get(url, headers=None, timeout=3):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as reply:
            return reply.status, reply.read()
    except (OSError, ValueError):
        return None, b""


def main():
    run = Path(os.environ.get("LR_RUN", "/tmp/lr"))
    stages = StageFile(run)
    token = os.environ["LEGAL_RAG_TOKEN"]

    def start_llama():
        if not GGUF.is_file():
            raise Failed("model file missing")
        command = ["/opt/llama/bin/llama-server", "-m", str(GGUF), "--alias", "google/gemma-4-31b-it",
                   "--host", "127.0.0.1", "--port", "8080", "-ngl", "999", "-fa", "on", "-c", str(CONTEXT),
                   "-np", "1", "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}']
        return subprocess.Popen(command, stdout=(run / "llama.log").open("w"), stderr=subprocess.STDOUT)

    def wait_host(seconds):
        path = run / "public-host"
        for _ in range(int(seconds * 2)):
            if path.exists() and path.read_text().strip():
                return path.read_text().strip()
            time.sleep(.5)
        return None

    def start_server(host):
        command = [sys.executable, "-m", "legal_rag.cli", "serve", "--index", str(INDEX),
                   "--model-url", "http://127.0.0.1:8080/v1", "--host", "0.0.0.0", "--port", "8000",
                   "--public-host", host, "--threshold", os.environ.get("LR_THRESHOLD", "0.5")]
        for flag, name in (("--route-min-score", "LR_ROUTE_MIN_SCORE"), ("--route-min-margin", "LR_ROUTE_MIN_MARGIN"),
                           ("--k", "LR_K")):
            if os.environ.get(name):
                command += [flag, os.environ[name]]
        if os.environ.get("LR_RERANK") == "1":
            command.append("--rerank")
        return subprocess.Popen(command, stdout=(run / "server.log").open("w"), stderr=subprocess.STDOUT)

    def health():
        status, body = get("http://127.0.0.1:8000/api/health", {"X-Legal-RAG-Token": token})
        try:
            return json.loads(body) if status == 200 else {}
        except ValueError:
            return {}

    processes = supervise(stages, start_llama, wait_host, start_server,
                          search_ready=lambda: bool(health().get("search_ready")),
                          model_ready=lambda: get("http://127.0.0.1:8080/health")[0] == 200,
                          answer_ready=lambda: bool(health().get("model_ready")))
    if processes is None:
        time.sleep(30)  # leave the logs for the broker or the smoke run to read
        sys.exit(1)
    while all(p.poll() is None for p in processes):
        time.sleep(2)
    stages.write("failed: a server exited")
    sys.exit(1)


if __name__ == "__main__":
    main()
