"""Verify pinned downloads and measure 64K llama.cpp slots on the Colab L4."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

import httpx
from .protocol import CONFIG, atomic_json, digest


def download(url, dest, expected):
    if dest.exists() and digest(dest) == expected:
        return
    part = dest.with_suffix(".part")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(part), url], check=True)
    if digest(part) != expected:
        part.unlink()
        raise ValueError(f"SHA-256 mismatch for {dest.name}")
    part.replace(dest)


def binaries(folder, shared):
    tag = CONFIG["llama_cpp"]
    def check(binary, env):
        result = subprocess.run([binary, "--list-devices"], env=env, text=True, capture_output=True)
        return result.returncode == 0 and re.search(r"CUDA\d+\s*:.*L4\b", result.stdout+result.stderr, re.I)

    shared.mkdir(parents=True, exist_ok=True)
    saved = shared / f"llama-server-{tag}-L4"
    local = folder / "llama-server-local"
    if saved.is_file():
        shutil.copyfile(saved, local)
        local.chmod(0o755)
        if not check(local, os.environ):
            raise RuntimeError("The shared CUDA build did not start on this L4.")
        return local, os.environ.copy()
    for name, checksum in CONFIG["cuda_archives"].items():
        archive = folder / name
        download(f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}", archive, checksum)
        with tarfile.open(archive) as f:
            f.extractall(folder, filter="data")
    binary = next(p for p in folder.rglob("llama-server") if p.is_file() and "source" not in p.parts)
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([str(binary.parent), *sorted({str(p.parent)
               for p in folder.rglob("*.so*")}), os.environ.get("LD_LIBRARY_PATH", "")]))
    if check(binary, env):
        return binary, env
    print("The CUDA archive did not start. Building the same release for this L4.", flush=True)
    source = folder / "source"
    if not (source / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", tag,
                        "https://github.com/ggml-org/llama.cpp.git", source], check=True)
    if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != CONFIG["llama_source"]:
        raise ValueError("Unexpected llama.cpp source revision")
    build = source / "build"
    subprocess.run(["cmake", "-S", source, "-B", build, "-DGGML_CUDA=ON", "-DBUILD_SHARED_LIBS=OFF",
                    "-DCMAKE_CUDA_ARCHITECTURES=89", "-DGGML_NATIVE=OFF", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "llama-server", "-j2"], check=True)
    binary = build / "bin/llama-server"
    if not check(binary, os.environ):
        raise RuntimeError("The source build did not find an L4.")
    with tempfile.NamedTemporaryFile(dir=shared, delete=False) as temp:
        with binary.open("rb") as f:
            shutil.copyfileobj(f, temp)
    os.replace(temp.name, saved)
    return binary, os.environ.copy()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch(folder, binary, env, model, n):
    flags = [*CONFIG["server_flags"], "--port", "0", "-np", str(n), "-c", str(n*CONFIG["per_slot_context"])]
    log_path = folder / f"server-np{n}.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen([binary, "-m", model, *flags], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        until = time.monotonic() + 480
        while time.monotonic() < until and proc.poll() is None:
            text = log_path.read_text(errors="replace")
            match = re.search(r"\blistening on (http://127\.0\.0\.1:[1-9]\d*)", text)
            if match:
                url = match[1]
                try:
                    with httpx.Client(base_url=url, timeout=3, trust_env=False) as client:
                        if client.get("/health").status_code == 200:
                            slots = client.get("/slots").raise_for_status().json()
                            if len(slots) != n or any(s.get("n_ctx") != CONFIG["per_slot_context"] for s in slots):
                                raise ValueError("The server did not allocate 65,536 tokens per slot.")
                            return proc, url, flags
                except httpx.TransportError:
                    pass
            time.sleep(1)
        raise RuntimeError(log_path.read_text(errors="replace")[-1500:])
    except BaseException:
        stop(proc)
        raise


def start(folder, record, shared, *, expected_slots=None):
    folder.mkdir(parents=True, exist_ok=True)
    binary, env = binaries(folder, shared)
    model = folder / CONFIG["gguf"]
    download(f"https://huggingface.co/{CONFIG['gguf_repo']}/resolve/main/{model.name}", model, CONFIG["gguf_sha256"])
    measured = []
    if expected_slots is None:
        n = 1
        while True:
            try:
                proc, _, _ = launch(folder, binary, env, model, n)
            except RuntimeError as exc:
                measured.append({"slots": n, "ok": False, "reason": str(exc)})
                if n == 1 or not re.search(r"memory|allocat|cudaMalloc|out of space", str(exc), re.I):
                    raise
                break
            stop(proc)
            measured.append({"slots": n, "ok": True})
            n += 1
        expected_slots = n-1
    proc, url, flags = launch(folder, binary, env, model, expected_slots)
    config = dict(build=CONFIG["llama_cpp"], executable_sha256=digest(binary), model=CONFIG["gguf"], sha256=CONFIG["gguf_sha256"],
                  flags=["-m", CONFIG["gguf"], *flags], parallel=expected_slots, context_per_slot=CONFIG["per_slot_context"])
    atomic_json(record, config)
    return proc, url + "/v1", measured
