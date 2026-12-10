"""Colab notebook setup and diagnostics. This file runs in the notebook kernel."""
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path


def quick_python_check(revision):
    """Run the pinned affine-cipher tests with the standard library in a disposable directory."""
    checksums = {
        "affine_cipher_test.py": "4d9dac99b726068707a37e36145d73f74a52704145fb95bb4acaccdd7cd3ef54",
        "affine_cipher.py": "d3164dc77d13a429fb14899cd5e74a81d848ed0c7b95b02db3247a75e0bbd72b",
        ".meta/example.py": "6952153be60d7690e0bfad52c89c4647e9edb4bd068c77f1c15735e00d9216ba",
    }
    base = f"https://raw.githubusercontent.com/Aider-AI/polyglot-benchmark/{revision}/python/exercises/practice/affine-cipher"

    def fetch(name):
        data = subprocess.check_output(["curl", "-q", "-fsSL", "--max-time", "10", f"{base}/{name}"], timeout=12)
        if hashlib.sha256(data).hexdigest() != checksums[name]:
            raise ValueError(f"Unexpected checksum for {name}")
        return name, data

    with ThreadPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(fetch, checksums))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for label, name, expected in [("starter", "affine_cipher.py", 1), ("reference", ".meta/example.py", 0)]:
            work = root/label
            work.mkdir()
            (work/"affine_cipher.py").write_bytes(files[name])
            (work/"affine_cipher_test.py").write_bytes(files["affine_cipher_test.py"])
            result = subprocess.run([sys.executable, "-E", "-s", "-B", "-m", "unittest", "affine_cipher_test"],
                                    cwd=work, capture_output=True, text=True, timeout=10)
            if result.returncode != expected or not re.search(r"^Ran 16 tests in ", result.stderr, re.MULTILINE):
                raise ValueError(f"Unexpected {label} result: {result.stderr[-400:]}")
            print(f"Python affine-cipher: {label} ran 16 tests; {'passed' if expected == 0 else 'failed as expected'}.",
                  flush=True)
    return "OK"


def diagnose_setup(cfg):
    """Probe small public metadata files used by the installer. No installs or model calls."""
    suite = platform.freedesktop_os_release().get("VERSION_CODENAME", "")
    links = {
        "Python package index (uv pin)": "https://pypi.org/pypi/uv/0.13.0/json",
        "Ubuntu package snapshot": f"https://snapshot.ubuntu.com/ubuntu/{cfg['apt_snapshot']}/dists/{suite}/InRelease",
        "Node package registry": "https://registry.npmjs.org/node-linux-x64/22.23.3",
        "Rust toolchain archive": "https://static.rust-lang.org/dist/channel-rust-1.93.1.toml.sha256",
        "Cargo registry": "https://index.crates.io/config.json",
        "Gradle distribution service": "https://services.gradle.org/distributions/gradle-8.7-bin.zip.sha256",
        "Maven Central": "https://repo.maven.apache.org/maven2/org/junit/jupiter/junit-jupiter/maven-metadata.xml",
        "GitHub dataset": f"https://raw.githubusercontent.com/Aider-AI/polyglot-benchmark/{cfg['dataset']}/README.md",
    }
    free_gib = shutil.disk_usage(Path.cwd()).free / 2**30
    print(f"Kernel running. Ubuntu {suite}, Python {platform.python_version()}, {free_gib:.1f} GiB free. "
          "Checking download services (12 seconds per probe).", flush=True)

    def probe(url):
        proc = subprocess.run(["curl", "-q", "--silent", "--show-error", "--fail", "--location",
                               "--max-time", "10", "--output", os.devnull, "--write-out", "%{http_code}", url],
                              capture_output=True, text=True, timeout=12)
        if proc.returncode or proc.stdout != "200":
            return proc.stderr.strip() or f"HTTP {proc.stdout}"
        return "OK"

    results = {}
    with ThreadPoolExecutor(max_workers=len(links)) as pool:
        probes = {pool.submit(probe, url): name for name, url in links.items()}
        for task in as_completed(probes):
            name = probes[task]
            try:
                results[name] = task.result()
            except (OSError, subprocess.TimeoutExpired) as exc:
                results[name] = str(exc)
            print(f"{name}: {results[name]}", flush=True)
    if results["GitHub dataset"] == "OK":
        print("Checking python/affine-cipher with the runtime's own Python.", flush=True)
        try:
            results["Python exercise"] = quick_python_check(cfg["dataset"])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            results["Python exercise"] = str(exc)
            print(f"Python exercise: {exc}", flush=True)
    else:
        results["Python exercise"] = "Skipped because the dataset host could not be reached."
    return results


def setup_step(label, args, log_path, seconds):
    """Show child output in Colab even when its native stdout capture is silent."""
    start = time.monotonic()
    print(f"Starting {label}. Log: {log_path}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as writer, log_path.open("rb") as reader:
        proc = subprocess.Popen(list(map(str, args)), stdout=writer, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True,
                                env={**os.environ, "PYTHONUNBUFFERED": "1", "PIP_NO_INPUT": "1",
                                     "GIT_TERMINAL_PROMPT": "0", "DEBIAN_FRONTEND": "noninteractive"})

        def show_output():
            # Limit notebook output during verbose installs. Keep every byte in the local log.
            end = os.fstat(reader.fileno()).st_size
            if end > reader.tell():
                reader.seek(max(reader.tell(), end - 2000))
                print(reader.read(end-reader.tell()).decode(errors="replace").rstrip(), flush=True)

        next_update = start + 15
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if now - start >= seconds:
                    raise TimeoutError(f"{label} exceeded {seconds//60} minutes. See {log_path}.")
                if now >= next_update:
                    ps = subprocess.run(["ps", "-o", "comm=", "--sid", str(proc.pid)],
                                        capture_output=True, text=True, timeout=5)
                    active = ", ".join(dict.fromkeys(ps.stdout.split())) or "waiting"
                    print(f"{label}: {int(now-start)}s elapsed ({active})", flush=True)
                    next_update = now + 15
                show_output()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            show_output()
            if proc.returncode:
                raise RuntimeError(f"{label} failed (exit {proc.returncode}). See the output above or {log_path}.")
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
            show_output()
            raise
    print(f"Finished {label} in {time.monotonic()-start:.1f}s.", flush=True)


def install_toolchains(cfg, src, vendor, cache, venv, out, payload_hash):
    py = venv / "bin/python"
    logs = src.parent / "setup-logs"
    uv = [sys.executable, "-m", "uv"]
    try:
        uv_ready = metadata.version("uv") == "0.13.0"
    except metadata.PackageNotFoundError:
        uv_ready = False
    if not uv_ready:
        setup_step("uv installation", [sys.executable, "-m", "pip", "install", "uv==0.13.0"], logs/"uv.log", 300)
    os.environ["UV_PYTHON_INSTALL_DIR"] = "/content/lc-c1-python"
    installed = subprocess.run([py, "--version"], capture_output=True, text=True, timeout=10) if py.exists() else None
    if installed is None or installed.returncode or installed.stdout.strip() != "Python "+cfg["python_version"]:
        setup_step("managed Python download", [*uv, "python", "install", cfg["python_version"]], logs/"python.log", 600)
        setup_step("Python environment creation", [*uv, "venv", "--clear", "--managed-python", "--python",
                   cfg["python_version"], venv], logs/"venv.log", 120)
    setup_step("Python dependencies", [*uv, "pip", "install", "--python", py, "-r", src/"bench/requirements.txt"],
               logs/"packages.log", 900)

    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "colab-setup-ready.json"
    stamp = cache / "toolchains.json"
    def signature():
        return [payload_hash, str(out.resolve()), hashlib.sha256(stamp.read_bytes()).hexdigest()]
    if stamp.exists() and marker.exists() and (vendor/".git").is_dir() and (cache/"offline").is_file():
        if json.loads(marker.read_text()) == signature():
            print("Reusing the completed toolchain installation in this runtime.", flush=True)
            return
    marker.unlink(missing_ok=True)
    setup_step("Ubuntu, Node, Rust, Go and Java setup", [py, "-u", "-m", "bench.setup",
               "--cache", cache, "--vendor", vendor, "--cargo-locks", out/"setup/cargo-locks"],
               logs/"toolchains.log", 3600)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(signature()))
    tmp.replace(marker)
