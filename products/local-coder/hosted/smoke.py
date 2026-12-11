"""Smoke test: start one demo Sandbox by hand (no broker), time each stage and check its isolation.

    python hosted/smoke.py                         # sample project; prints a JSON report, then terminates the Sandbox
    python hosted/smoke.py --probe                 # also builds one project per language (probe_toolchains.py)
    python hosted/smoke.py --source '{"kind": "github", "url": "https://github.com/<owner>/<repo>"}'
Run download_weights first. Costs roughly one short L4 session.
"""
import json
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal_app as m  # noqa: E402

report, t0 = {}, time.time()
mark = lambda name: report.setdefault("seconds", {}).__setitem__(name, round(time.time() - t0, 1))
app = modal.App.lookup(m.APP_NAME, create_if_missing=True)
token = secrets.token_urlsafe(32)
source = json.loads(sys.argv[sys.argv.index("--source") + 1]) if "--source" in sys.argv else {"kind": "starter"}
with modal.enable_output():
    sb = modal.Sandbox.create(
        "bash", "/opt/lc/entrypoint.sh", app=app, name=f"smoke-{int(t0)}", tags={"product": "lc-smoke"},
        image=m.sandbox_image, gpu="L4", cpu=4.0, memory=(8192, 28672),
        volumes={"/models": m.weights.read_only()}, outbound_policy=m.PACKAGE_ACCESS, encrypted_ports=[8000],
        env={"LOCAL_CODER_TOKEN": token, "LC_SOURCE": json.dumps(source), "LC_TEST_COMMAND": ""},
        timeout=1200, idle_timeout=300)
mark("created")


def run(*cmd, timeout=60):
    p = sb.exec(*cmd, timeout=timeout)
    out, err = p.stdout.read(), p.stderr.read()
    return p.wait(), (out + err).strip()


try:
    url = sb.tunnels(timeout=120)[8000].url
    host = urlsplit(url).hostname
    mark("tunnel")
    run("sh", "-c", 'mkdir -p /tmp/lc && printf %s "$1" > /tmp/lc/public-host', "sh", host)
    last = None
    while time.time() - t0 < 720:
        code, stage = run("cat", "/tmp/lc/state")
        if stage != last:
            mark(stage or "starting")
            last = stage
        if stage == "ready" or stage.startswith("failed") or sb.poll() is not None:
            break
        time.sleep(2)
    report["stage"] = last
    report["stages_file"] = run("cat", "/tmp/lc/stages")[1]
    report["gpu"] = run("nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader")[1]
    report["outbound_example_com"] = run("sh", "-c", "curl -sS -m 8 https://example.com >/dev/null && echo open || echo blocked")[1]
    report["outbound_pypi"] = run("sh", "-c", "curl -sS -m 8 https://pypi.org/simple/ >/dev/null && echo open || echo blocked")[1]
    report["workspace"] = run("sh", "-c", "cat /tmp/lc/workspace; echo; cat /tmp/lc/test-command; cat /tmp/lc/prepare-error 2>/dev/null")[1]
    report["credentials_in_env"] = run("sh", "-c", "env | grep -ciE 'modal_token|api_key|secret' || true")[1]
    report["jail"] = run("python", "-c", "from coder.sandbox import jail; print(jail('/work/pacekit-starter'))")[1][-300:]
    report["bwrap"] = run("sh", "-c", "bwrap --ro-bind / / --unshare-all true && echo works || echo fails")[1][-200:]
    report["memory"] = run("sh", "-c", "free -m | sed -n 2p; cat /sys/fs/cgroup/memory.peak 2>/dev/null || true")[1]
    speed = run("sh", "-c", "curl -s http://127.0.0.1:8080/completion -d '{\"prompt\":\"def fib(n):\",\"n_predict\":128}'", timeout=120)[1]
    try:
        report["tokens_per_second"] = round(json.loads(speed)["timings"]["predicted_per_second"], 1)
    except (ValueError, KeyError):
        report["tokens_per_second"] = speed[-200:]
    if "--probe" in sys.argv:
        sb.filesystem.write_text((Path(__file__).parent / "probe_toolchains.py").read_text(), "/tmp/probe.py")
        mark("probe-start")
        output = run("python", "/tmp/probe.py", timeout=1500)[1]
        mark("probe-end")
        try:
            report["probe"] = json.loads(output.splitlines()[-1])
        except (ValueError, IndexError):
            report["probe"] = output[-1500:]
    if last == "ready":
        with httpx.Client(base_url=url, timeout=40, follow_redirects=False) as web:
            login = web.get("/", params={"token": token})
            report["login"] = [login.status_code, "Secure" in login.headers.get("set-cookie", "")]
            web.cookies.set(f"local_coder_8000", token, domain=host, path="/api/")
            sid = web.post("/api/session", json={}, headers={"X-Local-Coder-Token": token}).json()["session_id"]
            start = time.time()
            poll = web.get("/api/events", params={"session_id": sid, "since": 0}, headers={"X-Local-Coder-Token": token})
            report["long_poll"] = [poll.status_code, round(time.time() - start, 1)]
        with httpx.Client(base_url=url, timeout=40) as stranger:  # no cookie: a wrong or missing token must fail
            report["wrong_token_status"] = stranger.get("/api/health", headers={"X-Local-Coder-Token": "x" * 43}).status_code
            report["no_token_status"] = stranger.get("/api/health").status_code
            report["url_for_manual_check"] = f"{url}/?token=<token>"
finally:
    if "--keep" not in sys.argv:
        sb.terminate()
    report["total_seconds"] = round(time.time() - t0, 1)
    print(json.dumps(report, indent=2))
