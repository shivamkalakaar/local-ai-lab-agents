"""Smoke test: one demonstration Sandbox started by hand (no broker). It times each stage, runs one search and one
answer through the public tunnel and checks every returned span against the document text, confirms that outbound
traffic is blocked, and exercises the ledger's cap, refund and settle paths. It has not been run yet.

    python hosted/smoke.py           # prints a JSON report, then terminates the Sandbox
    python hosted/smoke.py --keep    # leaves the Sandbox running (it still ends after 20 minutes)

Run download_models, upload the demo-cc index and run check_assets first (hosted/README.md). The session is booked
in the shared ledger like a visitor session: reserved at the start, settled to the time used at the end.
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
import ledger  # noqa: E402
import modal_app as m  # noqa: E402
import supervisor  # noqa: E402

report, t0 = {"checks": {}}, time.time()


def mark(name):
    report.setdefault("seconds", {})[name] = round(time.time() - t0, 1)


def check_ledger_paths():
    """Cap, refund and settle arithmetic against the real shared Dict, on a scratch key removed afterwards."""
    key, store = f"ledger-smoke:{int(t0)}", m.shared
    try:
        store.put(key, {"dollars": ledger.DOLLAR_CAP - 0.5, "sessions": 0})
        try:
            ledger.reserve(store, key)
            capped = False
        except ledger.CapReached:
            capped = True
        capped = capped and store.get(key)["dollars"] == ledger.DOLLAR_CAP - 0.5
        store.put(key, {"dollars": 10.0, "sessions": 3})
        ledger.refund(store, key, ledger.reserve(store, key))
        after_refund = store.get(key)
        amount = ledger.reserve(store, key)
        record = {"created": 0.0, "ledger": key, "rate": ledger.DOLLARS_PER_SECOND, "reserved": amount}
        ledger.settle(store, record, 600.0)
        after_settle = store.get(key)["dollars"]
        return {"cap_refuses_and_leaves_book": capped,
                "refund_restores_book": after_refund["dollars"] == 10.0 and after_refund["sessions"] == 3,
                "settle_books_time_used": after_settle == ledger.micro(10.0 + 600 * ledger.DOLLARS_PER_SECOND)}
    finally:
        store.pop(key)


def sse(response):
    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def window_text(web, doc_id, start, end):
    page = web.get("/api/doc", params={"doc_id": doc_id, "start": start, "end": end}).json()
    return page["text"] if page["offset"] == start else None


def check_search(web):
    title = web.get("/api/docs", params={"limit": 1}).json()["documents"][0]["title"]
    query = f"Consider {title}; which information is treated as confidential?"
    started = time.time()
    data = web.post("/api/search", json={"query": query, "k": 5}).json()
    seconds = round(time.time() - started, 2)
    checked = matched = 0
    for result in data["results"]:
        for s in result["sentences"]:
            checked += 1
            local = result["text"][s["start"] - result["start"]:s["end"] - result["start"]]
            matched += window_text(web, result["doc_id"], s["start"], s["end"]) == local
    return {"query": query, "seconds": seconds, "route": data["route"], "results": len(data["results"]),
            "sentences_checked": checked, "sentences_matching_document": matched,
            "pass": bool(data["results"]) and checked == matched}


def check_answer(web, query):
    started = time.time()
    with web.stream("POST", "/api/answer", json={"query": query, "mode": "pipeline"}, timeout=600) as response:
        events = sse(response)
    answer = next((e for e in events if e["type"] == "answer"), None)
    done = next((e for e in events if e["type"] == "done"), {})
    claims = answer["claims"] if answer else []
    checked = matched = 0
    for sid, c in (answer["citations"] if answer else {}).items():
        checked += 1
        matched += window_text(web, c["doc_id"], c["start"], c["end"]) == c["text"]
    return {"seconds": round(time.time() - started, 1), "claims": len(claims),
            "supported": sum(c["supported"] for c in claims), "citations_checked": checked,
            "citations_matching_document": matched, "errors": [e["message"] for e in events if e["type"] == "error"],
            "done": done, "pass": checked > 0 and checked == matched}


app = modal.App.lookup(m.APP_NAME, create_if_missing=True)
token = secrets.token_urlsafe(32)
month = ledger.ledger_key()
reserved = ledger.reserve(m.shared, month)  # raises CapReached if the shared month is spent
record = {"created": time.time(), "ledger": month, "rate": ledger.DOLLARS_PER_SECOND, "reserved": reserved}
try:
    with modal.enable_output():
        sb = modal.Sandbox.create(
            "python", "/opt/lr/supervisor.py", app=app, name=f"lr-smoke-{int(t0)}", tags={"product": "lr-smoke"},
            image=m.sandbox_image, gpu=m.GPU, cpu=m.CPU, memory=m.MEMORY,
            volumes={"/assets": m.assets.read_only()}, outbound_policy=m.NO_EGRESS, encrypted_ports=[8000],
            env=m.sandbox_env(token), timeout=ledger.SESSION_SECONDS, idle_timeout=m.IDLE_SECONDS)
except Exception:
    ledger.refund(m.shared, month, reserved)
    raise
record["created"] = time.time()
mark("created")


def run(*cmd, timeout=60):
    p = sb.exec(*cmd, timeout=timeout)
    out, err = p.stdout.read(), p.stderr.read()
    return p.wait(), (out + err).strip()


try:
    url = sb.tunnels(timeout=120)[8000].url
    host = urlsplit(url).hostname
    mark("tunnel")
    run("sh", "-c", 'mkdir -p /tmp/lr && printf %s "$1" > /tmp/lr/public-host', "sh", host)
    web = httpx.Client(base_url=url, timeout=120, headers={"X-Legal-RAG-Token": token})
    last = None
    while time.time() - t0 < 1500:
        stage = run("cat", "/tmp/lr/state")[1]
        if stage != last:
            mark(stage or "starting")
            last = stage
            if stage == "search-ready":
                report["search"] = check_search(web)
        if stage == "ready" or stage.startswith("failed") or sb.poll() is not None:
            break
        time.sleep(2)
    report["stage"] = last
    report["stages_file"] = run("cat", "/tmp/lr/stages")[1]
    if "search" not in report and supervisor.link_ready(last or ""):
        report["search"] = check_search(web)
    if last == "ready":
        report["answer"] = check_answer(web, report["search"]["query"])
        if not report["answer"].get("pass"):
            report["logs"] = run("sh", "-c", "grep -a 'answer is not JSON' /tmp/lr/server.log | tail -n 4")[1][-3000:]
        with httpx.Client(base_url=url, timeout=40, follow_redirects=False) as stranger:
            login = stranger.get("/", params={"token": token})
            report["checks"]["login_sets_secure_httponly_cookie"] = login.status_code == 303 and all(
                flag in login.headers.get("set-cookie", "") for flag in ("HttpOnly", "Secure"))
            report["checks"]["no_token_refused"] = httpx.get(url + "/api/health", timeout=40).status_code == 401
    else:
        report["logs"] = run("sh", "-c", "tail -n 60 /tmp/lr/server.log /tmp/lr/llama.log")[1][-8000:]
    report["checks"]["example_com_blocked"] = run(
        "sh", "-c", "curl -sS -m 8 https://example.com >/dev/null 2>&1 && echo open || echo blocked")[1] == "blocked"
    report["checks"]["huggingface_blocked"] = run(
        "sh", "-c", "curl -sS -m 8 https://huggingface.co >/dev/null 2>&1 && echo open || echo blocked")[1] == "blocked"
    report["checks"]["credentials_in_env"] = run(
        "sh", "-c", "env | grep -ciE 'modal_token|hf_token|api_key|secret' || true")[1]
    report["gpu"] = run("nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader")[1]
    report["memory_peak_bytes"] = run("sh", "-c", "cat /sys/fs/cgroup/memory.peak 2>/dev/null || true")[1]
finally:
    keep = "--keep" in sys.argv
    if not keep:
        sb.terminate()
    # A kept Sandbox may run to its time limit, so it is settled at the full reservation.
    ended = record["created"] + ledger.RESERVED_SECONDS if keep else time.time()
    cost = ledger.settle(m.shared, record, ended)
    report["session"] = {"seconds": record["seconds"], "dollars_at_estimated_rate": cost,
                         "estimated_rate_per_second": ledger.DOLLARS_PER_SECOND,
                         "note": "Compare with Modal's usage page and update ledger.DOLLARS_PER_SECOND."}
    report["checks"]["ledger"] = check_ledger_paths()
    report["total_seconds"] = round(time.time() - t0, 1)
    print(json.dumps(report, indent=2))
