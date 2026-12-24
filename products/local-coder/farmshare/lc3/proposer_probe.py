"""LC3 proposer feasibility probe (stdlib only).

Starts llama-server for one model, records load time and memory, measures prefill and decode speed at
several prompt lengths, and asks for one dry-run harness proposal. Writes <out>/<label>.json and
<out>/<label>-proposal.md.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request

PROPOSER_SYSTEM = """You improve the harness of an open-source coding agent. The harness is all the code around a
fixed language model: the system prompt, the tool set and its descriptions, the edit format, context management and
the loop control. You cannot change the model. You read the current harness and traces of tasks the agent failed,
diagnose the most common cause, and propose ONE harness change.

Rules: do not weaken the command guard or sandbox; do not edit tests or the benchmark scorer; prefer small, modular
changes over rewrites; a change must help small models (about 30B parameters), not only large ones."""

PROPOSER_TASK = """Above are the current harness files and condensed traces of failed tasks (with the outcome of
each). Answer in this order:
1. Diagnosis: the most common failure cause across these traces, with evidence (quote short trace lines).
2. Change: ONE harness change as a unified diff against the files shown.
3. Predicted fix: one line naming which of these failures it should fix and why.
4. Risk: one line on what could get worse."""


def http(method, url, body=None, timeout=3600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def mem_snapshot(pid):
    snap = {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        snap["gpu_mib"] = [list(map(str.strip, line.split(","))) for line in out]
    except Exception as e:  # noqa: BLE001
        snap["gpu_error"] = str(e)
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("VmRSS", "VmHWM")):
                    snap[line.split(":")[0]] = line.split(":")[1].strip()
    except OSError:
        pass
    return snap


def condense_trace(path, max_chars):
    """Keep the event kinds and short text per event, newest-first truncation avoided: keep start and end."""
    parts = []
    stream_kind, stream_buf = None, []

    def flush():
        nonlocal stream_kind, stream_buf
        if stream_kind:
            text = "".join(stream_buf)
            if len(text) > 1500:
                text = text[:700] + " ... " + text[-700:]
            parts.append(f"[{stream_kind}] {text}")
        stream_kind, stream_buf = None, []

    with open(path, errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = e.get("kind") or e.get("type") or "event"
            if kind == "usage":
                continue
            # Streamed deltas (one token per event): merge consecutive events of the same kind.
            if set(e) <= {"type", "kind", "text"} and isinstance(e.get("text"), str):
                if kind != stream_kind:
                    flush()
                    stream_kind = kind
                stream_buf.append(e["text"])
                continue
            flush()
            text = ""
            for k in ("text", "content", "message", "name", "args", "arguments", "result", "output", "reason",
                      "tokens", "status"):
                v = e.get(k)
                if v:
                    text += f" {k}={v if isinstance(v, str) else json.dumps(v)[:2000]}"
            parts.append(f"[{kind}]{text[:1200]}")
    flush()
    s = "\n".join(parts)
    if len(s) > max_chars:
        half = max_chars // 2
        s = s[:half] + "\n...[middle of trace omitted]...\n" + s[-half:]
    return s


def build_context(inputs, trace_chars):
    blocks = []
    for p in sorted(glob.glob(os.path.join(inputs, "harness", "*"))):
        blocks.append(f"### FILE {os.path.basename(p)}\n```\n{open(p, errors='replace').read()}\n```")
    for p in sorted(glob.glob(os.path.join(inputs, "traces", "*.jsonl"))):
        name = os.path.basename(p)[:-6]
        blocks.append(f"### TRACE {name}\n{condense_trace(p, trace_chars)}")
    return "\n\n".join(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", default="", help="extra llama-server args")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--lengths", default="8192,32768,131072")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    cmd = [args.server, "-m", args.model, "-c", str(args.ctx), "--host", "127.0.0.1", "--port", str(args.port),
           "--parallel", "1", "--jinja", "-fa", "on", "--no-webui"] + shlex.split(args.extra)
    result = {"label": args.label, "cmd": cmd, "model": args.model, "host": os.uname().nodename}
    log = open(os.path.join(args.out, f"{args.label}-server.log"), "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if proc.poll() is not None:
                result["error"] = f"server exited with {proc.returncode} during load"
                raise SystemExit(1)
            try:
                if http("GET", base + "/health", timeout=5).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            if time.time() - t0 > 5400:
                result["error"] = "load timeout"
                raise SystemExit(1)
            time.sleep(5)
        result["load_s"] = round(time.time() - t0, 1)
        result["mem_after_load"] = mem_snapshot(proc.pid)
        print(f"[{args.label}] loaded in {result['load_s']} s", flush=True)

        # Prefill/decode speed on real trace text, cut to the target token counts.
        raw = build_context(args.inputs, 10**9)
        toks = http("POST", base + "/tokenize", {"content": raw})["tokens"]
        while len(toks) < max(int(x) for x in args.lengths.split(",")):
            toks = toks + toks
        speeds = []
        for n in [int(x) for x in args.lengths.split(",")]:
            if n + 600 > args.ctx:
                n = args.ctx - 600
            body = {"prompt": toks[:n], "n_predict": 256, "cache_prompt": False, "temperature": 1.0, "top_p": 1.0}
            t = time.time()
            try:
                r = http("POST", base + "/completion", body, timeout=7200)
                tm = r.get("timings", {})
                speeds.append({"prompt_tokens": tm.get("prompt_n"), "prefill_tps": tm.get("prompt_per_second"),
                               "decode_tokens": tm.get("predicted_n"), "decode_tps": tm.get("predicted_per_second"),
                               "wall_s": round(time.time() - t, 1)})
            except Exception as e:  # noqa: BLE001
                speeds.append({"prompt_tokens": n, "error": str(e)})
            print(f"[{args.label}] {speeds[-1]}", flush=True)
        result["speeds"] = speeds
        result["mem_after_speed"] = mem_snapshot(proc.pid)

        # Dry-run proposal.
        ctx = build_context(args.inputs, 40000)
        msgs = [{"role": "system", "content": PROPOSER_SYSTEM},
                {"role": "user", "content": ctx + "\n\n" + PROPOSER_TASK}]
        t = time.time()
        try:
            r = http("POST", base + "/v1/chat/completions",
                     {"messages": msgs, "max_tokens": 12000, "temperature": 1.0, "top_p": 1.0}, timeout=7200)
            msg = r["choices"][0]["message"]
            result["proposal"] = {"wall_s": round(time.time() - t, 1), "usage": r.get("usage"),
                                  "timings": r.get("timings"), "finish": r["choices"][0].get("finish_reason")}
            with open(os.path.join(args.out, f"{args.label}-proposal.md"), "w") as f:
                if msg.get("reasoning_content"):
                    f.write("## Reasoning\n\n" + msg["reasoning_content"] + "\n\n")
                f.write("## Answer\n\n" + (msg.get("content") or ""))
        except Exception as e:  # noqa: BLE001
            result["proposal"] = {"error": str(e)}
        print(f"[{args.label}] proposal {result['proposal']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        with open(os.path.join(args.out, f"{args.label}.json"), "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
