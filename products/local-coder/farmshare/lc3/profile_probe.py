"""LC3 Phase 1: check how one model behaves behind llama-server --jinja before its ModelProfile is filled in (stdlib only).

For each model: the chat template's thinking and tool markers, the training context, whether a tool call comes back as
a parsed `tool_calls` entry, whether a two-turn tool exchange works, and how the reply changes with each candidate
thinking switch (reasoning_effort, chat_template_kwargs enable_thinking / reasoning_effort). Writes <out>/<label>.json.
"""
import argparse
import json
import re
import shlex
import subprocess
import time
import urllib.request

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from the workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
SYSTEM = "You are a coding agent. Use the tools to inspect the repository before answering."
USER = "What does the function parse_date in src/dates.py return? Read the file first."
FILE = "def parse_date(text):\n    \"\"\"Return a datetime.date for an ISO date string.\"\"\"\n    return date.fromisoformat(text)\n"


def http(method, url, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def ask(base, messages, extra):
    t = time.monotonic()
    body = dict(model="m", messages=messages, tools=TOOLS, temperature=0, max_tokens=2048, **extra)
    try:
        r = http("POST", f"{base}/v1/chat/completions", body)
    except Exception as e:  # noqa: BLE001
        return dict(error=str(e)[:300])
    msg, choice = r["choices"][0]["message"], r["choices"][0]
    return dict(seconds=round(time.monotonic() - t, 1), finish=choice.get("finish_reason"),
                tool_calls=[c["function"] for c in msg.get("tool_calls") or []],
                content=(msg.get("content") or "")[:400], reasoning_chars=len(msg.get("reasoning_content") or ""),
                completion_tokens=r.get("usage", {}).get("completion_tokens"), message=msg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--extra", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    cmd = [args.server, "-m", args.model, "-c", str(args.ctx), "--host", "127.0.0.1", "--port", str(args.port),
           "--jinja", "-ngl", "999", "-fa", "on", "--no-webui", *shlex.split(args.extra)]
    out = dict(label=args.label, cmd=cmd)
    proc = subprocess.Popen(cmd, stdout=open(f"{args.out}/{args.label}-server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                if http("GET", f"{base}/health", timeout=5).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            if proc.poll() is not None:
                raise SystemExit(f"server exited {proc.returncode}")
            time.sleep(1)
        props = http("GET", f"{base}/props")
        tpl = props.get("chat_template", "")
        out["template"] = dict(
            chars=len(tpl), markers=sorted(set(re.findall(r"enable_thinking|reasoning_effort|thinking|<think>|"
                                                          r"\[THINK\]|<tool_call>|\[TOOL_CALLS\]|tool_calls", tpl))),
            head=tpl[:1500])
        out["n_ctx_train"] = (http("GET", f"{base}/v1/models")["data"][0].get("meta") or {}).get("n_ctx_train")
        out["default_generation"] = {k: v for k, v in (props.get("default_generation_settings", {}).get("params") or {}).items()
                                     if k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty")}
        variants = {"default": {}, "effort_low": {"reasoning_effort": "low"}, "effort_high": {"reasoning_effort": "high"},
                    "kw_thinking_off": {"chat_template_kwargs": {"enable_thinking": False}},
                    "kw_thinking_on": {"chat_template_kwargs": {"enable_thinking": True}},
                    "kw_effort_low": {"chat_template_kwargs": {"reasoning_effort": "low"}}}
        first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
        out["turn1"] = {}
        for name, extra in variants.items():
            r = ask(base, first, extra)
            out["turn1"][name] = {k: v for k, v in r.items() if k != "message"}
            if name == "default":
                default_msg = r.get("message")
        if default_msg and default_msg.get("tool_calls"):
            call = default_msg["tool_calls"][0]
            second = first + [{k: v for k, v in default_msg.items() if k in ("role", "content", "tool_calls")},
                              {"role": "tool", "tool_call_id": call.get("id", "0"), "content": FILE}]
            r = ask(base, second, {})
            out["turn2"] = {k: v for k, v in r.items() if k != "message"}
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    with open(f"{args.out}/{args.label}.json", "w") as f:
        json.dump(out, f, indent=1)
    t1 = out.get("turn1", {})
    print(args.label, "tool call:", bool(t1.get("default", {}).get("tool_calls")), "turn2:",
          (out.get("turn2") or {}).get("content", "")[:80], "| reasoning chars:",
          {k: v.get("reasoning_chars") for k, v in t1.items()})


if __name__ == "__main__":
    main()
