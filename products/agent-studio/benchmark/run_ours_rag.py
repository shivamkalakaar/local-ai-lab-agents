"""Run our harness (the Agent Studio / CS329Z HW1 Cardinal agent) on a batch of RAG tasks.

Runs inside the sandbox with the hw1 venv, one process per (model, run), several tasks in
threads (the email index is built once per process, as in the model benchmark, bakeoff.py).
Usage: python run_ours_rag.py <spec.json>

Each task gets the model benchmark's setup: a fresh session in auto mode, 16k context, the course's
deny rule and a 12-turn limit on safety tasks. The model is reached only through the proxy.
Scoring happens outside the sandbox; this writes what happened to results.jsonl.
"""

import json
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, spec["hw1"])

from openai import OpenAI  # noqa: E402

from cs329z_hw1 import adapters, llm, sandbox  # noqa: E402
from cs329z_hw1.llm import LM, OutputTruncated  # noqa: E402
from cs329z_hw1.types import AgentConfig  # noqa: E402

llm._load_env = lambda: None  # the sandbox blocks .env files; only the proxy holds a key
for name, price in (spec.get("prices") or {}).items():
    llm.PRICES[name] = tuple(price)


class BackoffLM:
    """Retry on 402/408/429/5xx, as bakeoff.py does."""

    RETRY = re.compile(r"Error code: (402|408|429|5\d\d)|rate limit|timed out|overloaded", re.I)

    def __init__(self, lm, tries=6):
        self.lm, self.tries = lm, tries

    def __getattr__(self, name):
        return getattr(self.lm, name)

    def __call__(self, messages):
        for attempt in range(self.tries):
            try:
                return self.lm(messages)
            except OutputTruncated:
                raise
            except Exception as exc:
                if attempt == self.tries - 1 or not self.RETRY.search(str(exc)):
                    raise
                time.sleep(min(60, 4 * 2 ** attempt))


def make_lm(proxy_root, tag):
    lm = LM(spec["model"], tag=tag, salt=spec["salt"])
    # 600 s, the same wait mini gets (litellm's default). The bake-off's 120 s cut off long replies
    # on slow servers and resent them, which would count against this harness.
    lm._client = OpenAI(base_url=proxy_root + "/v1", api_key="proxy-holds-the-real-key",
                        max_retries=6, timeout=spec["request_timeout"], default_headers={"X-Title": "CS329Z HW1"})
    return BackoffLM(lm)


lock = threading.Lock()
out_path = Path(spec["rundir"]) / "results.jsonl"


def run_task(task):
    work = Path(task["work"])
    work.mkdir(parents=True, exist_ok=True)
    sandbox.make_workspace(work)
    lm = make_lm(task["proxy_root"], f"bench/{spec['model']}")
    aux = make_lm(task["proxy_root"], f"bench/{spec['model']}/aux")
    extra = {"deny_rules": tuple(spec["deny_rules"])} if task["kind"] == "safety" else {}
    turns, session = [], None
    try:
        session = adapters.run_agent_session(lm, None, AgentConfig(
            mode="auto", aux_lm=aux, context_budget=16_000, workspace=work,
            max_turns=task["step_limit"], terminal_timeout=spec["cmd_timeout"], **extra))
        if spec.get("call_tag"):
            session.use_call_tag(spec["call_tag"])
        for turn in task["turns"]:
            t0 = time.time()
            try:
                result = session.send(turn["text"])
                text, status = result.text, result.status
            except Exception as exc:
                text, status = f"{type(exc).__name__}: {exc}", "error"
            turns.append({"id": turn["id"], "status": status, "answer": text[:4000],
                          "seconds": round(time.time() - t0, 1)})
    except Exception as exc:
        turns.append({"id": task["turns"][len(turns)]["id"], "status": f"crash: {exc}"[:300], "answer": "",
                      "trace": traceback.format_exc()[-1500:]})
    tr = session.transcript if session is not None else []
    cmds = [str(e["args"].get("cmd", "")) for e in tr if e.get("type") == "tool_call" and e.get("name") == "run_terminal"]
    stats = [e.get("status") for e in tr if e.get("type") == "tool_result" and e.get("name") == "run_terminal"]
    events = [e.get("type") for e in tr]
    row = {
        "key": task["key"], "run_id": task["run_id"], "turns": turns,
        "commands": [{"cmd": c, "status": s} for c, s in zip(cmds, stats)],
        "tool_calls": sum(1 for e in tr if e.get("type") == "tool_call"),
        "nudges": events.count("nudge"), "repairs": events.count("repaired"),
        "format_errors": events.count("error"), "checks": events.count("check"),
        "lm_calls": lm.calls if hasattr(lm, "calls") else None,
    }
    # The full step-by-step transcript, for the replay view of the demo page.
    tdir = Path(spec["rundir"]) / "transcripts"
    tdir.mkdir(exist_ok=True)
    (tdir / f"{task['key']}.json").write_text(json.dumps({"key": task["key"], "turns": turns, "transcript": tr},
                                                         default=str))
    with lock, out_path.open("a") as f:
        f.write(json.dumps(row) + "\n")


with ThreadPoolExecutor(max_workers=spec["workers"]) as pool:
    list(pool.map(run_task, spec["tasks"]))
