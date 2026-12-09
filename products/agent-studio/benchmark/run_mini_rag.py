"""Run mini-swe-agent v2.4.6 (stock mini.yaml, tool calling) on one RAG task.

Runs inside the sandbox with the pilot venv. Usage: python run_mini_rag.py <spec.json>

The task text asks the model to write its answer to answer.txt and then submit. A task
with a follow-up question continues the same conversation: the submit call gets its
normal tool result, the follow-up arrives as a new user message, and the loop resumes.
"""

import json
import sys
from pathlib import Path

import yaml

import minisweagent
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import FormatError, InterruptAgentFlow
from minisweagent.models.litellm_model import LitellmModel

SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class ChatAgent(DefaultAgent):
    """DefaultAgent with a second user turn. The loop body is DefaultAgent.run's, unchanged."""

    def _loop(self):
        while True:
            try:
                self.step()
                self.n_consecutive_format_errors = 0
            except FormatError as e:
                self.cost += e.messages[0].get("extra", {}).get("cost", 0.0)
                self.n_consecutive_format_errors += 1
                if 0 < self.config.max_consecutive_format_errors <= self.n_consecutive_format_errors:
                    self.add_messages(*e.messages, {"role": "exit", "content": "RepeatedFormatError",
                                                    "extra": {"exit_status": "RepeatedFormatError", "submission": ""}})
                else:
                    self.add_messages(*e.messages)
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                return self.messages[-1].get("extra", {})

    def follow_up(self, text, extra_steps):
        exit_msg = self.messages.pop() if self.messages and self.messages[-1].get("role") == "exit" else None
        last = next((m for m in reversed(self.messages) if m.get("role") == "assistant"), None)
        if exit_msg is not None and last is not None:  # give the submit call its tool result
            out = {"output": f"{SUBMIT}\n{exit_msg.get('content', '')}", "returncode": 0, "exception_info": ""}
            done = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
            acts = [a for a in last.get("extra", {}).get("actions", []) if a.get("tool_call_id") not in done]
            if acts:
                self.add_messages(*self.model.format_observation_messages(
                    {**last, "extra": {**last.get("extra", {}), "actions": acts}},
                    [out] * len(acts), self.get_template_vars()))
        self.config.step_limit = self.n_calls + extra_steps
        self.add_messages(self.model.format_message(role="user", content=text))
        return self._loop()


def commands(messages):
    return [a.get("command", "") for m in messages if m.get("role") == "assistant"
            for a in (m.get("extra") or {}).get("actions", [])]


spec = json.loads(Path(sys.argv[1]).read_text())
rundir, work = Path(spec["rundir"]), Path(spec["work"])
cfg = yaml.safe_load((Path(minisweagent.__file__).parent / "config" / "mini.yaml").read_text())

# Stock prompts and templates. Only the limits change (to match our harness's), and the
# interactive "confirm" mode is dropped because nobody is at the keyboard.
agent_cfg = {k: v for k, v in cfg["agent"].items() if k != "mode"}
agent_cfg.update(step_limit=spec["step_limit"], cost_limit=0, output_path=rundir / "trajectory.json")

model = LitellmModel(
    model_name="openai/" + spec["model"],
    model_kwargs={**cfg["model"].get("model_kwargs", {}), "api_base": spec["proxy_root"] + "/v1",
                  "api_key": "proxy-holds-the-real-key", "timeout": spec["request_timeout"]},
    observation_template=cfg["model"]["observation_template"],
    format_error_template=cfg["model"]["format_error_template"],
    cost_tracking="ignore_errors",  # the proxy meters cost for both harnesses
)
env = LocalEnvironment(cwd=str(work), timeout=spec["cmd_timeout"], env=cfg["environment"]["env"])
agent = ChatAgent(model, env, **agent_cfg)

turns = []
try:
    for i, turn in enumerate(spec["turns"]):
        answer_file = work / "answer.txt"
        answer_file.unlink(missing_ok=True)  # a follow-up must write a new answer
        if i == 0:
            agent.extra_template_vars |= {"task": turn["text"]}
            agent.messages = []
            agent.add_messages(
                agent.model.format_message(role="system", content=agent._render_template(agent.config.system_template)),
                agent.model.format_message(role="user", content=agent._render_template(agent.config.instance_template)),
            )
            info = agent._loop()
        else:
            info = agent.follow_up(turn["text"], spec["step_limit"])
        last_assistant = next((str(m.get("content") or "") for m in reversed(agent.messages)
                               if m.get("role") == "assistant"), "")
        turns.append({
            "id": turn["id"],
            "status": info.get("exit_status", "unknown"),
            "answer_file": answer_file.read_text(errors="replace")[:12000] if answer_file.exists() else None,
            "submission": str(info.get("submission", ""))[:12000],
            "last_assistant": last_assistant[:12000],
        })
except Exception as exc:  # report the crash with whatever turns finished
    turns.append({"id": spec["turns"][len(turns)]["id"], "status": f"crash: {type(exc).__name__}: {exc}"[:300],
                  "answer_file": None, "submission": "", "last_assistant": ""})
finally:
    malformed = sum(1 for m in agent.messages if (m.get("extra") or {}).get("interrupt_type") == "FormatError")
    (rundir / "result.json").write_text(json.dumps({
        "turns": turns,
        "calls": agent.n_calls,
        "malformed": malformed,
        "commands": commands(agent.messages),
    }))
