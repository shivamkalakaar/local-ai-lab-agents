"""Run mini-swe-agent v2.4.6 (its stock mini.yaml tool-calling config) on one task.

Usage: python run_mini.py <spec.json>
"""

import json
import sys
from pathlib import Path

import yaml

import minisweagent
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel

spec = json.loads(Path(sys.argv[1]).read_text())
rundir = Path(spec["rundir"])
cfg = yaml.safe_load((Path(minisweagent.__file__).parent / "config" / "mini.yaml").read_text())

# Stock prompts and templates; only the limits change (to match Local Coder's) and the
# interactive "confirm" mode is dropped because nobody is at the keyboard.
agent_cfg = {k: v for k, v in cfg["agent"].items() if k != "mode"}
agent_cfg.update(step_limit=60, cost_limit=0, output_path=rundir / "trajectory.json")

model = LitellmModel(
    model_name="openai/thinkingmachines/inkling-2-mini",
    model_kwargs={
        **cfg["model"].get("model_kwargs", {}),
        "api_base": spec["proxy_root"] + "/v1",
        "api_key": "proxy-holds-the-real-key",
    },
    observation_template=cfg["model"]["observation_template"],
    format_error_template=cfg["model"]["format_error_template"],
    cost_tracking="ignore_errors",  # the proxy meters cost for both harnesses
)
env = LocalEnvironment(cwd=spec["work"], timeout=spec["cmd_timeout"], env=cfg["environment"]["env"])
agent = DefaultAgent(model, env, **agent_cfg)

status = "error"
try:
    status = agent.run(spec["task"]).get("exit_status", "unknown")
finally:
    malformed = sum(
        1 for m in agent.messages if (m.get("extra") or {}).get("interrupt_type") == "FormatError"
    )
    (rundir / "result.json").write_text(json.dumps({
        "status": status,
        "calls": agent.n_calls,
        "malformed": malformed,
        "final_text": str(agent.messages[-1].get("content", ""))[:3000] if agent.messages else "",
    }))
