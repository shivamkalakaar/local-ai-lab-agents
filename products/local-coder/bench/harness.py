"""One fresh, noninteractive agent process per exercise."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .execution import command
from .protocol import CONFIG, ROOT, atomic_json


def execute(spec, cmd, log, timeout, stopped=None):
    return command(*(Path(spec[k]) for k in ("work", "cache", "scratch")),
                   spec["isolation"], cmd, log, timeout, stopped)


def ours(spec, out):
    from coder.harness_config import HarnessConfig
    from coder.llm import Client
    from coder.loop import Session
    from coder.guard import check_deny_rules
    from coder.model_profile import get_profile, with_portable_counting
    profile = get_profile(spec.get("profile"))
    if spec["counting"] == "portable":
        # Fixed per-slot context and UTF-8 byte counts instead of llama-server's /props and /tokenize.
        profile = with_portable_counting(profile, CONFIG["per_slot_context"])
    client = Client(spec["proxy"] + "/v1", model=CONFIG["proxy"]["model"], profile=profile)
    harness = None
    record = dict(snapshot=CONFIG["coder_snapshot"], auto=True,
                  adaptive_effort=False, counting=spec["counting"], test_command=spec["test_cmd"],
                  max_calls=spec["calls"], max_tokens=CONFIG["proxy"]["max_tokens"], timeout=CONFIG["command_seconds"])
    if variant := spec.get("harness_config"):
        harness = HarnessConfig.from_dict(variant["config"])
        if harness.digest() != variant["sha256"]:
            raise ValueError("The harness config does not match its recorded sha256.")
        record["harness_config"] = dict(name=variant["name"], sha256=variant["sha256"])
    if "profile" in spec:
        record["profile"] = profile.name
    atomic_json(out / "harness.json", record)
    with (out / "events.jsonl").open("w") as log:
        session = Session(client, spec["work"], out / "state", auto=True, test_cmd=spec["test_cmd"],
                          timeout=CONFIG["command_seconds"], max_calls=spec["calls"],
                          max_tokens=CONFIG["proxy"]["max_tokens"], harness=harness,
                          emit=lambda e: print(json.dumps(e, default=str), file=log, flush=True))
        session.shell.check = lambda cmd, *_: check_deny_rules(cmd)
        session.shell.execute = lambda root, cmd, log, timeout, stopped: execute(spec, cmd, log, timeout, stopped)
        result = session.send(spec["task"])
    return {"status": result.status, "harness_malformed": result.malformed}


def mini(spec, out):
    import minisweagent
    import yaml
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.litellm_model import LitellmModel

    class Environment(LocalEnvironment):
        def execute(self, action, cwd="", *, timeout=None):
            try:
                with tempfile.TemporaryFile() as log:
                    rc, reason = execute(spec, action.get("command", ""), log, CONFIG["command_seconds"])
                    log.seek(0)
                    result = dict(output=log.read().decode(errors="replace"), returncode=rc, exception_info=reason or "")
            except (ValueError, PermissionError) as exc:
                result = dict(output="", returncode=-1, exception_info=str(exc))
            self._check_finished(result)
            return result

    cfg = yaml.safe_load((Path(minisweagent.__file__).parent / "config/mini.yaml").read_text())
    agent_cfg = dict(cfg["agent"])
    agent_cfg.pop("mode", None)
    agent_cfg.update(step_limit=spec["calls"], cost_limit=0, output_path=out / "trajectory.json")
    atomic_json(out / "harness.json", dict(version=CONFIG["mini"], stock=cfg,
                overrides=dict(mode="noninteractive", step_limit=spec["calls"], cost_limit=0,
                               cost_tracking="ignore_errors", timeout=CONFIG["command_seconds"])))
    kwargs = dict(cfg["model"].get("model_kwargs", {}), api_base=spec["proxy"] + "/v1", api_key="local",
                  timeout=CONFIG["task_seconds"]+60)
    model = LitellmModel(model_name="openai/" + CONFIG["proxy"]["model"], model_kwargs=kwargs,
                         observation_template=cfg["model"]["observation_template"],
                         format_error_template=cfg["model"]["format_error_template"], cost_tracking="ignore_errors")
    agent = DefaultAgent(model, Environment(cwd=spec["work"], timeout=CONFIG["command_seconds"],
                                            env=cfg["environment"]["env"]), **agent_cfg)
    from litellm.exceptions import ContextWindowExceededError
    try:
        result = agent.run(spec["task"])
    except ContextWindowExceededError:
        result = {"exit_status": "context_full"}
    return {"status": result.get("exit_status", "unknown"),
            "harness_malformed": sum((m.get("extra") or {}).get("interrupt_type") == "FormatError"
                                     for m in agent.messages)}


def pi(spec, out):
    agentdir = out / "pi"
    agentdir.mkdir()
    model = CONFIG["proxy"]["model"]
    provider = {"baseUrl": spec["proxy"] + "/v1", "api": "openai-completions", "apiKey": "local",
                "models": [{"id": model, "reasoning": True, "contextWindow": CONFIG["per_slot_context"],
                            "maxTokens": CONFIG["proxy"]["max_tokens"]}]}
    atomic_json(agentdir / "models.json", {"providers": {"bench": provider}})
    env = dict(os.environ, LC_BENCH_SPEC=str(out / "spec.json"),
               LC_BENCH_PYTHON=sys.executable, PI_SKIP_VERSION_CHECK="1", PI_OFFLINE="1")
    argv = ["pi", "--mode", "json", "--print", "--agent-dir", str(agentdir), "--no-session",
            "--no-extensions", "-e", str(ROOT / "bench/pi-tools.mjs"), "--no-context-files",
            "--no-skills", "--no-prompt-templates", "--no-mcp", "--tools", "read,bash,edit,write",
            "--provider", "bench", "--model", model, "--thinking", "high", spec["task"]]
    atomic_json(out / "harness.json", dict(version=CONFIG["pi"], argv=argv[:-1], model=provider,
                tools_extension="bench/pi-tools.mjs"))
    with (out / "events.jsonl").open("w") as log:
        rc = subprocess.run(argv, stdout=log, env=env, cwd=spec["work"]).returncode
    last = None
    for line in (out / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("type") == "message_end" and event.get("message", {}).get("role") == "assistant":
            last = event["message"].get("stopReason")
    return {"status": "done" if rc == 0 and last in {"stop", "length"} else f"pi_error({rc},{last})"}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    spec = json.loads(path.read_text())
    result = {"local-coder": ours, "mini-swe-agent": mini, "pi": pi}[spec["harness"]](spec, path.parent)
    atomic_json(path.parent / "outcome.json", result)
