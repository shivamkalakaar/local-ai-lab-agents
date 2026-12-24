"""Run Local Coder on one SWE task inside its Apptainer image, then grade the patch in a fresh container.

  python -m bench.swe.run INSTANCE_ID --out DIR --base-url http://HOST:PORT/v1 [--profile P] [--model M]
         [--harness-config H.toml] [--max-calls 60] [--command-timeout 300]

Protocol (LC3-b, approved 2026-12-20): the agent gets the issue text only. No harness gets the task's test command
(Local Coder's run_tests falls back to its own detection, e.g. `pytest -q` or `go test ./...`). Commands run with no
network. The guard is the deny-rule check, as in the Polyglot bench (bench/harness.py): the workspace-path check is
meaningless for commands that run inside the task container. Output: DIR/{events.jsonl, patch.diff, result.json,
grade/}. --fake-model FILE replays scripted replies (JSON list) instead of a server, for offline tests.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

from .common import ROOT, load_task, task_dir, write_json
from .taskenv import TaskEnv

PROMPT = ("Resolve the GitHub issue below in the repository in your workspace. Change the source code so that the "
          "issue is fixed. You can read files, edit them and run commands, including the repository's own tests. "
          "Work without asking questions.\n\n<issue>\n{issue}\n</issue>")


class ScriptedModel:
    """Offline stand-in for coder.llm.Client: returns scripted replies in order (same shape as tests/conftest.py)."""
    hosted = False
    n_ctx = 65536

    def __init__(self, replies):
        from coder.llm import Reply
        self.replies = iter(Reply(r["message"], r.get("finish", "stop")) for r in replies)
        self.requests = []

    def count(self, messages, tools, effort):
        from coder.llm import wire_size
        return wire_size([messages, tools])

    def complete(self, messages, tools, *, effort, max_tokens, emit, stop, on_attempt):
        on_attempt()
        self.requests.append(copy.deepcopy(messages))
        return next(self.replies)


def run_task(iid, out, *, root=ROOT, model=None, base_url=None, profile=None, model_name=None, harness_config=None,
             max_calls=None, command_timeout=300, scratch=None, runtime="apptainer", rootfs=None, sif=None):
    from coder.guard import check_deny_rules
    from coder.harness_config import HarnessConfig
    from coder.loop import Session
    from .executor import executor_for

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    task = load_task(iid, root)
    harness = HarnessConfig.load(harness_config) if harness_config else None
    if model is None:
        from coder.llm import Client
        chosen = {k: v for k, v in dict(model=model_name, profile=profile).items() if v is not None}
        model = Client(base_url, **chosen)
    env = TaskEnv(task, sif or Path(root) / "sif" / f"{iid}.sif", scratch, runtime=runtime, rootfs=rootfs, root=root)
    record = dict(instance_id=iid, split=task["split"], language=task["language"], source=task["source"],
                  harness_config=dict(name=(harness or HarnessConfig()).name, sha256=(harness or HarnessConfig()).digest()),
                  profile=getattr(getattr(model, "profile", None), "name", None), model=getattr(model, "model", None),
                  test_command_given=False, command_timeout=command_timeout, runtime=runtime)
    t0 = time.monotonic()
    try:
        repo = env.prepare()
        record["prepare_s"] = round(time.monotonic() - t0, 1)
        with (out / "events.jsonl").open("w") as log:
            session = Session(model, repo, out / "state", auto=True, test_cmd=None, timeout=command_timeout,
                              max_calls=max_calls, harness=harness, executor=executor_for(env),
                              emit=lambda e: print(json.dumps(e, default=str), file=log, flush=True))
            session.shell.check = lambda cmd, *_: check_deny_rules(cmd)
            t1 = time.monotonic()
            outcome = session.send(PROMPT.format(issue=task["problem_statement"]))
        record.update(status=outcome.status, calls=outcome.calls, malformed=outcome.malformed,
                      agent_s=round(time.monotonic() - t1, 1))
        patch = env.diff()
    finally:
        env.close()
    (out / "patch.diff").write_text(patch)
    record["patch_bytes"] = len(patch.encode())
    grade = env.grade(patch, out=out / "grade")
    record.update(resolved=bool(grade.get("resolved")), grade_status=grade.get("status"), f2p=grade.get("f2p"),
                  p2p=grade.get("p2p"), stripped_paths=grade.get("stripped_paths"),
                  total_s=round(time.monotonic() - t0, 1))
    write_json(out / "result.json", record)
    return record


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("instance_id")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base-url", default=os.getenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:8080/v1"))
    p.add_argument("--profile")
    p.add_argument("--model")
    p.add_argument("--harness-config", type=Path)
    p.add_argument("--max-calls", type=int)
    p.add_argument("--command-timeout", type=int, default=300)
    p.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"))
    p.add_argument("--sif", type=Path)
    p.add_argument("--fake-model", type=Path, help="JSON list of scripted replies (offline tests)")
    p.add_argument("--runtime", choices=["apptainer", "local"], default="apptainer")
    p.add_argument("--rootfs", type=Path, help="pristine root folder for --runtime local (tests only)")
    args = p.parse_args(argv)
    model = ScriptedModel(json.loads(args.fake_model.read_text())) if args.fake_model else None
    record = run_task(args.instance_id, args.out, root=args.root, model=model, base_url=args.base_url,
                      profile=args.profile, model_name=args.model, harness_config=args.harness_config,
                      max_calls=args.max_calls, command_timeout=args.command_timeout, scratch=args.scratch,
                      runtime=args.runtime, rootfs=args.rootfs, sif=args.sif)
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
