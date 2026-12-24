"""Run Local Coder against a local Inkling llama-server or another OpenAI-compatible model server."""

import argparse
import json
import os
from pathlib import Path
import sys

from .harness_config import HarnessConfig
from .llm import Client
from .loop import Session
from .model_profile import get_profile

AUTO_NOTICE = "Auto mode: commands run without asking. Deny rules, protected paths and the workspace limit still apply."


def main(argv=None):
    parser = argparse.ArgumentParser(prog="local-coder")
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--workspace", type=Path, default=Path.cwd(), help="directory to inspect and edit")
    options.add_argument("--base-url", default=os.getenv("LOCAL_CODER_BASE_URL", "http://127.0.0.1:8080/v1"),
                         help="llama-server OpenAI-compatible URL")
    options.add_argument("--test-command", help="command to verify changes in this workspace")
    options.add_argument("--auto", action="store_true",
                         help="run commands without asking; deny rules, protected paths and the workspace limit"
                              " still apply")
    default_state = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "local-coder"
    options.add_argument("--state-dir", type=Path, default=default_state, help="checkpoint and preference storage")
    options.add_argument("--model", help="served model name (default: the profile's model)")
    options.add_argument("--profile", help="model profile: a built-in name or a .toml/.json file"
                                           " (default: inkling-2-mini)")
    options.add_argument("--harness-config", type=Path, help="harness variant file (.toml or .json)")
    options.add_argument("--allow-stub-profile", action="store_true",
                         help="run with a profile whose formats are not checked yet (development only)")
    commands = parser.add_subparsers(dest="command", required=True)
    task = commands.add_parser("run-task", parents=[options], help="run one coding request")
    task.add_argument("prompt")
    task.add_argument("--json", action="store_true", help="write tool events and the final result as JSON lines")
    commands.add_parser("chat", parents=[options], help="keep a conversation open for follow-up requests")
    web = commands.add_parser("serve", parents=[options], help="open the browser workspace on loopback")
    web.add_argument("--port", type=int, default=8000, help="use 0 to assign a free port")
    web.add_argument("--host", default="127.0.0.1",
                     help="bind address; anything beyond loopback also needs --public-host (hosted demo)")
    web.add_argument("--public-host", help="the HTTPS tunnel's host name; the only non-loopback Host accepted")
    web.add_argument("--scripted", action="store_true", help="use the offline starter-project demo")
    web.add_argument("--gpu")
    web.add_argument("--quant")
    web.add_argument("--dollar-cap", type=float, help="spending limit for a configured OpenRouter provider")
    args = parser.parse_args(argv)
    try:
        if args.profile is not None and get_profile(args.profile).stub:
            if not args.allow_stub_profile:
                raise ValueError(f"Profile {args.profile} is a stub: its formats are not checked yet."
                                 " Pass --allow-stub-profile to run it anyway.")
            print(f"Profile {args.profile} is a stub: its formats are not checked yet.", file=sys.stderr, flush=True)
        args.harness = HarnessConfig.load(args.harness_config) if args.harness_config else None
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    if args.command == "serve":
        from .server import serve
        return serve(args)
    interactive = args.command == "chat"
    structured = getattr(args, "json", False)

    def emit(event):
        kind = event["type"]
        if structured:
            if kind not in {"text", "thinking"}:
                print(json.dumps(event, ensure_ascii=False), flush=True)
        elif kind == "tool_call":
            print(f"  {event['name']}", file=sys.stderr, flush=True)
        elif kind == "end":
            print(event["text"], flush=True)

    def approve(cmd):
        if args.test_command and cmd == args.test_command:
            return True
        return interactive and input(f"Run {cmd!r}? [y/N] ").strip().lower() in {"y", "yes"}

    if args.auto:
        print(AUTO_NOTICE, file=sys.stderr, flush=True)
    try:
        # Only flags the user gave reach the client, so the default call is unchanged.
        chosen = {k: v for k, v in dict(model=args.model, profile=args.profile).items() if v is not None}
        session = Session(Client(args.base_url, **chosen), args.workspace, args.state_dir,
                          test_cmd=args.test_command, auto=args.auto, approve=approve,
                          ask=input if interactive else None, emit=emit, harness=args.harness)
        if not interactive:
            return 0 if session.send(args.prompt).status == "done" else 1
        while True:
            prompt = input("You> ").strip()
            if prompt:
                session.send(prompt)
    except EOFError:
        return 0 if interactive else 1
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
