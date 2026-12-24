"""Native tool loop with a shared call budget for exploration and compaction."""

import copy
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx

from .checkpoints import Checkpoints
from .context import Context, ContextFull, cap_result, result_message
from .harness_config import HarnessConfig
from .llm import BudgetExceeded, StreamError
from .memory import Memory
from .repair import ParsedResponse, bare_call, native_format, parse_response
from .tools.edit import Editor
from .tools.files import Files
from .tools.registry import registry
from .tools.shell import CommandFailed, Shell, detect_tests
from .workspace import root_path

READ = {"read_file", "grep", "glob", "list_dir"}  # the default HarnessConfig().loop.read_tools


@dataclass
class Outcome:
    status: str
    text: str
    calls: int = 0
    malformed: int = 0

    @property
    def malformed_rate(self):
        return self.malformed / self.calls if self.calls else 0.0


class CallLimit(RuntimeError):
    pass


class Session:
    def __init__(
        self,
        model,
        workspace,
        state_dir,
        *,
        test_cmd=None,
        mode="agent",
        auto=False,
        max_calls=None,
        max_tokens=None,
        adaptive_effort=None,
        emit=None,
        approve=None,
        ask=None,
        timeout=120,
        harness=None,
        executor=None,
    ):
        # harness: a HarnessConfig variant; None is the built-in harness. executor: a command executor
        # name or callable for run and run_tests (None: the local jail). Neither can skip the guard.
        self.harness = harness = (harness if harness is not None else HarnessConfig()).validate()
        caps, self.knobs, self.prompts = harness.caps, harness.loop, harness.prompts
        max_calls = caps.max_calls if max_calls is None else max_calls
        max_tokens = caps.max_tokens if max_tokens is None else max_tokens
        if mode not in {"plan", "agent"} or not 1 <= max_calls <= caps.max_calls or not 1 <= max_tokens <= caps.max_tokens:
            raise ValueError("Invalid mode, call budget or output budget.")
        profile = getattr(model, "profile", None)
        if profile is not None and profile.tool_format != "native" and not self.knobs.repair_tagged_calls:
            raise ValueError("A text tool-call profile needs loop.repair_tagged_calls.")
        self.model, self.root = model, root_path(workspace)
        self.mode, self.auto = mode, auto
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.adaptive_effort = self.knobs.adaptive_effort if adaptive_effort is None else adaptive_effort
        self.read_tools = set(self.knobs.read_tools)
        self.emit = emit or (lambda event: None)
        self.approve = approve or (lambda cmd: False)
        self.ask = ask
        self.stop = threading.Event()
        self.checkpoints = Checkpoints(self.root, Path(state_dir) / "checkpoints")
        self.memory = Memory(state_dir)
        self.shell = Shell(
            self.root,
            self.stop,
            self._approve,
            self._checkpoint,
            timeout=timeout,
            test_cmd=test_cmd,
            executor=executor,
            **harness.shell_options(),
        )
        self.editor = Editor(
            self.root, self._checkpoint, self.shell.prose.append, self._trusted, **harness.editor_options()
        )
        self.tools = registry(self)
        self.context = Context(self._system(), harness)
        self.calls = self.malformed = 0
        self.checkpoint = self.baseline = self.verified = self.tests_ok = None
        self.effort = self.knobs.effort
        self.items = []

    def _trusted(self):
        return self.memory.trusted(self.root)

    def _system(self):
        blocks = [self.prompts.system]
        memory = self.harness.memory
        if memory.repo_notes and (notes := self.memory.repo_notes(self.root)):
            blocks.append(self.prompts.repo_notes + notes)
        if memory.preferences and (facts := self.memory.preferences()):
            blocks.append(self.prompts.preferences + facts)
        return "\n\n".join(blocks)

    def trust(self, trusted):
        self.memory.set_trust(self.root, trusted)
        self.context.messages[0] = {"role": "system", "content": self._system()}
        self.context.anchor = None

    def _approve(self, cmd):
        self.emit({"type": "permission", "cmd": cmd})
        return self.approve(cmd)

    def _checkpoint(self):
        if self.checkpoint is None:
            self.checkpoint = self.checkpoints.snapshot()
            if self.baseline is None:
                self.baseline = self.checkpoint
            self.emit({"type": "checkpoint", "id": self.checkpoint})

    def todo(self, items):
        self.items = list(items)
        self.emit({"type": "todo", "items": self.items})
        return "\n".join(items) or "Task list cleared."

    def ask_user(self, question):
        self.emit({"type": "ask_user", "question": question})
        if self.ask is None:
            raise ValueError("No interactive user is available.")
        answer = self.ask(question)
        if not isinstance(answer, str):
            raise ValueError("The user did not answer.")
        self.shell.user_text.append(answer)
        return answer

    def remember(self, fact):
        return self.memory.remember(fact, self.shell.user_text)

    def run(self, cmd):
        if cmd == (self.shell.test_cmd or detect_tests(self.root)):
            return self.run_tests()
        return self.shell.run(cmd, self.auto)

    def run_tests(self):
        cmd = self.shell.test_cmd or detect_tests(self.root)
        try:
            text = self.shell.run(cmd, self.auto)
        except CommandFailed:
            self.tests_ok = False
            self.effort = self.knobs.effort
            raise
        self.verified = self.checkpoints.current_tree()
        self.tests_ok = True
        return text

    def _verification(self):
        if self.tests_ok is False:
            return "tests_failed", "The last test run failed."
        if self.baseline is not None and self.checkpoints.current_tree() != (self.verified or self.baseline):
            return "unverified", "Workspace changes have not been tested."
        return None

    def _attempt(self):
        if self.stop.is_set():
            raise InterruptedError("Stopped.")
        if self.calls >= self.max_calls:
            raise CallLimit("Model call limit reached.")
        self.calls += 1

    def _complete(self, messages, schemas, effort, max_tokens):
        reply = self.model.complete(
            messages,
            schemas,
            effort=effort,
            max_tokens=max_tokens,
            emit=self.emit,
            stop=self.stop,
            on_attempt=self._attempt,
        )
        self.emit(
            {
                "type": "usage",
                "prompt_tokens": reply.usage.get("prompt_tokens"),
                "completion_tokens": reply.usage.get("completion_tokens"),
                "cost": reply.usage.get("cost"),
                "tokens_per_second": reply.timings.get("predicted_per_second"),
                "cache_n": reply.timings.get("cache_n"),
                "prompt_n": reply.timings.get("prompt_n"),
                "provider": reply.provider,
                "effort": effort,
            }
        )
        return reply

    def _summarize(self, system, history):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": history}]
        tokens = min(self.harness.compaction.summary_tokens, self.max_tokens)
        effort = self.knobs.summary_effort
        if self.model.count(messages, [], effort) + tokens > self.model.n_ctx:
            return None
        reply = self._complete(messages, [], effort, tokens)
        return reply.message.get("content") if reply.finish == "stop" else None

    def explore(self, question):
        context = Context(self.prompts.explore, self.harness)
        context.messages.append({"role": "user", "content": question})
        reader = Files(self.root, self.shell.prose.append, self._trusted, **self.harness.file_options())
        tools = {name: copy.copy(tool) for name, tool in self.tools.items() if name in self.read_tools}
        for name, tool in tools.items():
            # Built-in file tools read through the fresh reader; a variant's read tool keeps its handler.
            if getattr(tool.handler, "__self__", None) is self.editor:
                tool.handler = getattr(reader, tool.handler.__name__)
        status, text = self._interact(context, tools, exploring=True)
        if status != "done":
            raise ValueError(f"Exploration ended ({status}): {text}")
        return cap_result(text, self.harness.caps.explore_report)

    def send(self, text, *, on_start=None, steering=None):
        with self.checkpoints.turn():
            self.stop.clear()
            if on_start:
                on_start()
            self.calls = self.malformed = 0
            self.checkpoint = None
            self.effort = self.knobs.effort
            self.shell.user_text.append(text)
            self.context.messages.append({"role": "user", "content": text})
            tools = {n: t for n, t in self.tools.items() if self.mode != "plan" or t.read_only}
            try:
                status, answer = self._interact(self.context, tools, steering=steering)
            except (CallLimit, ContextFull, BudgetExceeded, InterruptedError, StreamError) as exc:
                status = {
                    CallLimit: "max_calls",
                    ContextFull: "context_full",
                    BudgetExceeded: "cost_cap",
                    InterruptedError: "stopped",
                    StreamError: "stream_error",
                }[type(exc)]
                answer = str(exc)
            except httpx.HTTPError as exc:
                status, answer = "model_error", str(exc)
            result = Outcome(status, answer, self.calls, self.malformed)
            self.emit({"type": "end", **vars(result)})
            return result

    def _nudge(self, context, text):
        context.messages.append({"role": "user", "content": text})
        self.emit({"type": "nudge", "text": text})

    def _dispatch(self, call, tools, prior, repeats, invalid):
        fn = call["function"]
        name = fn.get("name", "")
        if invalid:
            return "invalid_args", invalid, None, 0
        if name not in tools:
            hint = " Use run(cmd)." if name == "bash" and "run" in tools else ""
            return "unknown_tool", f"No tool named {name}.{hint} Tools: {', '.join(tools)}.", None, 0
        args = json.loads(fn["arguments"])
        tool = tools[name]
        error = next(tool.validator.iter_errors(args), None)
        if error:
            field = ".".join(map(str, error.absolute_path)) or "arguments"
            return "invalid_args", f"{name} {field}: {error.message}", None, 0
        key = (name, json.dumps(args, sort_keys=True))
        repeats = repeats + 1 if prior == key else 1
        if repeats >= self.knobs.repeat_limit:
            return "repeated", self.prompts.repeated, key, repeats
        self.emit({"type": "tool_call", "name": name, "args": args, "id": call["id"]})
        try:
            value = tool.handler(**args)
            if name in {"edit", "write_file"}:
                self.emit({"type": "diff", "path": args["path"], "text": value})
            return "ok", str(value), key, repeats
        except PermissionError as exc:
            return "denied", str(exc), key, repeats
        except (ValueError, OSError) as exc:
            if isinstance(exc, InterruptedError):
                raise
            return "tool_error", str(exc), key, repeats

    def _batch(self, context, msg, calls, tools, previous, repeats, exploring):
        error = None
        # Normalize missing/duplicate wire IDs before publishing the message. Every
        # ID gets exactly one result, including unexecuted calls after cancellation.
        seen = {c["id"] for m in context.messages for c in m.get("tool_calls", [])}
        invalid = {}
        for call in calls:
            if not call.get("id") or call["id"] in seen:
                call["id"] = "call_" + uuid4().hex
            seen.add(call["id"])
            fn = call["function"]
            try:
                args = json.loads(fn["arguments"])
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except (ValueError, TypeError, RecursionError) as exc:
                invalid[call["id"]] = f"Invalid JSON arguments for {fn['name']}: {exc}"
                # llama-server must be able to parse the historical arguments on
                # the retry. Only the error result is dispatched for this call.
                fn["arguments"] = "{}"
        msg["tool_calls"] = calls
        context.messages.append(msg)
        pending = None
        caps = self.harness.caps
        limit = caps.batch_size
        for i, call in enumerate(calls):
            if i >= limit or pending or self.stop.is_set():
                status, value = "skipped", "Call was not executed."
            else:
                try:
                    status, value, previous, repeats = self._dispatch(
                        call, tools, previous, repeats, invalid.get(call["id"])
                    )
                except (
                    CallLimit,
                    BudgetExceeded,
                    ContextFull,
                    InterruptedError,
                    StreamError,
                    httpx.HTTPError,
                ) as exc:
                    pending = exc
                    status, value = "skipped", str(exc)
            name = call["function"]["name"]
            if status in {"unknown_tool", "invalid_args"} or i >= limit:
                error = "Malformed tool batch."
            if not exploring and name in self.read_tools and status == "ok" and self.tests_ok is not False:
                self.effort = self.knobs.adaptive_low
            self.emit(
                {"type": "tool_result", "name": name, "id": call["id"], "status": status, "content": value}
            )
            room = (self.model.n_ctx - self.max_tokens) // caps.tool_result_share
            cap = min(caps.tool_result_max, max(caps.tool_result_min, room))
            context.messages.append(
                result_message(call["id"], status, cap_result(value, cap), self.prompts.reminder)
            )
        if pending:
            raise pending
        return error, previous, repeats

    def _apply_steering(self, context, steering):
        notes = steering() if steering else []
        for text in notes:
            context.messages.append({"role": "user", "content": text})
            self.shell.user_text.append(text)
        return bool(notes)

    def _interact(self, context, tools, exploring=False, steering=None):
        schemas = [t.schema() for t in tools.values()]
        previous, repeats, bad_streak = None, 0, 0
        checked = length_nudged = False
        knobs, prompts = self.knobs, self.prompts
        turn_effort = knobs.explore_effort if exploring else self.effort
        while True:
            if self.stop.is_set():
                raise InterruptedError("Stopped.")
            self._apply_steering(context, steering)
            effort = self.effort if self.adaptive_effort and not exploring else turn_effort
            size = context.fit(self.model, schemas, effort, self.max_tokens, self._summarize, self.emit)
            self.emit({"type": "context", "tokens": size, "n_ctx": self.model.n_ctx})
            reply = self._complete(context.messages.copy(), schemas, effort, self.max_tokens)
            context.record_usage(schemas, effort, reply.usage)
            msg = dict(reply.message)
            content = msg.get("content") or ""
            calls = msg.pop("tool_calls", []) or []
            if reply.finish == "length":
                if not content and not calls and not length_nudged and knobs.length_nudge:
                    length_nudged = True
                    context.messages.append(msg)
                    self._nudge(context, prompts.length_nudge)
                    continue
                return "length", "Output limit reached. The incomplete response was discarded."
            if reply.finish not in {"stop", "tool_calls", "function_call"}:
                return "model_stop", f"The provider stopped generation ({reply.finish})."
            error = None
            if not calls:
                parsed = parse_response(content) if knobs.repair_tagged_calls else ParsedResponse(content.strip())
                leaked = parsed.tool_call
                if not leaked and not parsed.error and knobs.repair_bare_calls:
                    leaked, offset = bare_call(content, tools)
                    if leaked:
                        parsed.text = content[:offset].strip()
                if leaked:
                    msg["content"] = parsed.text
                    calls = [
                        {
                            "type": "function",
                            "function": {"name": leaked.name, "arguments": json.dumps(leaked.args)},
                        }
                    ]
                    self.emit({"type": "repaired", "name": leaked.name})
                elif (
                    parsed.error
                    or native_format(content)
                    or "<tool_call" in content
                    or not content.strip()
                    or reply.finish != "stop"
                ):
                    error = parsed.error or prompts.incomplete
                else:
                    skip = exploring or self.mode == "plan" or not knobs.test_nudge
                    issue = None if skip else self._verification()
                    if issue:
                        if checked:
                            return issue
                        checked = True
                        context.messages.append(msg)
                        self._nudge(context, issue[1] + prompts.test_nudge)
                        continue
                    context.messages.append(msg)
                    if self._apply_steering(context, steering):
                        continue
                    return "done", content
            if error:
                context.messages.append(msg)
                self._nudge(context, error)
            else:
                error, previous, repeats = self._batch(
                    context, msg, calls, tools, previous, repeats, exploring
                )
            if error:
                bad_streak += 1
                self.malformed += 1
                if bad_streak >= knobs.malformed_limit:
                    n = knobs.malformed_limit
                    return "malformed", f"{'Three' if n == 3 else n} consecutive malformed replies."
            else:
                bad_streak = 0
