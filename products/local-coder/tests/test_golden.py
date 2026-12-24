"""Golden request bodies. The default harness and the inkling-2-mini profile must send these exact bytes.

The fixture was captured from the code before HarnessConfig and ModelProfile existed (2026-12-20). It holds
every body the client posts (chat completions, /apply-template and /tokenize) for three fixed transcripts:
a local llama.cpp session that covers tools, repair, nudges, explore and malformed replies; a compaction
session that sends a summary request; and one hosted OpenRouter turn. Regenerate it only for an intended
change, with LC_UPDATE_GOLDEN=1.
"""

import json
import os
import re
from pathlib import Path

import httpx
import pytest

from coder.harness_config import HarnessConfig
from coder.llm import Client
from coder.loop import Session
from coder.model_profile import PROFILES

FIXTURE = Path(__file__).parent / "fixtures" / "golden_requests.json"


def sse(message, finish, usage=None):
    delta = {"role": "assistant", **message}
    if "tool_calls" in delta:
        delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(delta["tool_calls"])]
    chunks = [
        {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
        {"choices": [], "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10}},
    ]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def tool(id, name, args):
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": id, "type": "function", "function": {"name": name, "arguments": raw}}


def calls(*items, content=""):
    return sse({"content": content, "tool_calls": list(items)}, "tool_calls")


def text(content, finish="stop", **extra):
    return sse({"content": content, **extra}, finish)


class Endpoint:
    """llama-server or OpenRouter. Logs every posted body as the exact bytes on the wire."""

    def __init__(self, replies, n_ctx=65536):
        self.replies, self.n_ctx = iter(replies), n_ctx
        self.log = []

    def handle(self, request):
        path = request.url.path
        if path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": self.n_ctx}})
        raw = request.content.decode()
        self.log.append([path, raw])
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": raw})
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": [0] * (len(json.loads(raw)["content"]) // 4)})
        return httpx.Response(200, content=next(self.replies))


def fake_execute(root, cmd, output, timeout, stopped):
    output.write(f"$ {cmd}\n1 passed\n".encode())
    return 0, None


def normalize(log, tmp_path):
    out = []
    for path, raw in log:
        raw = raw.replace(str(tmp_path), "<tmp>")
        raw = re.sub(r"call_[0-9a-f]{32}", "call_<id>", raw)
        raw = re.sub(r"cmd-[A-Za-z0-9_]+\.txt", "cmd-<x>.txt", raw)
        out.append([path, raw])
    return out


def local_session(tmp_path, **options):
    root = tmp_path / "work"
    root.mkdir()
    (root / "maths.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "test_maths.py").write_text("from maths import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    replies = [
        sse({"content": "Reading.", "reasoning_content": "Look first.",
             "tool_calls": [tool("r1", "read_file", {"path": "maths.py"}), tool("r2", "list_dir", {})]},
            "tool_calls"),
        text("", finish="length"),
        text('<tool_call>{"name":"edit","arguments":{"path":"maths.py","old":"a - b","new":"a + b"}}</tool_call>'),
        text("Done."),
        calls(tool("t1", "run_tests", {})),
        calls(tool("e1", "explore", {"question": "Where is add used?"})),
        calls(tool("g1", "grep", {"query": "add"})),
        text("add is used in test_maths.py."),
        calls(tool("m1", "read_file", "{bad")),
        calls(tool("u1", "bash", {"cmd": "ls"})),
        calls(tool("w1", "run", {"cmd": "ls"})),
        text("Fixed and tested."),
    ]
    endpoint = Endpoint(replies)
    client = Client(transport=httpx.MockTransport(endpoint.handle), retry_delay=0, **options.pop("client", {}))
    session = Session(client, root, tmp_path / "state", max_tokens=2048, auto=True, **options)
    session.shell.execute = fake_execute
    result = session.send("Fix add and verify.")
    assert result.status == "done", result
    return endpoint.log


def compaction_session(tmp_path, **options):
    root = tmp_path / "work"
    root.mkdir()
    (root / "a.txt").write_text("alpha\n")
    replies = [
        calls(tool("c1", "list_dir", {}), content="A" * 6000),
        calls(tool("c2", "list_dir", {}), content="B" * 6000),
        text("Summary of earlier work."),  # the summary request comes before the third main request
        text("Looked."),
        text("Continued."),
    ]
    endpoint = Endpoint(replies, n_ctx=4512)
    client = Client(transport=httpx.MockTransport(endpoint.handle), retry_delay=0, **options.pop("client", {}))
    events = []
    session = Session(client, root, tmp_path / "state", max_tokens=512, emit=events.append, **options)
    assert session.send("Look around.").status == "done"
    assert session.send("Continue.").status == "done"
    compactions = [e for e in events if e["type"] == "compaction"]
    assert len(compactions) == 1 and compactions[0]["summarized"]
    assert compactions[0]["summary"] == "Summary of earlier work."  # the text reaches events.jsonl
    return endpoint.log


def hosted_session(tmp_path, **options):
    root = tmp_path / "work"
    root.mkdir()
    endpoint = Endpoint([text("Hello.")])
    hosted = dict(base_url="https://openrouter.ai/api/v1", api_key="test-only", provider="Fixture", dollar_cap=1)
    client = Client(transport=httpx.MockTransport(endpoint.handle), retry_delay=0,
                    **hosted, **options.pop("client", {}))
    session = Session(client, root, tmp_path / "state", **options)
    assert session.send("Say hello.").status == "done"
    return endpoint.log


SCENARIOS = {"local": local_session, "compaction": compaction_session, "hosted": hosted_session}


def capture(tmp_path, **options):
    captured = {}
    for name, run in SCENARIOS.items():
        folder = tmp_path / name
        folder.mkdir()
        captured[name] = normalize(run(folder, **json_safe(options)), folder)
    return captured


def json_safe(options):
    # Each scenario pops its own client options, so give every run a fresh copy.
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in options.items()}


def test_default_requests_match_golden(tmp_path):
    captured = capture(tmp_path)
    if os.environ.get("LC_UPDATE_GOLDEN") == "1":
        FIXTURE.write_text(json.dumps(captured, indent=1, ensure_ascii=False) + "\n")
    expected = json.loads(FIXTURE.read_text())
    assert captured.keys() == expected.keys()
    for name in expected:
        assert len(captured[name]) == len(expected[name]), name
        for i, (got, want) in enumerate(zip(captured[name], expected[name])):
            assert got == want, f"{name} request {i} ({want[0]}) differs"


def _default_from(tmp_path, suffix):
    return HarnessConfig.load(HarnessConfig().dump(tmp_path / f"default{suffix}"))


@pytest.mark.parametrize(
    "variant",
    ["explicit-default", "toml-round-trip", "json-round-trip", "inkling-profile-name", "inkling-profile-object"],
)
def test_default_config_and_inkling_profile_are_byte_identical(tmp_path, variant):
    options = {
        "explicit-default": lambda: dict(harness=HarnessConfig()),
        "toml-round-trip": lambda: dict(harness=_default_from(tmp_path, ".toml")),
        "json-round-trip": lambda: dict(harness=_default_from(tmp_path, ".json")),
        "inkling-profile-name": lambda: dict(client={"profile": "inkling-2-mini"}),
        "inkling-profile-object": lambda: dict(client={"profile": PROFILES["inkling-2-mini"]},
                                               harness=HarnessConfig()),
    }[variant]()
    runs = tmp_path / "runs"
    runs.mkdir()
    assert capture(runs, **options) == json.loads(FIXTURE.read_text())


def test_golden_covers_the_harness_paths():
    expected = json.loads(FIXTURE.read_text())
    bodies = [json.loads(raw) for _, raw in expected["local"] if _ == "/v1/chat/completions"]
    systems = {b["messages"][0]["content"][:40] for b in bodies}
    assert len(systems) == 2  # main loop and the explore subagent
    joined = json.dumps(expected)
    for marker in ("Stop thinking; take the next action.", "Run the tests and address failures",
                   "Invalid JSON arguments", "No tool named bash",
                   "Compress conversation history", "[Earlier activity]", "reasoning_effort", "cache_prompt",
                   "max_price"):
        assert marker in joined, marker
