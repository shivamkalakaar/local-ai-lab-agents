"""ModelProfile: selection, request bodies per profile, portable context and counting, text tool calls."""

import json
import threading

import httpx
import pytest

from coder.harness_config import HarnessConfig
from coder.llm import Client
from coder.loop import Session
from coder.model_profile import PROFILES, ModelProfile, get_profile, text_protocol, with_portable_counting
from test_golden import Endpoint, calls, text, tool


def client_for(endpoint, **options):
    return Client(transport=httpx.MockTransport(endpoint.handle), retry_delay=0, **options)


def invoke(client, tools=(), messages=None):
    return client.complete(messages or [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}],
                           list(tools), effort="high", max_tokens=100, emit=lambda e: None,
                           stop=threading.Event(), on_attempt=lambda: None)


SCHEMA = {"type": "function", "function": {"name": "list_dir", "description": "List a directory.",
                                           "parameters": {"type": "object", "properties": {}}}}


def test_profile_selection(tmp_path):
    assert get_profile(None) is PROFILES["inkling-2-mini"] is get_profile("inkling-2-mini")
    assert {"inkling-2-mini", "generic-openai", "muse-glimmer-1.5", "nemotron-cascade-3", "gemma-4-31b",
            "devstral-small-2"} <= set(PROFILES)
    assert [n for n, p in PROFILES.items() if p.stub] == []
    assert all(PROFILES[n].tool_format == "native" and PROFILES[n].context == "llamacpp" for n in
               ("muse-glimmer-1.5", "nemotron-cascade-3", "gemma-4-31b", "devstral-small-2"))
    path = tmp_path / "mine.toml"
    path.write_text('name = "mine"\nmodel = "org/m"\neffort = "none"\ncontext = "fixed:4096"\n'
                    'tokens = "approx"\ntool_format = "<call>"\nstop = ["</call>"]\n[sampling]\ntemperature = 0.2\n')
    mine = get_profile(str(path))
    assert mine.tool_format == "<call>" and mine.fixed_context == 4096 and mine.stop == ("</call>",)
    assert get_profile(mine.to_dict()) == mine
    path.write_text('name = "generic-openai"\n')
    with pytest.raises(ValueError, match="reuses the built-in name"):
        get_profile(str(path))
    with pytest.raises(ValueError, match="Unknown model profile"):
        get_profile("gpt-9")


@pytest.mark.parametrize("fields, message", [
    (dict(effort="thinking"), "effort"), (dict(context="fixed:0"), "context"), (dict(tokens="tiktoken"), "tokens"),
    (dict(tool_format="<tool>"), "tool_format"), (dict(sampling={"model": "x"}), "sampling"),
])
def test_invalid_profiles(fields, message):
    with pytest.raises(ValueError, match=message):
        ModelProfile("bad", **fields)


def test_generic_openai_uses_no_llamacpp_endpoint():
    endpoint = Endpoint([text("Hi.")])
    with pytest.raises(ValueError, match="--model"):
        client_for(endpoint, profile="generic-openai")
    client = client_for(endpoint, profile="generic-openai", model="org/served")
    assert client.n_ctx == 32768
    assert client.count([{"role": "user", "content": "x"}], [], "high") > 0
    invoke(client, [SCHEMA])
    assert [path for path, _ in endpoint.log] == ["/v1/chat/completions"]
    body = json.loads(endpoint.log[0][1])
    assert list(body) == ["model", "messages", "stream", "max_tokens", "stream_options", "tools",
                          "parallel_tool_calls"]
    assert body["model"] == "org/served"


def test_effort_styles_stop_strings_and_output_cap():
    endpoint = Endpoint([text("a"), text("b")])
    profile = ModelProfile("vllm-thinking", model="m", effort="chat_template_kwargs:reasoning_effort",
                           context="fixed:8192", tokens="approx", stop=("<|end|>",), sampling={"temperature": 0.6},
                           max_output_tokens=50)
    client = client_for(endpoint, profile=profile)
    with pytest.raises(ValueError, match="between 1 and 50"):
        invoke(client)
    client.complete([{"role": "user", "content": "x"}], [], effort="low", max_tokens=50, emit=lambda e: None,
                    stop=threading.Event(), on_attempt=lambda: None)
    body = json.loads(endpoint.log[0][1])
    assert body["temperature"] == 0.6 and body["stop"] == ["<|end|>"]
    assert body["chat_template_kwargs"] == {"reasoning_effort": "low"} and "reasoning_effort" not in body
    hosted = client_for(Endpoint([]), profile=PROFILES["generic-openai"], model="m",
                        base_url="https://openrouter.ai/api/v1", api_key="k", provider="P", dollar_cap=1)
    assert hosted.n_ctx == 65536  # OpenRouter keeps its own context rule


def test_portable_counting_matches_the_old_bench_patch():
    portable = with_portable_counting(PROFILES["inkling-2-mini"], 65536)
    endpoint = Endpoint([])
    client = client_for(endpoint, profile=portable)
    messages = [{"role": "user", "content": "héllo"}]
    from coder.llm import wire_size
    assert client.count(messages, [SCHEMA], "high") == wire_size([messages, [SCHEMA]]) + 16
    assert client.n_ctx == 65536 and endpoint.log == []
    assert portable.sampling == PROFILES["inkling-2-mini"].sampling and portable.cache_prompt


def test_text_protocol_shapes_history():
    history = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Do it"},
        {"role": "assistant", "content": "Looking.", "tool_calls": [tool("a", "list_dir", {})]},
        {"role": "tool", "tool_call_id": "a", "content": "<tool_result status=\"ok\">\nx.py\n</tool_result>"},
    ]
    out = text_protocol(history, [SCHEMA], "<call>")
    assert out[0]["content"].startswith("S\n\nTo call a tool, reply with <call>") and '"list_dir"' in out[0]["content"]
    assert out[2] == {"role": "assistant", "content": 'Looking.\n<call>{"name": "list_dir", "arguments": {}}</call>'}
    assert out[3] == {"role": "user", "content": history[3]["content"]}
    assert history[2]["tool_calls"] and text_protocol(history, [], "<call>")[0] == history[0]


def test_session_with_a_text_tag_profile(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n")
    endpoint = Endpoint([text('<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>'),
                         text("Read it.")])
    profile = ModelProfile("tagged", model="m", effort="none", context="fixed:32768", tokens="approx",
                           tool_format="<tool_call>")
    client = client_for(endpoint, profile=profile)
    events = []
    result = Session(client, root, tmp_path / "state", emit=events.append).send("Read a.py")
    assert result.status == "done" and any(e["type"] == "repaired" for e in events)
    second = json.loads(endpoint.log[-1][1])
    assert "tools" not in second and "To call a tool" in second["messages"][0]["content"]
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "user"] and "x = 1" in second["messages"][-1]["content"]
    with pytest.raises(ValueError, match="repair_tagged_calls"):
        Session(client, root, tmp_path / "state",
                harness=HarnessConfig.from_dict({"loop": {"repair_tagged_calls": False}}))


def test_native_calls_with_generic_profile_end_to_end(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    endpoint = Endpoint([calls(tool("c1", "list_dir", {})), text("Listed.")])
    client = client_for(endpoint, profile="generic-openai", model="m")
    assert Session(client, root, tmp_path / "state").send("List.").status == "done"
    bodies = [json.loads(raw) for _, raw in endpoint.log]
    assert all("reasoning_effort" not in b and "cache_prompt" not in b and "top_k" not in b for b in bodies)
    assert bodies[1]["messages"][-1]["role"] == "tool"
