import asyncio
import json
import threading
from pathlib import Path

import httpx
import pytest

from coder.llm import BudgetExceeded, Client, StreamError

FIXTURES = Path(__file__).parent / "fixtures"


class Chunks(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        for i in range(0, len(self.data), 13):
            yield self.data[i : i + 13]


class Endpoint:
    def __init__(self, responses, hosted=False, **kwargs):
        self.responses = iter(responses)
        self.requests, self.events = [], []
        self.attempts = 0
        options = (
            dict(
                base_url="https://openrouter.ai/api/v1", api_key="test-only", provider="Fixture", dollar_cap=1
            )
            if hosted
            else {}
        )
        self.client = Client(transport=httpx.MockTransport(self.handle), retry_delay=0, **(options | kwargs))

    def handle(self, request):
        self.requests.append(request)
        status, body = next(self.responses)
        return httpx.Response(status, stream=Chunks(body))

    def invoke(self, messages=None, stop=None):
        def count():
            self.attempts += 1

        return self.client.complete(
            messages or [{"role": "user", "content": "Inspect."}],
            [],
            effort="high",
            max_tokens=8192,
            stop=stop or threading.Event(),
            emit=self.events.append,
            on_attempt=count,
        )


def test_interleaved_native_calls_and_replayed_reasoning():
    fixture = (FIXTURES / "llama-tools.sse").read_bytes()
    api = Endpoint([(200, fixture), (200, fixture)])
    reply = api.invoke()
    assert reply.finish == "tool_calls"
    assert reply.message["reasoning_content"] == "Read both files."
    assert [
        (c["id"], c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in reply.message["tool_calls"]
    ] == [("first", "read_file", {"path": "main.py"}), ("second", "list_dir", {})]
    assert reply.timings == {"cache_n": 120, "prompt_n": 90}
    assert reply.usage["prompt_tokens"] == 210
    api.invoke([reply.message])
    assert json.loads(api.requests[-1].content)["messages"][0] == reply.message


def test_hosted_stream_cost_pin_reasoning_and_length():
    data = (FIXTURES / "router-length.sse").read_bytes()
    api = Endpoint([(429, b""), (200, data)], hosted=True)
    reply = api.invoke()
    assert api.attempts == 2 and reply.finish == "length"
    assert reply.message["reasoning_details"] == [
        {"type": "reasoning.text", "index": 0, "id": "r1", "text": "First step", "signature": "sig"}
    ]
    assert reply.provider == "Fixture" and reply.message["reasoning"] == "First step"
    body = json.loads(api.requests[0].content)
    assert body["reasoning"] == {"effort": "high"}
    assert body["provider"]["order"] == ["Fixture"]
    assert body["provider"]["allow_fallbacks"] is False and body["provider"]["require_parameters"] is True
    assert body["max_tokens"] == 8192 and api.client.n_ctx == 65536
    assert float(api.client.spent) == reply.usage["cost"] and api.client.reserved == 0


def test_cap_stops_before_dispatch_and_break_does_not_replay():
    api = Endpoint([], hosted=True, dollar_cap=0)
    with pytest.raises(BudgetExceeded):
        api.invoke()
    assert api.requests == [] and api.attempts == 0
    api = Endpoint([(200, b'data: {"choices":[{"delta":{"content":"cut"}}]}\n\n')], hosted=True)
    with pytest.raises(StreamError):
        api.invoke()
    assert api.attempts == 1 and api.client.spent > 0 and api.client.reserved == 0


def test_server_props_template_and_tokenizer():
    endpoints = []

    def serve(request):
        path = request.url.path
        endpoints.append(path)
        if path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 32768}})
        body = json.loads(request.content)
        if path == "/apply-template":
            assert body["tools"] and body["reasoning_effort"] == "low"
            return httpx.Response(200, json={"prompt": "rendered"})
        assert body["parse_special"] and body["content"] == "rendered"
        return httpx.Response(200, json={"tokens": [1, 2, 3]})

    client = Client(transport=httpx.MockTransport(serve))
    assert client.n_ctx == client.n_ctx == 32768
    assert client.count([], [{"type": "function"}], "low") == 3
    assert endpoints == ["/props", "/apply-template", "/tokenize"]


def test_stop_cancels_a_quiet_stream():
    stop = threading.Event()

    class Waiting(httpx.AsyncByteStream):
        async def __aiter__(self):
            stop.set()
            await asyncio.sleep(5)
            yield b""

    api = Endpoint([])
    api.client.transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=Waiting()))
    with pytest.raises(InterruptedError):
        api.invoke(stop=stop)


def test_session_replays_provider_stream_into_next_request(tmp_path):
    from coder.loop import Session

    root = tmp_path / "work"
    root.mkdir()
    (root / "main.py").write_text("print(2)")
    calls = []

    def serve(request):
        path = request.url.path
        if path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 32768}})
        body = json.loads(request.content)
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": json.dumps(body["messages"])})
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * 500})
        calls.append(body)
        if len(calls) == 1:
            wire = (FIXTURES / "llama-tools.sse").read_bytes()
        else:
            wire = b'data: {"choices":[{"delta":{"content":"Inspected."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, stream=Chunks(wire))

    client = Client(transport=httpx.MockTransport(serve))
    session = Session(client, root, tmp_path / "state")
    result = session.send("Read the project.")
    assert result.calls == 2 and result.status == "done" and result.text == "Inspected."
    assistant, read, listing = calls[-1]["messages"][-3:]
    assert assistant["reasoning_content"] == "Read both files."
    assert [read["tool_call_id"], listing["tool_call_id"]] == ["first", "second"]
    assert "print(2)" in read["content"] and "main.py" in listing["content"]
