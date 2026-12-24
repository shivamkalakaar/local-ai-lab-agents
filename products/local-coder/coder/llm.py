"""Streaming client for llama-server, other OpenAI-compatible servers and a pinned OpenRouter provider.

Model specifics (sampling, effort, context size, token counting, tool-call format) come from a ModelProfile.
The default profile, inkling-2-mini, sends exactly the requests this client sent before profiles existed.
"""

import asyncio
import json
import math
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from decimal import Decimal

import httpx

from .model_profile import get_profile


class BudgetExceeded(RuntimeError):
    pass


class StreamError(RuntimeError):
    pass


@dataclass
class Reply:
    message: dict
    finish: str
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    provider: str | None = None


def wire_size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


class Stream:
    def __init__(self, emit):
        self.emit = emit
        self.message = {"role": "assistant", "content": ""}
        self.calls, self.details = {}, {}
        self.usage, self.timings = {}, {}
        self.finish = self.provider = None

    def feed(self, payload):
        if payload.get("error"):
            raise StreamError("Model provider reported a streaming error.")
        self.usage.update(payload.get("usage") or {})
        self.timings.update(payload.get("timings") or {})
        self.provider = payload.get("provider") or self.provider
        for choice in payload.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            for key in ("content", "reasoning_content", "reasoning"):
                if piece := delta.get(key):
                    self.message[key] = self.message.get(key, "") + piece
                    self.emit({"type": "text" if key == "content" else "thinking", "text": piece})
            for part in delta.get("reasoning_details") or []:
                index = part.get("index", 0)
                detail = self.details.setdefault(index, {})
                for k, v in part.items():
                    if v is None:
                        detail.setdefault(k, None)
                    elif k in {"text", "summary", "data", "signature"}:
                        detail[k] = (detail.get(k) or "") + v
                    else:
                        detail[k] = v
                if not (delta.get("reasoning") or delta.get("reasoning_content")):
                    if piece := part.get("text") or part.get("summary"):
                        self.emit({"type": "thinking", "text": piece})
            for part in delta.get("tool_calls") or []:
                i = part.get("index", 0)
                call = self.calls.setdefault(
                    i, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                call["id"] += part.get("id") or ""
                for key in ("name", "arguments"):
                    call["function"][key] += (part.get("function") or {}).get(key) or ""

    def result(self):
        if not self.finish:
            raise StreamError("Stream ended before a finish reason. No tools ran.")
        if self.details:
            self.message["reasoning_details"] = [self.details[i] for i in sorted(self.details)]
        if self.calls:
            self.message["tool_calls"] = [self.calls[i] for i in sorted(self.calls)]
        return Reply(self.message, self.finish, self.usage, self.timings, self.provider)


async def sse_data(lines):
    data = []
    async for line in lines:
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


class Client:
    def __init__(
        self,
        base_url="http://127.0.0.1:8080/v1",
        model=None,
        *,
        profile=None,
        provider=None,
        api_key=None,
        dollar_cap=None,
        input_price=0.06,
        output_price=0.24,
        transport=None,
        retry_delay=1,
    ):
        self.profile = get_profile(profile)
        model = model or self.profile.model
        if not model:
            raise ValueError(f"Profile {self.profile.name} needs a served model name (--model).")
        self.url, self.model = base_url.rstrip("/"), model
        self.hosted = httpx.URL(self.url).host == "openrouter.ai"
        if self.hosted and (
            not self.url.startswith("https://") or not provider or not api_key or dollar_cap is None
        ):
            raise ValueError("OpenRouter requires HTTPS, a provider, an API key and a dollar cap.")
        if any(
            not math.isfinite(float(v)) or float(v) < 0 for v in (input_price, output_price, dollar_cap or 0)
        ):
            raise ValueError("Prices and caps must be finite and nonnegative.")
        self.prices = tuple(Decimal(str(v)) for v in (input_price, output_price))
        self.cap = Decimal(str(dollar_cap or 0))
        self.spent = self.reserved = Decimal(0)
        self.lock = threading.Lock()
        self.headers = {"Authorization": f"Bearer {api_key}"} if self.hosted else {}
        self.provider, self.transport, self.retry_delay = provider, transport, retry_delay
        self._context = 65536 if self.hosted else self.profile.fixed_context
        self.server = self.url.removesuffix("/v1")

    @property
    def n_ctx(self):
        if self._context is None:
            with httpx.Client(transport=self.transport, trust_env=False) as client:
                props = client.get(self.server + "/props").raise_for_status().json()
                n = props["default_generation_settings"]["n_ctx"]
                if not isinstance(n, int) or n < 1:
                    raise ValueError("Invalid runtime n_ctx from llama-server /props.")
                self._context = n
        return self._context

    def count(self, messages, tools, effort):
        messages, tools = self.profile.wire(messages, tools)
        if self.hosted or self.profile.tokens == "approx":
            # UTF-8 bytes are a conservative bound for new text before provider usage arrives.
            return wire_size([messages, tools]) + 16 * len(messages)
        with httpx.Client(transport=self.transport, trust_env=False, timeout=30) as client:
            request = {"messages": messages, "tools": tools, **self.profile.effort_fields(effort)}
            prompt = (
                client.post(self.server + "/apply-template", json=request).raise_for_status().json()["prompt"]
            )
            tokens = (
                client.post(self.server + "/tokenize", json={"content": prompt, "parse_special": True})
                .raise_for_status()
                .json()["tokens"]
            )
            return len(tokens)

    def complete(self, messages, tools, *, effort, max_tokens, emit, stop, on_attempt):
        profile = self.profile
        if not 0 < max_tokens <= profile.max_output_tokens:
            raise ValueError(f"max_tokens must be between 1 and {profile.max_output_tokens}.")
        messages, tools = profile.wire(messages, tools)
        body = dict(
            model=self.model,
            messages=messages,
            stream=True,
            max_tokens=max_tokens,
            **profile.sampling,
            stream_options={"include_usage": True},
        )
        if profile.stop:
            body["stop"] = list(profile.stop)
        if tools:
            body["tools"] = tools
            if profile.parallel_tool_calls:
                body["parallel_tool_calls"] = True
        if self.hosted:
            if profile.effort != "none":
                body["reasoning"] = {"effort": effort}
            body.update(
                provider={
                    "order": [self.provider],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                    "max_price": {
                        "prompt": float(self.prices[0]),
                        "completion": float(self.prices[1]),
                        "request": 0,
                    },
                },
            )
        else:
            body.update(profile.effort_fields(effort))
            if profile.cache_prompt:
                body["cache_prompt"] = True
        return asyncio.run(self._cancellable(body, emit, stop, on_attempt))

    async def _cancellable(self, body, emit, stop, on_attempt):
        if stop.is_set():
            raise InterruptedError("Stopped.")
        task = asyncio.create_task(self._request(body, emit, on_attempt))
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.1)
                if stop.is_set():
                    raise InterruptedError("Stopped.")
            return await task
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    async def _request(self, body, emit, on_attempt):
        # Direct callers can supply large prompts. Reserve for the serialized bytes
        # plus template overhead when that bound exceeds the session's 64K budget.
        prompt_bound = max(
            self.n_ctx if self.hosted else 0,
            wire_size([body["messages"], body.get("tools", [])]) + 32 * len(body["messages"]) + 512,
        )
        reserve = (
            (prompt_bound * self.prices[0] + body["max_tokens"] * self.prices[1]) / 1_000_000
            if self.hosted
            else Decimal(0)
        )
        async with httpx.AsyncClient(transport=self.transport, trust_env=False, timeout=180) as client:
            for attempt in range(5):
                with self.lock:
                    if self.hosted and self.spent + self.reserved + reserve > self.cap:
                        raise BudgetExceeded("OpenRouter dollar cap reached before dispatch.")
                    on_attempt()
                    self.reserved += reserve
                # Once sent, retain the reservation as a charge if billing details are lost.
                charged = reserve
                try:
                    async with client.stream(
                        "POST", self.url + "/chat/completions", json=body, headers=self.headers
                    ) as response:
                        if response.is_error:
                            charged = Decimal(0)
                            response.raise_for_status()
                        stream = Stream(emit)
                        async for data in sse_data(response.aiter_lines()):
                            if data == "[DONE]":
                                break
                            try:
                                stream.feed(json.loads(data))
                            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                                raise StreamError("Invalid SSE payload. No tools ran.") from exc
                        result = stream.result()
                        if self.hosted and result.usage.get("cost") is not None:
                            price = Decimal(str(result.usage["cost"]))
                            if price.is_finite() and price >= 0:
                                charged = price
                        return result
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    charged = Decimal(0)
                    if attempt == 4:
                        raise
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if attempt == 4 or (status not in (402, 408, 429) and status < 500):
                        raise
                finally:
                    with self.lock:
                        self.reserved -= reserve
                        self.spent += charged
                await asyncio.sleep(min(60, self.retry_delay * 2**attempt))
