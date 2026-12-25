"""Per-model adapter: sampling, effort, context size, token counting and tool-call format.

The harness (HarnessConfig) is shared across models and may be searched. A profile holds what is fixed per
model and is never searched. `inkling-2-mini` is exactly the behavior before profiles existed.
`generic-openai` works with any OpenAI-compatible server, such as vLLM, without llama.cpp endpoints.

Fields:
- sampling: extra body fields, sent in this order (e.g. temperature, top_p).
- effort: "reasoning_effort" (a top-level body field), "chat_template_kwargs:<key>" (vLLM chat template
  argument) or "none". OpenRouter always gets reasoning={"effort": ...} unless this is "none".
- context: "llamacpp" (GET /props) or "fixed:<n>".
- tokens: "llamacpp" (/apply-template then /tokenize) or "approx" (UTF-8 bytes of the wire JSON, an upper
  bound for most tokenizers).
- tool_format: "native" (OpenAI tools field) or a text tag, "<tool_call>" or "<call>". With a tag, the
  client describes the tools in the system message, writes past calls as tagged text and sends tool
  results as user messages. The loop's text-call repair reads the replies.
- stop: extra stop strings. cache_prompt and parallel_tool_calls: body flags.
"""

import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .repair import TAGS

INKLING_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
# Body fields the client sets itself. A profile's sampling table cannot override them.
RESERVED = {
    "model", "messages", "stream", "max_tokens", "stream_options", "stop", "tools", "parallel_tool_calls",
    "reasoning", "provider", "reasoning_effort", "chat_template_kwargs", "cache_prompt",
}


@dataclass(frozen=True)
class ModelProfile:
    name: str
    model: str | None = None  # served model name; None means the caller must give one
    sampling: dict = field(default_factory=dict)
    effort: str = "reasoning_effort"
    context: str = "llamacpp"
    tokens: str = "llamacpp"
    tool_format: str = "native"
    stop: tuple = ()
    cache_prompt: bool = False
    parallel_tool_calls: bool = True
    max_output_tokens: int = 8192
    stub: bool = False  # formats not yet checked against the real model
    notes: str = ""

    def __post_init__(self):
        object.__setattr__(self, "stop", tuple(self.stop))
        if not self.name or not isinstance(self.name, str):
            raise ValueError("A model profile needs a name.")
        if not isinstance(self.sampling, dict) or set(self.sampling) & RESERVED:
            raise ValueError(f"sampling must be a table of body fields other than {', '.join(sorted(RESERVED))}.")
        if self.effort != "none" and self.effort != "reasoning_effort" and not (
            self.effort.startswith("chat_template_kwargs:") and self.effort.partition(":")[2]
        ):
            raise ValueError("effort must be reasoning_effort, chat_template_kwargs:<key> or none.")
        if self.context != "llamacpp" and self.fixed_context is None:
            raise ValueError("context must be llamacpp or fixed:<positive n>.")
        if self.tokens not in {"llamacpp", "approx"}:
            raise ValueError("tokens must be llamacpp or approx.")
        if self.tool_format != "native" and self.tool_format not in TAGS:
            raise ValueError(f"tool_format must be native or one of {', '.join(TAGS)}.")
        if not isinstance(self.max_output_tokens, int) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer.")

    @property
    def fixed_context(self):
        kind, _, n = self.context.partition(":")
        if kind == "fixed" and n.isdigit() and int(n) > 0:
            return int(n)
        return None

    def effort_fields(self, effort):
        """Body fields that carry the effort for a non-OpenRouter server, in wire order."""
        if self.effort == "reasoning_effort":
            return {"reasoning_effort": effort}
        if self.effort.startswith("chat_template_kwargs:"):
            return {"chat_template_kwargs": {self.effort.partition(":")[2]: effort}}
        return {}

    def wire(self, messages, tools):
        """(messages, tools) as this model's server should receive them. Native passes them through."""
        if self.tool_format == "native":
            return messages, tools
        return text_protocol(messages, tools, self.tool_format), []

    def to_dict(self):
        data = asdict(self)
        data["stop"] = list(self.stop)
        return data

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown model profile keys: {', '.join(sorted(unknown))}.")
        return cls(**data)

    @classmethod
    def load(cls, path):
        path = Path(path)
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode()) if path.suffix.lower() == ".toml" else json.loads(raw)
        return cls.from_dict(data)


def text_protocol(messages, tools, tag):
    """Native-shaped history as plain chat for a model that writes tool calls as tagged text."""
    close = "</" + tag[1:]
    out = []
    for i, m in enumerate(messages):
        if i == 0 and m["role"] == "system" and tools:
            listing = json.dumps([t["function"] for t in tools], ensure_ascii=False)
            m = {
                **m,
                "content": m["content"]
                + f"\n\nTo call a tool, reply with {tag}{{\"name\": \"<tool>\", \"arguments\": {{...}}}}{close}. "
                "Send one call per reply; its result comes back in the next message. Tools (JSON Schema):\n"
                + listing,
            }
        elif m["role"] == "assistant" and m.get("tool_calls"):
            parts = [m["content"]] if m.get("content") else []
            for call in m["tool_calls"]:
                fn = call["function"]
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                parts.append(tag + json.dumps({"name": fn["name"], "arguments": args}, ensure_ascii=False) + close)
            m = {k: v for k, v in m.items() if k != "tool_calls"} | {"content": "\n".join(parts)}
        elif m["role"] == "tool":
            m = {"role": "user", "content": m["content"]}
        out.append(m)
    return out


_GENERIC = dict(effort="none", context="fixed:32768", tokens="approx", cache_prompt=False)


def _stub(name, notes):
    return ModelProfile(name, stub=True, notes=notes, **_GENERIC)


PROFILES = {
    "inkling-2-mini": ModelProfile(
        "inkling-2-mini",
        model="thinkingmachines/inkling-2-mini",
        sampling=dict(INKLING_SAMPLING),
        effort="reasoning_effort",
        context="llamacpp",
        tokens="llamacpp",
        tool_format="native",
        cache_prompt=True,
        notes="llama.cpp llama-server with the Inkling chat template. Exactly the pre-profile behavior.",
    ),
    "generic-openai": ModelProfile(
        "generic-openai",
        notes="Any OpenAI-compatible server (vLLM). Server-side sampling defaults, no effort field, a fixed "
        "32k context and approximate token counts. Pass --model with the served model name.",
        **_GENERIC,
    ),
    # Checked on FarmShare with llama.cpp b13559 (--jinja), profile check job 2194885, 2026-12-24: every model
    # below returned a parsed native tool call on the first turn and a plain answer after the tool result.
    # Sampling rule: the publisher's values (model card or generation_config.json), else the values in the GGUF
    # metadata; any field not given takes the neutral value (top_p 1.0, top_k off, min_p 0).
    "muse-glimmer-1.5": ModelProfile(
        "muse-glimmer-1.5",
        sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0},
        effort="reasoning_effort",
        context="llamacpp",
        tokens="llamacpp",
        tool_format="native",
        cache_prompt=True,
        notes="Q8_0 GGUF. Sampling from the GGUF metadata. The template reads reasoning_effort (low cut the "
        "reasoning from 145 to 10 characters in the check).",
    ),
    "nemotron-cascade-3": ModelProfile(
        "nemotron-cascade-3",
        sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0},
        effort="none",
        context="llamacpp",
        tokens="llamacpp",
        tool_format="native",
        cache_prompt=True,
        notes="Q8_0 GGUF of nvidia/Nemotron-Labs-Cascade-3-30B-A3B. Sampling from the model card (its SWE "
        "evaluations use temperature 1.0, top_p 0.95). Thinking is the template default and stays on.",
    ),
    "gemma-4-31b": ModelProfile(
        "gemma-4-31b",
        sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0},
        effort="none",
        context="llamacpp",
        tokens="llamacpp",
        tool_format="native",
        cache_prompt=True,
        notes="Q8_0 GGUF. Sampling from the GGUF metadata. Thinking is the template default and stays on; "
        "reasoning_effort has no effect.",
    ),
    "devstral-small-2": ModelProfile(
        "devstral-small-2",
        sampling={"temperature": 0.15, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
        effort="none",
        context="llamacpp",
        tokens="llamacpp",
        tool_format="native",
        cache_prompt=True,
        notes="Q8_0 GGUF of mistralai/Devstral-Small-2-24B-Instruct-2512. Temperature 0.15 from the model card "
        "and generation_config.json. No thinking mode.",
    ),
}
DEFAULT_PROFILE = "inkling-2-mini"


def get_profile(profile=None):
    """A ModelProfile from None (the default), a built-in name, a profile object or dict, or a TOML/JSON file."""
    if profile is None:
        return PROFILES[DEFAULT_PROFILE]
    if isinstance(profile, ModelProfile):
        return profile
    if isinstance(profile, dict):
        return ModelProfile.from_dict(profile)
    if profile in PROFILES:
        return PROFILES[profile]
    path = Path(profile)
    if path.suffix.lower() in {".toml", ".json"} and path.is_file():
        loaded = ModelProfile.load(path)
        if loaded.name in PROFILES:
            raise ValueError(f"Profile file {path} reuses the built-in name {loaded.name!r}. Rename it.")
        return loaded
    raise ValueError(f"Unknown model profile {profile!r}. Built-in: {', '.join(PROFILES)}; or a .toml/.json file.")


def with_portable_counting(profile, n_ctx):
    """The same profile with a fixed context and approximate token counts (bench --counting portable)."""
    return replace(profile, context=f"fixed:{n_ctx}", tokens="approx")
