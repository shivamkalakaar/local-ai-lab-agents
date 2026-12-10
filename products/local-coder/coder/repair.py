"""Recover a tool call leaked into assistant text (adapted from CS329Z HW1)."""

from __future__ import annotations

import json
import re

from dataclasses import dataclass


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class ParsedResponse:
    text: str
    tool_call: ToolCall | None = None
    error: str | None = None


# Some open models (e.g. Nemotron via its providers) treat <tool_call> as a
# special token and drop it, so <call>...</call> is accepted too.
TAGS = {"<tool_call>": "</tool_call>", "<call>": "</call>"}


def _find_open(reply: str, pos: int = 0):
    """Earliest opening tag at or after pos: (index, open, close) or None."""
    best = None
    for o, c in TAGS.items():
        i = reply.find(o, pos)
        if i != -1 and (best is None or i < best[0]):
            best = (i, o, c)
    return best


_DECODER = json.JSONDecoder(strict=False)  # tolerate raw newlines/tabs inside strings
_FENCE_BEFORE = re.compile(r"```[a-zA-Z]*\s*$")
_FENCE_AFTER = re.compile(r"^\s*```")
_NAME_KEYS = ("name", "tool", "tool_name", "function")
_ARG_KEYS = ("arguments", "args", "parameters", "input")


def _snippet(s: str, pos: int, width: int = 12) -> str:
    return s[max(0, pos - width) : pos + width].replace("\n", "\\n")


def _call_from_obj(obj) -> tuple[ToolCall | None, str | None]:
    if not isinstance(obj, dict):
        return None, f'The call must be a JSON object with "name" and "arguments", got {type(obj).__name__}.'
    name = next((obj[k] for k in _NAME_KEYS if isinstance(obj.get(k), str)), None)
    if not name:
        return None, 'The call has no "name" string.'
    args = next((obj[k] for k in _ARG_KEYS if k in obj), {})
    if isinstance(args, str):  # some models send the arguments as a JSON string
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            return None, f'"arguments" for {name!r} is a string that is not valid JSON.'
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, f'"arguments" for {name!r} must be a JSON object.'
    return ToolCall(name=name, args=args), None


def _trailing_call(before: str) -> tuple[ToolCall | None, int]:
    """A complete {"name", "arguments"} object that ends the text, if any."""
    end_text = before.rstrip()
    for m in re.finditer(r"\{", end_text):
        try:
            obj, end = _DECODER.raw_decode(end_text, m.start())
        except ValueError:
            continue
        if end == len(end_text) and isinstance(obj, dict) and any(k in obj for k in _ARG_KEYS):
            call, problem = _call_from_obj(obj)
            if call is not None and not problem:
                return call, m.start()
    return None, -1


def bare_call(reply: str, tool_names) -> tuple[ToolCall | None, int]:
    """A complete {"name": <a real tool>, "arguments": {...}} object written
    without any tag (some models drop the tags). Returns (call, start index) of
    the LAST such object, or (None, -1). Only names of registered tools count,
    so ordinary JSON in an answer is never mistaken for a call."""
    names = set(tool_names)
    found = (None, -1)
    for m in re.finditer(r"\{", reply):
        try:
            obj, end = _DECODER.raw_decode(reply, m.start())
        except (ValueError, RecursionError):
            continue
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("name"), str)
            and obj["name"] in names
            and any(k in obj for k in _ARG_KEYS)
        ):
            if reply[end:].strip() not in ("", "```"):
                continue
            call, problem = _call_from_obj(obj)
            if call is not None and not problem:
                found = (call, m.start())
    return found


_NATIVE = re.compile(r"<\|[a-z_]+\|>|<\|(?:im_start|tool_call|call|open)\b", re.I)


def native_format(reply: str) -> bool:
    """True if the reply uses a model's own special-token call format (e.g.
    '<|open|>call tool=...'), which our parser does not read."""
    return bool(_NATIVE.search(reply)) and bool(re.search(r"tool|call|argument", reply, re.I))


def parse_response(text: str) -> ParsedResponse:
    try:
        return _parse(text if isinstance(text, str) else "")
    except Exception as exc:  # belt and braces: the parser never raises
        return ParsedResponse(
            text="", tool_call=None, error=f"Could not read the reply: {type(exc).__name__}: {exc}"
        )


def _parse(reply: str) -> ParsedResponse:
    found = _find_open(reply)
    if found is None:
        return ParsedResponse(text=reply.strip())
    start, open_tag, close_tag = found

    before = reply[:start]
    body_start = start + len(open_tag)
    i = body_start
    while i < len(reply) and reply[i].isspace():
        i += 1
    if i >= len(reply) or reply[i:].strip() == close_tag:
        # Some models write the JSON first and the tag after it. Accept that only
        # when nothing but an (empty) tag follows a complete call object.
        call, call_start = _trailing_call(before)
        if call is not None and _find_open(before) is None:
            return ParsedResponse(text=before[:call_start].strip(), tool_call=call)
        return ParsedResponse(
            text=before.strip(),
            error="Your reply was cut off right after <tool_call>. "
            "Re-send the whole call, and keep the reply shorter.",
        )
    try:
        obj, end = _DECODER.raw_decode(reply, i)
    except json.JSONDecodeError as exc:
        if close_tag not in reply[i:]:
            msg = (
                "Your reply was cut off inside the tool call, so it was not run. "
                "Re-send the complete call, and keep the reply shorter."
            )
        else:
            msg = (
                f"The JSON in your tool call is invalid ({exc.msg}) near: '{_snippet(reply, exc.pos)}'. "
                'Check quotes (escape " inside strings as \\") and braces.'
            )
        return ParsedResponse(text=before.strip(), error=msg)

    call, problem = _call_from_obj(obj)
    if problem:
        return ParsedResponse(text=before.strip(), error=problem)

    rest = reply[end:]
    stripped = rest.lstrip()
    if stripped.startswith(close_tag):
        rest = stripped[len(close_tag) :]
    elif close_tag.startswith(stripped):  # only the closing tag was cut: the call is complete
        rest = ""
    if _find_open(rest) is not None:
        return ParsedResponse(
            text=before.strip(),
            error="Your reply has more than one tool call. "
            "Send exactly ONE call per reply; you will see its result before the next.",
        )

    if _FENCE_BEFORE.search(before) and _FENCE_AFTER.match(rest):  # tolerate ``` around the call
        before = _FENCE_BEFORE.sub("", before)
        rest = _FENCE_AFTER.sub("", rest, count=1)
    text = (before.strip() + ("\n" + rest.strip() if rest.strip() else "")).strip()
    return ParsedResponse(text=text, tool_call=call)
