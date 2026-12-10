"""Scripted replies and request capture. No endpoint credentials or network."""

import copy
import json

import pytest

from coder.llm import Reply, wire_size
from coder.loop import Session


def final(text="Done.", finish="stop", **fields):
    return Reply({"role": "assistant", "content": text, **fields}, finish)


def call(name, args, id=None):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def batch(*calls):
    return final("", "tool_calls", tool_calls=list(calls))


class Script:
    hosted = False
    n_ctx = 65536

    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def count(self, messages, tools, effort):
        return wire_size([messages, tools])

    def complete(self, messages, tools, *, effort, max_tokens, emit, stop, on_attempt):
        on_attempt()
        self.requests.append((copy.deepcopy(messages), tools, effort))
        return next(self.replies)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    def make(*replies, **options):
        events = []
        session = Session(Script(replies), root, tmp_path / "state", emit=events.append, **options)
        return session, events

    return root, make
