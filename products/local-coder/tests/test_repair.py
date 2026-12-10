import pytest

from coder.repair import bare_call, native_format, parse_response


@pytest.mark.parametrize(
    "text",
    [
        '<call>{"name":"todo","arguments":{"items":["</call>"]}}</call>',
        '{"name":"todo","arguments":{"items":["</call>"]}}<tool_call></tool_call>',
        '<tool_call>{"name":"todo","arguments":{"items":["</call>"]}}</tool_c',
    ],
)
def test_complete_json_is_recoverable(text):
    parsed = parse_response(text)
    assert parsed.error is None and parsed.tool_call.args == {"items": ["</call>"]}


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>{",
        "<tool_call>{}</tool_call>",
        '<call>{"name":"run","arguments":7}</call>',
        '<call>{"name":"run"}</call><call>{"name":"run"}</call>',
    ],
)
def test_damaged_leaks_never_return_a_call(text):
    parsed = parse_response(text)
    assert parsed.error and parsed.tool_call is None


def test_bare_objects_and_unknown_native_tokens():
    assert bare_call('{"name":"x","arguments":{}}', ["run"])[0] is None
    assert bare_call('Example {"name":"run","arguments":{}} in prose.', ["run"])[0] is None
    assert bare_call('{"name":[],"arguments":{}}', ["run"])[0] is None
    assert native_format("<|open|>call tool=run")
