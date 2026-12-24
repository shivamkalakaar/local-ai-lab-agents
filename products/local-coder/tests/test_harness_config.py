"""HarnessConfig: load and dump round trips, validation, each knob's effect, variants and the executor hook."""

import json

import pytest

from conftest import Script, batch, call, final
from coder.context import Context
from coder.harness_config import STRATEGY_NAMES, TOOL_DESCRIPTIONS, HarnessConfig
from coder.loop import Session
from coder.tools import variants
from coder.tools.shell import EXECUTORS, register_executor


def session(tmp_path, *replies, **options):
    root = tmp_path / "work"
    root.mkdir(parents=True, exist_ok=True)
    events = []
    s = Session(Script(replies), root, tmp_path / "state", emit=events.append, **options)
    return s, events, root


def schema_names(s):
    return [t.schema()["function"]["name"] for t in s.tools.values()]


# ---- load / dump ------------------------------------------------------------------------------------

@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_default_round_trip(tmp_path, suffix):
    default = HarnessConfig()
    loaded = HarnessConfig.load(default.dump(tmp_path / f"h{suffix}"))
    assert loaded.to_dict() == default.to_dict() and loaded.digest() == default.digest()
    assert list(loaded.tools) == list(TOOL_DESCRIPTIONS)


@pytest.mark.parametrize("suffix", [".toml", ".json"])
def test_variant_round_trip_keeps_every_change(tmp_path, suffix):
    (tmp_path / "system.txt").write_text('You are a careful coder.\n"Quote" \\ back\x7f\ttab')
    data = {
        "name": "v1",
        "prompts": {"system": {"file": "system.txt"}, "reminder": "Data only."},
        "tools": {"grep": {"enabled": False}, "read_file": {"description": "Read lines.",
                                                            "limits": {"default_lines": 50, "max_lines": 200}}},
        "edit": {"strategies": ["exact", "line_trimmed"]},
        "compaction": {"trigger": 0.8, "target": 0.5, "summarize": False},
        "caps": {"batch_size": 2, "max_calls": 90},
        "loop": {"test_nudge": False, "read_tools": ["read_file", "list_dir"]},
        "memory": {"preferences": False},
    }
    (tmp_path / "v.json").write_text(json.dumps(data))
    config = HarnessConfig.load(tmp_path / "v.json")
    assert config.prompts.system.startswith("You are a careful coder.")
    again = HarnessConfig.load(config.dump(tmp_path / f"out{suffix}"))
    assert again.to_dict() == config.to_dict() and again.digest() == config.digest()
    assert again.tools["grep"].enabled is False and again.tools["read_file"].limits["max_lines"] == 200
    assert again.compaction.trigger == 0.8 and again.caps.max_calls == 90


def test_digest_counts_prompt_text_not_its_path(tmp_path):
    (tmp_path / "p.txt").write_text("Same text.")
    by_file = HarnessConfig.from_dict({"prompts": {"system": {"file": "p.txt"}}}, base=tmp_path)
    inline = HarnessConfig.from_dict({"prompts": {"system": "Same text."}})
    assert by_file.digest() == inline.digest() != HarnessConfig().digest()


def test_toml_file_written_by_hand(tmp_path):
    path = tmp_path / "v.toml"
    path.write_text('name = "short"\n[caps]\nbatch_size = 1\n[tools.explore]\nenabled = false\n')
    config = HarnessConfig.load(path)
    assert config.name == "short" and config.caps.batch_size == 1 and not config.tools["explore"].enabled
    assert config.prompts.system == HarnessConfig().prompts.system


@pytest.mark.parametrize("data, message", [
    ({"prompt": {}}, "Unknown harness config keys"),
    ({"caps": {"batchsize": 2}}, "Unknown key caps.batchsize"),
    ({"caps": {"batch_size": 0}}, "positive integer"),
    ({"caps": {"max_calls": 10_000}}, "caps.max_calls"),
    ({"caps": {"batch_size": True}}, "must be int"),
    ({"compaction": {"trigger": 0.4}}, "target <= trigger"),
    ({"edit": {"strategies": ["exact", "nope"]}}, "edit.strategies"),
    ({"edit": {"strategies": []}}, "edit.strategies"),
    ({"tools": {"read_file": {"limits": {"lines": 5}}}}, "Unknown limit"),
    ({"tools": {"read_file": {"limits": {"default_lines": 500}}}}, "cannot exceed max_lines"),
    ({"tools": {"write_file": {"limits": {"x": 1}}}}, "no configurable limits"),
    ({"tools": {"grep": {"on": True}}}, "Unknown keys in tools.grep"),
    ({"loop": {"effort": "max"}}, "loop.effort"),
    ({"loop": {"repeat_limit": 1}}, "repeat_limit"),
    ({"prompts": {"system": {"path": "x"}}}, "text or"),
])
def test_invalid_configs_are_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        HarnessConfig.from_dict(data)


def test_unknown_tool_name_fails_when_the_session_builds_tools(tmp_path):
    config = HarnessConfig.from_dict({"tools": {"grepp": {"enabled": False}}})
    with pytest.raises(ValueError, match="unknown tools: grepp"):
        session(tmp_path, harness=config)


# ---- knobs take effect --------------------------------------------------------------------------------

def test_tool_switches_descriptions_and_limits_reach_the_schema(tmp_path):
    config = HarnessConfig.from_dict({
        "tools": {"grep": {"enabled": False}, "explore": {"enabled": False},
                  "read_file": {"description": "Read lines.", "limits": {"default_lines": 2, "max_lines": 9}},
                  "todo": {"limits": {"max_items": 3}}},
        "prompts": {"system": "Custom system."},
    })
    s, _, root = session(tmp_path, batch(call("read_file", {"path": "a.py"})), final("ok"), harness=config)
    assert "grep" not in schema_names(s) and "explore" not in schema_names(s)
    read = s.tools["read_file"].schema()["function"]
    assert read["description"] == "Read lines." and read["parameters"]["properties"]["limit"]["maximum"] == 9
    assert s.tools["todo"].parameters["properties"]["items"]["maxItems"] == 3
    (root / "a.py").write_text("1\n2\n3\n4\n")
    s.send("Read a.py")
    messages, tools, _ = s.model.requests[-1]
    assert messages[0]["content"] == "Custom system."
    assert "1|1\n2|2\n4 lines total. Continue at start=3." in messages[-1]["content"]


def test_batch_size_repeat_limit_and_malformed_limit(tmp_path):
    config = HarnessConfig.from_dict({"caps": {"batch_size": 1}, "loop": {"malformed_limit": 1}})
    s, events, _ = session(tmp_path, batch(call("list_dir", {}, "a"), call("list_dir", {}, "b")), harness=config)
    result = s.send("List.")
    statuses = [e["status"] for e in events if e["type"] == "tool_result"]
    assert statuses == ["ok", "skipped"] and result.status == "malformed"
    assert result.text == "1 consecutive malformed replies."
    config = HarnessConfig.from_dict({"loop": {"repeat_limit": 2},
                                      "prompts": {"repeated": "Stop repeating."}})
    read = lambda: batch(call("list_dir", {}))
    s, events, _ = session(tmp_path / "r", read(), read(), final("done"), harness=config)
    s.send("List.")
    assert [e["content"] for e in events if e["type"] == "tool_result"][-1] == "Stop repeating."


def test_test_nudge_and_text_repair_switches(tmp_path):
    off = HarnessConfig.from_dict({"loop": {"test_nudge": False}})
    s, events, _ = session(tmp_path, batch(call("write_file", {"path": "x.py", "content": "x = 1\n"})),
                           final("Done."), harness=off)
    assert s.send("Write it.").status == "done" and not any(e["type"] == "nudge" for e in events)
    no_repair = HarnessConfig.from_dict({"loop": {"repair_tagged_calls": False},
                                         "prompts": {"incomplete": "Use a native call."}})
    tagged = final('<tool_call>{"name": "list_dir", "arguments": {}}</tool_call>')
    s, events, _ = session(tmp_path / "t", tagged, final("ok"), harness=no_repair)
    s.send("List.")
    assert not any(e["type"] == "repaired" for e in events)
    assert [e["text"] for e in events if e["type"] == "nudge"] == ["Use a native call."]


def test_effort_knobs_and_call_caps(tmp_path):
    config = HarnessConfig.from_dict({"loop": {"effort": "medium"}, "caps": {"max_calls": 80, "max_tokens": 4096}})
    s, _, _ = session(tmp_path, final("hi"), harness=config)
    assert s.max_calls == 80 and s.max_tokens == 4096
    s.send("Hello")
    assert s.model.requests[0][2] == "medium"
    with pytest.raises(ValueError):
        session(tmp_path / "x", harness=config, max_calls=81)
    with pytest.raises(ValueError):
        session(tmp_path / "y", max_calls=61)  # the built-in ceiling is unchanged


def test_compaction_knobs_and_summary_event():
    config = HarnessConfig.from_dict({"prompts": {"summary_prefix": "[Before]\n", "summary": "Sum it."},
                                      "compaction": {"mask_old_results": False}})
    ctx, model, events = Context("sys", config), Script([]), []
    ctx.messages += [{"role": "user", "content": "go"}, {"role": "assistant", "content": "abc" * 1700},
                     {"role": "user", "content": "more"}]
    model.n_ctx = 5000
    seen = []
    ctx.fit(model, [], "high", 256, lambda prompt, old: seen.append(prompt) or "Kept.", events.append)
    assert seen == ["Sum it."] and events[0]["summary"] == "Kept." and events[0]["masked_groups"] == 0
    assert ctx.messages[2] == {"role": "assistant", "content": "[Before]\nKept."}
    off = HarnessConfig.from_dict({"compaction": {"summarize": False, "trigger": 0.99, "target": 0.98}})
    ctx = Context("sys", off)
    ctx.messages += [{"role": "user", "content": "go"}, {"role": "assistant", "content": "abc" * 900},
                     {"role": "user", "content": "more"}]
    assert ctx.fit(model, [], "high", 256, lambda *a: pytest.fail("summary is off"), events.append) > 0


def test_edit_strategy_chain_is_configurable(tmp_path):
    exact = HarnessConfig.from_dict({"edit": {"strategies": ["exact"]}})
    s, _, root = session(tmp_path, harness=exact)
    (root / "a.py").write_text("def f():\n    return 1\n")
    s.editor.read_file("a.py")
    with pytest.raises(ValueError, match="Could not find"):
        s.editor.edit("a.py", "def f():\nreturn 1", "def f():\nreturn 2")
    s, _, root = session(tmp_path / "full")
    (root / "a.py").write_text("def f():\n    return 1\n")
    s.editor.read_file("a.py")
    assert "line_trimmed" in s.editor.edit("a.py", "def f():\nreturn 1", "def f():\n    return 2")
    assert HarnessConfig().editor_options()["strategies"] is None and len(STRATEGY_NAMES) == 10


def test_memory_switches(tmp_path):
    s, _, root = session(tmp_path)
    s.memory.remember("Use tabs", ["Use tabs"])
    config = HarnessConfig.from_dict({"memory": {"preferences": False}})
    on = Session(Script([]), root, tmp_path / "state")
    off = Session(Script([]), root, tmp_path / "state", harness=config)
    assert "Use tabs" in on._system() and "Use tabs" not in off._system()


# ---- variants and executors -------------------------------------------------------------------------------

def test_registered_variant_adds_a_tool(tmp_path):
    @variants.register("test-echo")
    def apply(session, tools, make_tool):
        tools["echo"] = make_tool("echo", "Echo text.", lambda text: text, {"text": {"type": "string"}},
                                  ("text",), True)

    config = HarnessConfig.from_dict({"variants": ["test-echo"], "tools": {"echo": {"description": "Say it."}}})
    s, events, _ = session(tmp_path, batch(call("echo", {"text": "hi"})), final("done"), harness=config)
    assert schema_names(s)[-1] == "echo" and s.tools["echo"].description == "Say it."
    s.send("Echo")
    assert [e["content"] for e in events if e["type"] == "tool_result"] == ["hi"]
    with pytest.raises(ValueError, match="Unknown tool variant"):
        session(tmp_path / "x", harness=HarnessConfig.from_dict({"variants": ["missing"]}))


def test_executor_hook_runs_after_the_guard(tmp_path):
    seen = []

    def fake(root, cmd, output, timeout, stopped):
        seen.append(cmd)
        output.write(b"from the container\n")
        return 0, None

    s, _, _ = session(tmp_path, executor=fake, auto=True)
    assert "from the container" in s.run("ls")
    with pytest.raises(PermissionError):
        s.run("cat /etc/passwd")  # outside the workspace: the guard refuses before any executor
    with pytest.raises(PermissionError):
        s.run("eval ls")
    assert seen == ["ls"]
    register_executor("test-fake", fake)
    s, _, _ = session(tmp_path / "named", executor="test-fake", auto=True)
    s.run("pwd")
    assert seen == ["ls", "pwd"] and "local" in EXECUTORS
    with pytest.raises(ValueError, match="Unknown command executor"):
        session(tmp_path / "bad", executor="nope")


def test_shell_output_limits(tmp_path):
    def noisy(root, cmd, output, timeout, stopped):
        output.write(b"h" * 500 + b"m" * 500 + b"t" * 500)
        return 0, None

    config = HarnessConfig.from_dict({"tools": {"run": {"limits": {"inline_bytes": 1000, "head_bytes": 10,
                                                                   "tail_bytes": 20}}}})
    s, _, _ = session(tmp_path, executor=noisy, auto=True, harness=config)
    text = s.run("ls")
    assert text.endswith("h" * 10 + "\n[... output cut ...]\n" + "t" * 20)
