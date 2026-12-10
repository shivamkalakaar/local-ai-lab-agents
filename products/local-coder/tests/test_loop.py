import json
import pytest

from conftest import batch, call, final


def test_task_edit_verification_prefix_and_restore(project):
    root, make = project
    (root / "maths.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "test_maths.py").write_text("from maths import add\ndef test_add():\n    assert add(2, 3) == 5\n")
    s, events = make(
        batch(call("read_file", {"path": "maths.py"})),
        final(
            '<tool_call>{"name":"edit","arguments":{"path":"maths.py","old":"a - b","new":"a + b"}}</tool_call>'
        ),
        final(),
        batch(call("run_tests", {})),
        final("Fixed and tested."),
    )
    result = s.send("Fix add and verify.")
    assert result.status == "done" and result.calls == 5 and result.malformed_rate == 0
    assert s.tests_ok and "a + b" in (root / "maths.py").read_text()
    assert {"repaired", "checkpoint", "diff", "nudge", "tool_result"} <= {e["type"] for e in events}
    serialized = []
    for messages, tools, effort in s.model.requests:
        # Concatenate complete wire records and the assistant generation prefix, as
        # an append-only chat template does. Real Inkling cache_n is checked in M2.
        prefix = json.dumps([tools, effort], sort_keys=True)
        for msg in messages:
            prefix += "<" + msg["role"] + ">" + json.dumps(msg, sort_keys=True, ensure_ascii=False)
        serialized.append((prefix + "<assistant>").encode())
    assert all(next_prompt.startswith(previous) for previous, next_prompt in zip(serialized, serialized[1:]))
    assert "a + b" in s.checkpoints.diff(s.checkpoint, "maths.py")
    s.checkpoints.restore(s.checkpoint)
    assert "a - b" in (root / "maths.py").read_text()


def test_no_success_after_failing_or_stale_tests(project):
    root, make = project
    (root / "test_bad.py").write_text("def test_bad(): assert False\n")
    s, events = make(batch(call("run_tests", {})), final("All pass"), final("All pass"))
    result = s.send("Verify.")
    assert result.status == "tests_failed" and "All pass" not in result.text
    assert sum(e["type"] == "nudge" for e in events) == 1

    (root / "test_bad.py").write_text("def test_ok(): assert True\n")
    s, _ = make(
        batch(call("run_tests", {})),
        batch(call("write_file", {"path": "x.py", "content": "x=1"})),
        final(),
        final(),
    )
    assert s.send("Change it").status == "unverified"


def test_shared_limits_and_repetition(project):
    _, make = project
    read = lambda: batch(call("list_dir", {}))
    s, events = make(read(), read(), read(), final(), max_calls=3)
    result = s.send("Read.")
    assert result.status == "max_calls" and result.calls == 3
    assert any(e.get("status") == "repeated" for e in events)
    s, _ = make(batch(call("explore", {"question": "Find files"})), read(), max_calls=2)
    assert s.send("Look around.").status == "max_calls"
    assert [m["role"] for m in s.context.messages][-1] == "tool"


def test_unknown_arguments_and_three_malformed(project):
    _, make = project
    s, events = make(batch(call("bash", {})), batch(call("read_file", {"path": 2})), final("<tool_call>{"))
    result = s.send("Read.")
    assert (result.status, result.malformed, result.malformed_rate) == ("malformed", 3, 1)
    assert any("Use run(cmd)" in e.get("content", "") for e in events)
    assert any("path" in e.get("content", "") for e in events if e.get("status") == "invalid_args")


def test_four_calls_in_order_all_have_results(project):
    _, make = project
    s, events = make(batch(*(call("todo", {"items": [str(i)]}, id="same") for i in range(5))), final())
    assert s.send("Plan").malformed == 1
    assert s.items == ["3"]
    results = [e for e in events if e["type"] == "tool_result"]
    assert len({e["id"] for e in results}) == 5 and results[-1]["status"] == "skipped"


def test_plan_and_explore_read_only(project):
    root, make = project
    edit = batch(call("write_file", {"path": "no", "content": "no"}))
    s, _ = make(
        batch(call("explore", {"question": "Inspect"})),
        edit,
        final("Report"),
        edit,
        final("Plan"),
        mode="plan",
    )
    assert s.send("Plan").status == "done" and not (root / "no").exists()
    assert {x["function"]["name"] for x in s.model.requests[1][1]} == {
        "list_dir",
        "glob",
        "read_file",
        "grep",
    }
    assert "Report" in s.model.requests[3][0][-1]["content"]


def test_length_and_mid_batch_stop(project):
    _, make = project
    s, events = make(final("", "length", reasoning="thinking"), final("", "length"))
    assert s.send("Inspect").status == "length"
    assert sum(e["type"] == "nudge" for e in events) == 1
    s, _ = make(batch(call("ask_user", {"question": "Continue?"}), call("todo", {"items": ["late"]})))

    def cancel(_):
        s.stop.set()
        return "Stop."

    s.ask = cancel
    assert s.send("Ask").status == "stopped" and s.items == []
    assert s.context.messages[-1]["role"] == "tool"


def test_trusted_memory_and_bare_repair(project):
    root, make = project
    (root / "AGENTS.md").write_text("Use type hints.")
    s, _ = make(final('{"name":"remember","arguments":{"fact":"I prefer pytest"}}'), final())
    assert "Use type hints." not in s.context.messages[0]["content"]
    s.trust(True)
    assert "Use type hints." in s.context.messages[0]["content"]
    assert s.send("I prefer pytest").status == "done"
    s, _ = make(final())
    assert (
        "I prefer pytest" in s.context.messages[0]["content"]
        and "Use type hints." in s.context.messages[0]["content"]
    )
    with pytest.raises(ValueError, match="user actually stated"):
        s.remember("Invented fact")
    s.trust(False)
    assert "Use type hints." not in s.context.messages[0]["content"]


def test_bad_json_and_reused_ids_can_be_replayed(project):
    _, make = project
    damaged = call("list_dir", {}, id="again")
    damaged["function"]["arguments"] = "{"
    s, events = make(batch(damaged), batch(call("list_dir", {}, id="again")), final())
    result = s.send("Inspect")
    assert result.status == "done" and result.malformed == 1
    calls = [c for msg in s.context.messages for c in msg.get("tool_calls", ())]
    assert len({c["id"] for c in calls}) == 2
    assert all(json.loads(c["function"]["arguments"]) == {} for c in calls)
    assert [e["status"] for e in events if e["type"] == "tool_result"] == ["invalid_args", "ok"]


def test_effort_stays_stable_until_probe_allows_changes(project):
    _, make = project
    for adaptive, expected in [
        (False, ["high", "high", "high", "high"]),
        (True, ["high", "low", "high", "high"]),
    ]:
        s, _ = make(
            batch(call("list_dir", {})),
            batch(call("run_tests", {})),
            final(),
            final(),
            test_cmd="false",
            auto=True,
            adaptive_effort=adaptive,
        )
        assert s.send("Inspect, test").status == "tests_failed"
        assert [effort for _, _, effort in s.model.requests] == expected


def test_memory_reads_hw1_preferences_and_preserves_other_sessions(project):
    root, make = project
    s, _ = make()
    path = root.parent / "state/memory.json"
    path.write_text(json.dumps([{"id": "m8", "fact": "Use short filenames", "saved_at": "2026-11-25"}]))
    one, _ = make()
    two, _ = make()
    assert "Use short filenames" in one.context.messages[0]["content"]
    one.memory.remember("Use pytest", ["Use pytest"])
    two.memory.remember("Use plain text", ["Use plain text"])
    assert one.memory.recall("pytest").splitlines()[0] == "[m9] Use pytest"
    assert two.memory.recall("plain").splitlines()[0] == "[m10] Use plain text"
