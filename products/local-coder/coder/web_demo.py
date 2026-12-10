"""Deterministic turns for the bundled Pacekit workspace, with the real tools and guard."""

import json

from .llm import Reply, wire_size


class DemoModel:
    model = "Scripted model"
    hosted = False
    n_ctx = 65536

    def count(self, messages, tools, effort):
        return wire_size([messages, tools]) // 4

    def complete(self, messages, tools, *, emit, stop, on_attempt, **options):
        on_attempt()
        start = max(i for i, message in enumerate(messages) if message["role"] == "user")
        names = {tool["function"]["name"] for tool in tools}
        plan = ["Check the pace calculation", "Validate distance and update the example", "Run the tests"]
        steps = [
            ("todo", {"items": plan}),
            ("read_file", {"path": "pacekit/pace.py"}),
            ("read_file", {"path": "README.md"}),
        ]
        if "edit" in names:
            steps += [
                ("edit", {"path": "pacekit/pace.py", "old": "    return minutes / kilometres",
                          "new": '    if kilometres <= 0:\n        raise ValueError("Distance must be positive.")\n    return minutes / kilometres'}),
                ("edit", {"path": "README.md", "old": "Calculate average pace in minutes per kilometre.",
                          "new": "Calculate average pace in minutes per kilometre. Distance must be positive."}),
                ("todo", {"items": ["Run the example and tests"]}),
                ("run", {"cmd": "python -m pacekit.example"}),
                ("run_tests", {}),
                ("todo", {"items": []}),
            ]
        results = [m for m in messages[start + 1:] if m["role"] == "tool"]
        if "ask me" in messages[start]["content"].lower():
            steps = [("ask_user", {"question": "Which file should I inspect next?"})]
        count = len(results)
        if stop.wait(0.12):
            raise InterruptedError("Stopped.")
        if count < len(steps):
            name, args = steps[count]
            if not count:
                emit({"type": "thinking", "text": "I’ll check the implementation and its examples."})
            call = {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            return Reply({"role": "assistant", "content": "", "tool_calls": [call]}, "tool_calls")
        if steps[-1][0] == "ask_user":
            answer = "I recorded your choice."
        elif "edit" not in names:
            answer = "Check the distance before dividing, document positive distances, and run the tests."
        elif any('status="tool_error"' in m["content"] for m in results):
            answer = "I finished the scripted steps. A tool reported an error. Open the steps to inspect it."
        else:
            answer = "Pacekit now checks that distance is positive. I updated the usage note and ran the tests."
        emit({"type": "text", "text": answer})
        return Reply({"role": "assistant", "content": answer}, "stop")
