"""The same schema controls what the model sees and what the dispatcher accepts.

Descriptions, limits and on/off switches come from the session's HarnessConfig. Tool code stays here and in
the handlers. A harness variant that needs new tool code registers it in coder/tools/variants/.
"""

from dataclasses import dataclass

from jsonschema import Draft202012Validator

from ..harness_config import TOOL_DESCRIPTIONS
from . import variants


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: object
    read_only: bool

    def __post_init__(self):
        self.validator = Draft202012Validator(self.parameters)

    def schema(self):
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def make_tool(name, desc, handler, properties, required=(), read_only=False):
    """A tool whose parameters object takes exactly `properties`. Variants build tools with this too."""
    schema = dict(type="object", properties=properties, required=list(required), additionalProperties=False)
    return Tool(name, desc, schema, handler, read_only)


def registry(session):
    harness = session.harness
    string = {"type": "string"}
    nonempty = {"type": "string", "minLength": 1}
    path = {"path": nonempty}
    tools = {}

    def add(name, handler, properties, required=(), read_only=False):
        tools[name] = make_tool(name, TOOL_DESCRIPTIONS[name], handler, properties, required, read_only)

    files = session.editor
    add(
        "read_file",
        files.read_file,
        {
            **path,
            "start": {"type": "integer", "minimum": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": harness.limit("read_file", "max_lines")},
        },
        ("path",),
        True,
    )
    add("list_dir", files.list_dir, path, read_only=True)
    add("glob", files.glob, {"pattern": nonempty}, ("pattern",), True)
    add("grep", files.grep, {"query": nonempty, "pattern": nonempty}, ("query",), True)
    add(
        "edit",
        files.edit,
        {**path, "old": string, "new": string, "replace_all": {"type": "boolean"}},
        ("path", "old", "new"),
    )
    add("write_file", files.write_file, {**path, "content": string}, ("path", "content"))
    add("run", session.run, {"cmd": nonempty}, ("cmd",))
    add("run_tests", session.run_tests, {})
    add(
        "todo",
        session.todo,
        {"items": {"type": "array", "maxItems": harness.limit("todo", "max_items"), "items": nonempty}},
        ("items",),
        True,
    )
    add("ask_user", session.ask_user, {"question": nonempty}, ("question",), True)
    add("explore", session.explore, {"question": nonempty}, ("question",), True)
    add("remember", session.remember, {"fact": nonempty}, ("fact",))
    add("recall", session.memory.recall, {"query": string}, ("query",), True)
    for name in harness.variants:
        variants.get(name)(session, tools, make_tool)
    unknown = set(harness.tools) - set(tools)
    if unknown:
        raise ValueError(f"The harness config names unknown tools: {', '.join(sorted(unknown))}.")
    enabled = {}
    for name, tool in tools.items():
        spec = harness.tools.get(name)
        if spec is not None and not spec.enabled:
            continue
        if spec is not None and spec.description is not None:
            tool.description = spec.description
        enabled[name] = tool
    return enabled
