"""The same schema controls what the model sees and what the dispatcher accepts."""

from dataclasses import dataclass

from jsonschema import Draft202012Validator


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


def registry(session):
    string = {"type": "string"}
    nonempty = {"type": "string", "minLength": 1}
    path = {"path": nonempty}
    tools = {}

    def add(name, desc, handler, properties, required=(), read_only=False):
        schema = dict(
            type="object", properties=properties, required=list(required), additionalProperties=False
        )
        tools[name] = Tool(name, desc, schema, handler, read_only)

    files = session.editor
    add(
        "read_file",
        "Read numbered lines from a file.",
        files.read_file,
        {
            **path,
            "start": {"type": "integer", "minimum": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": 400},
        },
        ("path",),
        True,
    )
    add("list_dir", "List a directory.", files.list_dir, path, read_only=True)
    add("glob", "Find file paths by glob.", files.glob, {"pattern": nonempty}, ("pattern",), True)
    add(
        "grep",
        "Find literal text, optionally filter paths by glob.",
        files.grep,
        {"query": nonempty, "pattern": nonempty},
        ("query",),
        True,
    )
    add(
        "edit",
        "Replace a unique passage in a file you read.",
        files.edit,
        {**path, "old": string, "new": string, "replace_all": {"type": "boolean"}},
        ("path", "old", "new"),
    )
    add(
        "write_file",
        "Create a file or overwrite a file you read.",
        files.write_file,
        {**path, "content": string},
        ("path", "content"),
    )
    add("run", "Run a workspace shell command.", session.run, {"cmd": nonempty}, ("cmd",))
    add("run_tests", "Run the configured project tests.", session.run_tests, {})
    add(
        "todo",
        "Update the task list.",
        session.todo,
        {"items": {"type": "array", "maxItems": 30, "items": nonempty}},
        ("items",),
        True,
    )
    add(
        "ask_user",
        "Ask the user for a decision.",
        session.ask_user,
        {"question": nonempty},
        ("question",),
        True,
    )
    add(
        "explore",
        "Ask a read-only agent to investigate.",
        session.explore,
        {"question": nonempty},
        ("question",),
        True,
    )
    add(
        "remember", "Save a preference quoted from the user.", session.remember, {"fact": nonempty}, ("fact",)
    )
    add(
        "recall",
        "Look up a saved user preference.",
        session.memory.recall,
        {"query": string},
        ("query",),
        True,
    )
    return tools
