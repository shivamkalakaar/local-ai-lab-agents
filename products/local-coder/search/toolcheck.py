"""Static checks for a harness variant's files. Standard library only; the proposer gets a copy in reference/.

A tool module (harness/tools/<name>.py) runs inside the agent process, outside the command sandbox. It may
therefore reach files and commands only through the session's own tools (session.editor, session.run, ...),
which keep the workspace checks and the guard. The rules:
- imports come from an allow-list of pure standard-library modules, plus `register` from the variants package;
- no builtins that open files, run code or reach objects by name (open, exec, eval, getattr, ...);
- no dunder attributes except __init__, __name__ and __doc__, and no other attribute that starts with "_" except
  on `self`;
- no string constants inside annotations, and no helpers that evaluate annotations or forward references
  (typing.get_type_hints, ForwardRef, functools.singledispatch): they would run a string as code;
- no assignment to attributes, except on `self`;
- no use of the guard's state (check, prose, user_text, executor, approve).
"""

import ast
import re

ALLOWED_IMPORTS = {
    "bisect", "collections", "collections.abc", "copy", "dataclasses", "difflib", "enum", "fnmatch", "functools",
    "heapq", "itertools", "json", "math", "re", "shlex", "string", "textwrap", "typing",
}
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "breakpoint", "input", "memoryview", "exit", "quit", "help",
    # evaluate annotation strings or forward references, i.e. run a string as code
    "get_type_hints", "ForwardRef", "evaluate_forward_ref", "singledispatch", "singledispatchmethod",
}
GUARD_ATTRS = {"check", "prose", "user_text", "executor", "execute", "approve", "_approve"}
DUNDER_OK = {"__init__", "__name__", "__doc__"}
PROMPT_FILE = re.compile(r"prompts/[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:txt|md)")


def _dunder(name):
    return name.startswith("__") and name.endswith("__") and name not in DUNDER_OK


def check_source(source, filename="<tool>"):
    """(problems, registered variant names) for one tool module."""
    try:
        tree = ast.parse(source, filename)
    except SyntaxError as e:
        return [f"{filename}:{e.lineno}: syntax error: {e.msg}"], []
    problems, names = [], []

    def bad(node, text):
        problems.append(f"{filename}:{getattr(node, 'lineno', '?')}: {text}")

    annotations = [n.annotation for n in ast.walk(tree) if isinstance(n, (ast.arg, ast.AnnAssign)) and n.annotation]
    annotations += [n.returns for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns]
    for annotation in annotations:
        if any(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in ast.walk(annotation)):
            bad(annotation, "string annotations are not allowed")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    bad(node, f"import {alias.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            only_register = all(a.name == "register" for a in node.names)
            if node.level == 1 and not node.module and only_register:
                continue
            if node.level == 0 and node.module == "coder.tools.variants" and only_register:
                continue
            if node.level == 0 and node.module in ALLOWED_IMPORTS and all(
                    a.name != "*" and a.name not in BANNED_NAMES and not a.name.startswith("_") for a in node.names):
                continue
            bad(node, f"from {'.' * node.level}{node.module or ''} import ... is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or _dunder(node.id):
                bad(node, f"{node.id} is not allowed")
        elif isinstance(node, ast.Attribute):
            on_self = isinstance(node.value, ast.Name) and node.value.id == "self"
            if _dunder(node.attr) or node.attr in BANNED_NAMES or (
                    node.attr.startswith("_") and node.attr not in DUNDER_OK and not on_self):
                bad(node, f"attribute {node.attr} is not allowed")
            if node.attr in GUARD_ATTRS:
                bad(node, f"attribute {node.attr} belongs to the guard")
            if isinstance(node.ctx, (ast.Store, ast.Del)) and not (
                isinstance(node.value, ast.Name) and node.value.id == "self"
            ):
                bad(node, f"assigning to .{node.attr} of another object is not allowed")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "register":
                if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    names.append(node.args[0].value)
                else:
                    bad(node, "register() needs one literal name")
    return problems, names


def prompt_refs(raw):
    """(key, file) for every prompt or tool description given as {file = ...} in a raw harness table."""
    refs = []
    for key, value in (raw.get("prompts") or {}).items():
        if isinstance(value, dict):
            refs.append((f"prompts.{key}", value.get("file")))
    for name, spec in (raw.get("tools") or {}).items():
        if isinstance(spec, dict) and isinstance(spec.get("description"), dict):
            refs.append((f"tools.{name}.description", spec["description"].get("file")))
    return refs


def prompt_file_problems(raw, harness_dir):
    """Every file a harness names must be harness/prompts/<name>.txt or .md, a regular file."""
    problems = []
    for key, ref in prompt_refs(raw):
        if not isinstance(ref, str) or not PROMPT_FILE.fullmatch(ref):
            problems.append(f"{key}: file {ref!r} must be prompts/<name>.txt or prompts/<name>.md")
            continue
        path = harness_dir / ref
        if path.is_symlink() or not path.is_file():
            problems.append(f"{key}: {ref} does not exist")
    return problems
