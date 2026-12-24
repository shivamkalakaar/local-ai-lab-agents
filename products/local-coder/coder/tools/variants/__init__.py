"""Harness variants that need new tool code.

A variant is a module in this folder that registers a function by name:

    from . import register

    @register("grep-with-context")
    def apply(session, tools, make_tool):
        # tools: the built-in tools by name, in schema order. Add, replace or wrap entries in place.
        tools["grep"] = make_tool("grep", "Find text with two lines of context.", handler, {...}, ("query",), True)

A harness config turns it on with `variants = ["grep-with-context"]`. Variants run in the listed order,
before the config's tool switches and descriptions apply. Shell commands still pass through the guard and
the sandbox: a variant tool that runs commands must call session.run or session.shell.run.
"""

import importlib
import pkgutil

VARIANTS = {}


def register(name):
    def wrap(fn):
        if name in VARIANTS and VARIANTS[name] is not fn:
            raise ValueError(f"Tool variant {name!r} is already registered.")
        VARIANTS[name] = fn
        return fn

    return wrap


def _discover():
    for info in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{info.name}")


def get(name):
    if name not in VARIANTS:
        _discover()
    if name not in VARIANTS:
        known = ", ".join(sorted(VARIANTS)) or "none"
        raise ValueError(f"Unknown tool variant {name!r}. Registered: {known}.")
    return VARIANTS[name]
