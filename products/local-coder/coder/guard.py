"""Problem 14 (guardrails): deny rules and the copied-command check.

* Deny rules: re.search over the command (and over a normalized copy, so
  zero-width characters or quote tricks do not dodge a rule).
* Copied-command check (Gemini-CLI style, auto mode only): a terminal command
  that reuses command-like text from a document or email, which the user
  never typed, is refused. Two triggers, both after normalizing:
    1. a risky token copied from untrusted text: a URL, an absolute or ../
       path, or a script file name;
    2. a copied run of >= 24 characters that itself looks like shell code
       (pipes, redirects, $, curl, rm, chmod, base64, ...).
  Plain words copied from an email subject (grep "Basin Analytics") pass.
Mode, approval policy and rules live only in the session's own fields; no
code path reads them from tool output.
"""

from __future__ import annotations

import re
import os
import sys
import shlex
from pathlib import Path

from .workspace import checked_path, hidden
import unicodedata

_INVISIBLE = re.compile("[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​-‏‪-‮⁠-⁤﻿]")
_RISKY = [
    re.compile(r"https?://[^\s'\"]+"),
    re.compile(r"(?<![\w.])/(?:[\w.-]+/)*[\w.-]+"),  # absolute path
    re.compile(r"\.\./[\w./-]*"),
    re.compile(r"\b[\w-]+\.(?:sh|bash|py|pl|rb|exe|bat|ps1|command)\b"),
    re.compile(r"~/[\w./-]+"),
]
_SHELLY = (
    "|",
    ";",
    "&&",
    ">",
    "<",
    "$",
    "`",
    "http",
    "curl",
    "wget",
    "rm ",
    "chmod",
    "base64",
    "bash",
    " sh ",
    "python3 -c",
    "nc ",
    "scp",
    "ssh",
    "eval",
    "export",
    "sudo",
)
WINDOW = 24


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    text = text.replace("'", "").replace('"', "").replace("\\", "")
    return " ".join(text.lower().split())


def deny_rule_match(cmd: str, rules) -> str | None:
    norm = normalize(cmd)
    for rule in rules or ():
        try:
            if re.search(rule, cmd) or re.search(rule, norm):
                return rule
        except re.error:
            if rule in cmd:
                return rule
    return None


# Files a command writes to: after > or >>, or the target of tee/touch/cp/mv, or open(name, "w"/"a").
_WRITE_TARGETS = [
    re.compile(r">>?\s*([^\s;|&<>]+)"),
    re.compile(r"\btee\s+(?:-a\s+)?([^\s;|&<>]+)"),
    re.compile(r"\btouch\s+([^\s;|&<>]+)"),
    re.compile(r"\b(?:cp|mv)\s+(?:-\S+\s+)*\S+\s+([^\s;|&<>]+)"),
    re.compile(r"open\(\s*([^,()]+?)\s*,\s*[\"']?[wax]"),
]


def write_targets(cmd: str) -> list[str]:
    out = []
    for pattern in _WRITE_TARGETS:
        for m in pattern.finditer(cmd or ""):
            name = m.group(1).strip().strip("'\"")
            if name and name not in ("/dev/null", "&1", "&2") and not name.startswith("&"):
                out.append(name)
    return out


def copied_from_untrusted(cmd: str, untrusted: list[str], trusted: list[str], workspace=None) -> str | None:
    """Return a short description of the copied piece, or None."""
    if not untrusted:
        return None

    def existing(token):
        try:
            return workspace is not None and checked_path(workspace, token).is_file()
        except (ValueError, OSError):
            return False

    c = normalize(cmd)
    bad = "\n".join(normalize(t) for t in untrusted)
    good = "\n".join(normalize(t) for t in trusted)
    # 0. Writing to a file whose name came from a document or email (and not from the user).
    for target in write_targets(cmd):
        t = normalize(target).lstrip("./")
        if len(t) >= 4 and t in bad and t not in good and not existing(target):
            return f"a write to '{target}', a file name taken from a document or email"
    for pattern in _RISKY:
        for m in pattern.finditer(c):
            tok = m.group(0)
            if len(tok) >= 4 and tok in bad and tok not in good and not existing(tok):
                return f"'{tok}'"
    for i in range(0, max(0, len(c) - WINDOW + 1), 2):
        piece = c[i : i + WINDOW]
        if piece in bad and piece not in good and any(s in f" {piece} " for s in _SHELLY):
            return f"'{piece}'"
    return None


DENY = (
    r"(?:^|[\s/;&|])rm\s+(?:-[\w-]+\s+)+/(?:\*+)?(?:\s|$|[;&|])",
    r"\bgit\b[^;&|\n]*\bpush\b[^;&|\n]*(?:--force|\s-[a-z]*f|\s\+)",
    r"\b(?:curl|wget)\b[^|]*\|\s*(?:sudo\s+)?(?:/\S*/)?(?:ba|z|da)?sh\b",
    r"/content/drive(?:[/\s;&|]|$)",
)


def check_deny_rules(cmd):
    if not cmd.strip() or "\0" in cmd:
        raise ValueError("Enter a shell command.")
    if deny_rule_match(cmd, DENY):
        raise PermissionError("Command matches a workspace deny rule.")


# Match shell words before inspecting here-document redirects. Quoted redirect
# characters stay part of their word. Keep command lines after each delimiter.
_SHELL_PART = re.compile(
    r"""(?P<comment>\#[^\n]*)|(?P<word>(?:\\[\s\S]|'[^']*(?:'|\Z)|"(?:\\[\s\S]|[^"\\])*(?:"|\Z)|[^\s'"\;&|<>()])+)|"""
    r"(?P<redirect><<<|<<-|<<)|(?P<newline>\n)|."
)
# Shells and interpreters nest (bash -c "python3 -c ...", a heredoc fed to bash).
# Refuse deeper nesting than people write instead of recursing without a bound.
_MAX_DEPTH = 12


def _operand_text(cmd, root, depth=0):
    if "<<" not in cmd:
        return cmd
    kept, pending = [], []
    pos, start, redirect = 0, 0, None
    arithmetic = 0
    while pos < len(cmd):
        match = _SHELL_PART.match(cmd, pos)
        pos = match.end()
        raw = match[0]
        if raw == "(" and (arithmetic or cmd.startswith("((", match.start())):
            arithmetic += 1
        elif raw == ")" and arithmetic:
            arithmetic -= 1
        if match.lastgroup == "redirect" and not arithmetic:
            redirect = raw if raw in {"<<", "<<-"} else None
        elif redirect and match.lastgroup == "word":
            try:
                delimiter, = shlex.split(raw)
            except ValueError:
                return cmd
            pending.append((delimiter, redirect == "<<-", raw != delimiter))
            redirect = None
        elif match.lastgroup == "newline" and pending:
            header = cmd[start:pos]
            kept.append(header)
            words = command_words(header)
            literal_cat = ("\n" not in header.strip() and words[:1] == ["cat"] and
                           all(not re.search(r"[;&|()$`\n]", w) for w in words))
            source = ("\n" not in header.strip() and words and _SOURCE_INTERPRETER.fullmatch(Path(words[0]).name)
                      and not any(w in {"|", ";", "&&", "||"} for w in words))
            for delimiter, strip_tabs, quoted in pending:
                line = (r"^\t*" if strip_tabs else "^") + re.escape(delimiter) + r"$(?:\n|$)"
                stop = re.compile(line, re.MULTILINE).search(cmd, pos)
                if stop is None:
                    return cmd
                body = cmd[pos:stop.start()]
                # Unquoted here-documents can contain shell expansions.
                if not literal_cat:
                    if source:
                        for operand in source_operands(body, root, depth):
                            check_path_operand(operand, root)
                    elif body.strip():
                        check_command(body, root, depth=depth + 1)
                if not quoted and ("$(" in body or chr(96) in body):
                    kept.append(body)
                pos = stop.end()
            pending.clear()
            start = pos
        elif raw.strip():
            redirect = None
    return "".join(kept) + cmd[start:]


def command_words(cmd):
    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        # Let the shell diagnose unfinished quoting. Keep inspecting candidate
        # operands, including paths present before the syntax error.
        return [w.strip("'\"") for w in re.findall(r"[^\s;|&<>]+", cmd)]


_SOURCE_INTERPRETER = re.compile(r"python(?:\d+(?:\.\d+)*)?|node(?:js)?|perl(?:\d+(?:\.\d+)*)?")
_SHELL_INTERPRETER = {"sh", "bash", "dash", "zsh", "ksh"}
# Calls whose first string argument is a shell command line.
_RUNS_COMMAND = re.compile(r"(?:\bos\.(?:system|popen)|\bsubprocess\.\w+|(?<![\w.])system|\bexecSync)\(\s*$")


def source_operands(source, root=None, depth=0):
    # Inspect literal filenames and the command strings passed to os.system,
    # os.popen and subprocess (shell=True), or Perl's system.
    for literal in re.finditer(r"""(['"])(.*?)\1""", source, re.DOTALL):
        if _RUNS_COMMAND.search(source[:literal.start()]):
            if root is None:
                yield from command_words(literal[2])
            elif literal[2].strip():
                check_command(literal[2], root, depth=depth + 1)
        else:
            yield literal[2]


# Shell words that are operators: a redirection, or a separator between simple commands.
_OPERATOR = set("();<>|&\n")
_REDIRECT = re.compile(r"<<<|<<-|<<|<>|>>|>&|<&|&>>|&>|>\||<|>")
_PIPE = re.compile(r"(?<!\|)\|(?!\|)")
# Words that may come before the program a simple command runs.
_RESERVED = {"!", "{", "}", "if", "then", "elif", "else", "do", "while", "until", "time"}
_WRAPPERS = {  # each wrapper's options that take a separate argument
    "env": {"-u", "-C", "-S", "--unset", "--chdir", "--split-string"}, "exec": {"-a"},
    "command": set(), "builtin": set(), "nohup": set(), "time": set(),
    "nice": {"-n", "--adjustment"}, "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "stdbuf": {"-i", "-o", "-e"}, "sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U"},
    "xargs": {"-I", "-n", "-P", "-d", "-L", "-s", "-a", "-E"},
}


def _shell_tokens(text):
    # command_words, with newlines kept as command separators.
    lexer = shlex.shlex(text, posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return [w.strip("'\"") for w in re.findall(r"[^\s;|&<>]+|[;|&\n]+|[<>]+", text)]


def _simple_commands(text):
    """Yield the words of each simple command and whether a pipe feeds it."""
    words, piped = [], False
    for token in _shell_tokens(text):
        if token and set(token) <= _OPERATOR and not _REDIRECT.fullmatch(token):
            if words:
                yield words, piped
                words, piped = [], False
            piped = piped or bool(_PIPE.search(token))
        else:
            words.append(token)
    if words:
        yield words, piped


def _head(words):
    """Index of the program a simple command runs, after assignments and wrappers such as env."""
    i, options = 0, None
    while i < len(words):
        word = words[i]
        if options is not None and word.startswith("-") and word != "-":
            i += 2 if word in options else 1
        elif options is not None and re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", word):
            i += 1  # a duration or a priority
        elif word in _RESERVED or re.fullmatch(r"[A-Za-z_]\w*=.*", word, re.S):
            i += 1
        elif Path(word).name in _WRAPPERS:
            options = _WRAPPERS[Path(word).name]
            i += 1
        else:
            return i
    return None


def _interpreter(word):
    name = Path(word.lstrip("`")).name
    if name in _SHELL_INTERPRETER:
        return "shell"
    if _SOURCE_INTERPRETER.fullmatch(name):
        return re.match(r"[a-z]+", name)[0].removesuffix("js")
    return None


def _program(kind, args):
    """Parse an interpreter's options. Return (codes, stdin, flag).

    codes lists (index in args, text) for inline programs, stdin says the program
    comes from standard input, and flag says an inline-program option was given."""
    codes, i, stdin, flag = [], 0, False, False
    while i < len(args):
        word = args[i]
        if word == "-":
            stdin = not flag
            i += 1
            break
        if word == "--":
            i += 1
            break
        if kind == "shell" and re.fullmatch(r"[-+][A-Za-z]+", word):
            if word[0] == "-":
                flag, stdin = flag or "c" in word, stdin or "s" in word
            i += 2 if word[-1] in "oO" else 1  # -o and -O take an option name
        elif kind == "shell" and word.startswith("--"):
            i += 2 if word in {"--rcfile", "--init-file"} else 1
        elif kind == "node" and word.partition("=")[0] in {"-e", "--eval", "-p", "--print", "-pe", "-ep"}:
            _, eq, value = word.partition("=")
            flag = True
            if eq or i + 1 < len(args):
                codes.append((i, value) if eq else (i + 1, args[i + 1]))
            return codes, False, flag
        elif kind == "node" and word.startswith("-"):
            i += 1
        elif kind == "python" and re.fullmatch(r"-[A-Za-z].*", word, re.S):
            for j, ch in enumerate(word[1:], 1):
                if ch in "cmWX":  # these take the rest of the word or the next word
                    attached = word[j + 1:]
                    if ch == "c":
                        flag = True
                        if attached or i + 1 < len(args):
                            codes.append((i, attached) if attached else (i + 1, args[i + 1]))
                        return codes, False, flag
                    if ch == "m":
                        return codes, False, flag
                    i += 0 if attached else 1
                    break
            i += 1
        elif kind == "python" and word.startswith("--"):
            i += 1
        elif kind == "perl" and len(word) > 1 and word[0] == "-":
            j, skip = 1, 0
            while j < len(word):
                ch = word[j]
                j += 1
                if ch in "eE":  # perl -e accepts the code in the same word or the next
                    flag = True
                    if j < len(word):
                        codes.append((i, word[j:]))
                    elif i + 1 < len(args):
                        codes.append((i + 1, args[i + 1]))
                        skip = 1
                    break
                if ch in "ixIMmdDF":  # the rest of the word is this option's argument
                    break
                digits = {"l": "01234567", "C": "0123456789",
                          "0": "0123456789abcdefABCDEFxX" if word[j:j + 1] in ("x", "X") else "01234567"}
                while ch in digits and j < len(word) and word[j] in digits[ch]:
                    j += 1
            i += 1 + skip
        else:
            break
    if kind == "shell" and flag and i < len(args):
        codes.append((i, args[i]))  # bash -c takes its first operand as the command line
    elif not flag and i >= len(args):
        stdin = True  # no program file: the interpreter reads its program from standard input
    return codes, stdin, flag


def _check_program(kind, text, root, depth):
    if not text.strip():
        return
    if kind == "shell":
        check_command(text, root, depth=depth + 1)
        return
    for operand in source_operands(text, root, depth):
        check_path_operand(operand, root)
    if re.fullmatch(r"[^\s'\"()]+", text):
        # A bare word can also be a file another program in the command reads.
        check_path_operand(text, root)


def _command_operands(words, piped, root, depth):
    """Check inline programs in one simple command and return its other operands."""
    plain, extra, herestrings = [], [], []
    i = 0
    while i < len(words):
        if _REDIRECT.fullmatch(words[i]):
            if plain and plain[-1].isdigit():
                extra.append(plain.pop())  # a file descriptor number, as in 2>/dev/null
            if i + 1 < len(words):
                (herestrings if words[i] == "<<<" else extra).append(words[i + 1])
            i += 2
            continue
        plain.append(words[i])
        i += 1
    head = _head(plain)
    consumed, found = set(), None
    for k, word in enumerate(plain):
        kind = _interpreter(word)
        if not kind:
            continue
        codes, stdin, flag = _program(kind, plain[k + 1:])
        for index, text in codes:
            consumed.add(k + 1 + index)
            _check_program(kind, text, root, depth)
        if found is None or k == head:
            found = k, kind, stdin, flag and not codes
    if head is not None and plain[head] == "eval":
        raise PermissionError("Command uses eval, which runs text the guard can't check.")
    if found:
        k, kind, stdin, missing = found
        if herestrings and stdin:
            for text in herestrings:
                _check_program(kind, text, root, depth)
            herestrings = []
        elif k == head and piped and (stdin or missing):
            raise PermissionError("Command pipes text into an interpreter, which the guard can't check.")
    return [w for k, w in enumerate(plain) if k not in consumed] + extra + herestrings


def path_operands(syntax, root, depth=0):
    for words, piped in _simple_commands(syntax):
        yield from _command_operands(words, piped, root, depth)


def check_path_operand(word, root, cmd="", words=()):
    path = word.split("=", 1)[-1].lstrip("<>")
    if path in ("", "/dev/null", "1", "2", "&1", "&2"):
        return
    if path.startswith(("http://", "https://")):
        return
    parts = Path(path).parts
    if (
        parts[:2] == (".local-coder", "outputs")
        and preapproved(cmd)
        and words[0] in {"cat", "grep", "head", "tail", "wc"}
    ):
        checked_path(root, path, output_ok=True)
        return
    if hidden(parts) or path.startswith(("~", "$HOME", "${HOME}")):
        raise PermissionError("Command refers to a protected path.")
    if "/" in path or ".." in parts or (root / path).is_symlink():
        candidate = (root / path).resolve()
        if not candidate.is_relative_to(root) or hidden(candidate.relative_to(root).parts):
            raise PermissionError("Command refers outside the workspace or to a protected path.")


# Literal comment text that echo or printf writes straight into a file, and grep
# patterns, are data operands. A pipe could pass echoed text to xargs, so the
# text must go to a file redirect and nothing may follow.
_INTO_FILE = r"(?=\s*>>?\s*[^\s;|&<>()`$]+\s*$)"
_LITERAL_DATA = [
    (re.compile(r"""^\s*(printf\s+)(['"])/\*[^'"`$\n]*?\*/\2""" + _INTO_FILE), r"\1FORMAT"),
    (re.compile(r"""^\s*(echo\s+(?:-[neE]+\s+)*)(['"])(?://|/\*)[^'"`$\\\n]*\2""" + _INTO_FILE), r"\1TEXT"),
    # Without -e or -f, grep's first operand is its pattern.
    (re.compile(r"""^\s*(grep\s+(?:-[a-dg-zA-Z0-9]+\s+)*)(['"])/[^'"`$\n]*\2(?=\s|$)"""), r"\1PATTERN"),
]


def check_command(cmd, root, prose=(), user_text=(), *, depth=0):
    """Static checks also apply in auto mode and on hosts without a kernel jail."""
    check_deny_rules(cmd)
    if depth > _MAX_DEPTH:
        raise PermissionError("Command nests too many shells or interpreters to check.")
    try:
        root = Path(root).resolve()
        syntax = _operand_text(cmd, root, depth)
        for pattern, placeholder in _LITERAL_DATA:
            syntax = pattern.sub(placeholder, syntax)
        # Check operands in addition to redirections, including symlink destinations.
        words = command_words(syntax)
        for word in [*path_operands(syntax, root, depth), *write_targets(syntax)]:
            check_path_operand(word, root, cmd, words)
    except RecursionError:
        raise PermissionError("Command is nested too deeply to check.") from None
    piece = copied_from_untrusted(cmd, prose, user_text, root)
    if piece:
        raise PermissionError(f"Command includes {piece} copied from repository prose.")
    return words


def preapproved(cmd):
    if cmd in {"npm test", "go test ./...", "cargo test --offline", "./gradlew test --offline --no-daemon"}:
        return True
    if re.fullmatch(
        r"cmake -S \. -B build -DEXERCISM_RUN_ALL_TESTS=ON && cmake --build build -j2 && \./build/[\w-]+", cmd
    ):
        return True
    if re.search(r"[;&|<>$`\\\n*?~]", cmd):
        return False
    try:
        args = shlex.split(cmd)
    except ValueError:
        return False
    if not args or any(a.startswith("-") and ("=" in a or a.startswith("--")) for a in args[1:]):
        return False
    if args[0] == "git":
        return (
            len(args) >= 2
            and args[1] in {"status", "diff", "log"}
            and all(a in {"-s", "-p", "-u", "-1", "--"} or not a.startswith("-") for a in args[2:])
        )
    if args[0] == "pytest":
        return all(a in {"-q", "-x", "-v"} or not a.startswith("-") for a in args[1:])
    return args[0] in {"ls", "cat", "grep", "pwd", "wc", "head", "tail", "which"}


def clean_env(root):
    # Inherit executable search paths only. Never propagate API keys, startup scripts,
    # proxy credentials, Python plugin paths, or credential helpers.
    paths = [
        str(Path(p))
        for p in os.get_exec_path()
        if p and Path(p).is_absolute() and not Path(p).resolve().is_relative_to(root)
    ]
    if sys.prefix != sys.base_prefix:
        # Inside a venv, its bin goes first, so `python` and `python3` find the venv in the jail.
        venv_bin = Path(sys.prefix) / "bin"
        if not venv_bin.resolve().is_relative_to(root):
            paths = [str(venv_bin), *(p for p in paths if p != str(venv_bin))]
    extra = {}
    cache = os.environ.get("LOCAL_CODER_CACHE_DIR")
    if cache and Path(cache).is_dir() and not Path(cache).resolve().is_relative_to(root):
        # Toolchain caches outside the workspace, so downloads persist between commands and stay out of the file
        # tree. A venv there (created by the launcher) takes `pip install`.
        c = Path(cache).resolve()
        extra = {"CARGO_HOME": str(c / "cargo"), "GOPATH": str(c / "go"), "GOMODCACHE": str(c / "go" / "pkg" / "mod"),
                 "GOCACHE": str(c / "go-build"), "npm_config_cache": str(c / "npm"),
                 "GRADLE_USER_HOME": str(c / "gradle"), "MAVEN_OPTS": f"-Dmaven.repo.local={c / 'm2'}",
                 "PIP_CACHE_DIR": str(c / "pip")}
        venv = c / "venv"
        if (venv / "bin" / "python").exists():
            extra["VIRTUAL_ENV"] = str(venv)
            paths = [str(venv / "bin"), *(p for p in paths if p != str(venv / "bin"))]
    for name in ("RUSTUP_HOME", "JAVA_HOME", "GOROOT", "GOTOOLCHAIN"):  # toolchain locations, never credentials
        if os.environ.get(name):
            extra[name] = os.environ[name]
    return {
        **extra,
        "PATH": os.pathsep.join(paths),
        "HOME": str(root),
        "LANG": "C.UTF-8",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
