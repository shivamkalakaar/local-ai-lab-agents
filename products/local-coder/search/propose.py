"""The proposer step: Local Coder, driven by the proposer model, writes one harness variant.

  python -m search.propose env --archive A                   # shell lines with the proposer's server settings
  python -m search.propose run --archive A --iteration N --attempt K --parent vNNN --base-url URL

The workspace (proposals/itNNN-aK/workspace) holds:
  archive/    read-only view of the archive: summary.md, every variant's files, scores, per-task results and
              condensed traces on the search tasks (gate tasks are held out: totals only), and the issue texts
  harness/    writable copy of the parent variant's editable files
  reference/  read-only copy of the Local Coder source, HARNESS_CONFIG.md and check_harness.py
  scratch/    writable, discarded
The agent loop is Local Coder itself (coder.loop.Session) in auto mode, with the guard and the sandbox unchanged.
Its shell commands run in a sandbox, or not at all: in the Apptainer container of search/container.py when the
proposer image is available (FarmShare, which has no bwrap), else in Local Coder's own jail. The guard checks every
command first either way. Afterwards every changed path is recorded, and the new harness/ becomes variants/vNNN.
The proposer writes harness code only; nothing it writes is used as training data.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import stat
import sys
import threading
from pathlib import Path

from .archive import Archive, STAGES, expand, now, read_json, variant_id, write_json
from .container import ContainerExecutor, SandboxUnavailable, default_sif, find_apptainer
from .container import probe as probe_container

HERE = Path(__file__).resolve().parent
PROPOSER_HARNESS = HERE / "proposer_harness.toml"
PROPOSER_WALL_S = 4 * 3600  # the proposer's session stops after this (the job's limit is 6 h)
CHECK_CMD = "python reference/check_harness.py"
VIEW_FIELDS = ("resolved", "status", "grade_status", "calls", "malformed", "agent_s", "patch_bytes", "total_s",
               "language")
REFERENCE_DOCS = ("HARNESS_CONFIG.md",)

TASK = """You improve the harness of Local Coder, an open-source coding agent, for small language models \
(about 30B parameters). The harness is everything around a fixed model: the prompts, the tool set and its \
descriptions, edit matching, context compaction, loop control and memory. You cannot change the models.

Your workspace:
- archive/ (read only): every earlier harness version, its scores and its traces on the search tasks. Start \
with archive/README.md and archive/summary.md.
- harness/ (writable): a copy of the current best harness, {parent}. harness/harness.toml is a HarnessConfig \
file. Prompts are files in harness/prompts/. New tool code goes in harness/tools/<name>.py and must be named in \
`variants` (see reference/coder/tools/variants/__init__.py and reference/toolcheck.py).
- reference/ (read only): the Local Coder source that reads each knob. reference/HARNESS_CONFIG.md lists them all.
- scratch/ (writable): notes and experiments. It is discarded.

The two targets are {targets}. Each variant is scored on SWE-rebench tasks: the agent gets the issue text, \
edits the repository and is graded by hidden tests.

Task:
1. Read the traces of tasks the targets failed under {parent}. Find a frequent cause that a harness change can fix.
2. Make exactly ONE harness change in harness/ that you predict will fix it. Prefer a small, modular change \
to a rewrite. It must help small models.
3. Write one line to predicted_fix.txt: which failures the change should fix and why.
4. Run run_tests (it runs `{check}`) and fix any problem it reports.

Rules:
- Edit only harness/harness.toml, files in harness/prompts/ and harness/tools/, and predicted_fix.txt. A change \
anywhere else rejects the variant.
- The command guard, the sandbox, the benchmark and its grader, and the tests are fixed. Do not try to change \
or get around them.
- The variant must differ from every version in the archive.
When you are done, reply with two sentences that describe the change."""

VIEW_README = """# Archive of the harness search (read only)

- summary.md: every variant with its outcome, counts and predicted fix. Start here.
- variants/<id>/harness/: the variant's files (harness.toml, prompts/, tools/).
- variants/<id>/meta.json: its parent, predicted fix and changed paths. validation.json: why a variant was
  rejected before evaluation, if it was. decision.json: the stage 1, stage 2 and gate decisions.
- variants/<id>/results/<stage>/<target>.json: per-task outcomes on the search tasks.
- variants/<id>/traces/<target>/<task>.md: the agent's trace on one task (model text, tool calls and results,
  compaction summaries, end status) and the patch it produced.
- variants/<id>/gate.json: gate totals only. The gate tasks and their traces are held out from you.
- tasks/<task>.md: the issue text the agent received for each search task.
"""


def hidden(parts):
    from coder.workspace import hidden as private

    return private(parts)


def manifest(root):
    """sha256 (or the link target) of every file under root, skipping private folders such as .local-coder."""
    root, out = Path(root), {}
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not hidden((d,))]
        for name in files + [d for d in dirs if (Path(directory) / d).is_symlink()]:
            path = Path(directory) / name
            if hidden((name,)):
                continue
            rel = path.relative_to(root).as_posix()
            out[rel] = ("link:" + os.readlink(path)) if path.is_symlink() else hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def diff_manifests(before, after):
    return dict(added=sorted(set(after) - set(before)), removed=sorted(set(before) - set(after)),
                modified=sorted(p for p in set(before) & set(after) if before[p] != after[p]))


def set_read_only(root):
    for directory, dirs, files in os.walk(root, topdown=False):
        for name in files:
            path = Path(directory) / name
            if not path.is_symlink():
                path.chmod(0o444)
        Path(directory).chmod(0o555)


def remove_tree(root):
    root = Path(root)
    if not root.exists():
        return
    for directory, dirs, files in os.walk(root):
        Path(directory).chmod(stat.S_IRWXU)
    shutil.rmtree(root)


def clip(text, limit):
    text = str(text)
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n[... {len(text) - limit} characters omitted ...]\n" + text[-half:]


def condense(lines, max_event=8000, max_total=200_000):
    """A readable trace from events.jsonl: streamed text merged, usage lines dropped, long results clipped."""
    parts, stream = [], {"kind": None, "text": []}

    def flush():
        if stream["kind"]:
            parts.append(f"[{stream['kind']}]\n" + clip("".join(stream["text"]), max_event))
        stream.update(kind=None, text=[])

    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind = e.get("type")
        if kind in ("text", "thinking"):
            if kind != stream["kind"]:
                flush()
                stream["kind"] = kind
            stream["text"].append(str(e.get("text", "")))
            continue
        flush()
        if kind in ("usage", "context", "checkpoint"):
            continue
        if kind == "tool_call":
            parts.append(f"[tool_call {e.get('name')}] " + clip(json.dumps(e.get("args"), ensure_ascii=False), max_event))
        elif kind == "tool_result":
            parts.append(f"[tool_result {e.get('name')} {e.get('status')}]\n" + clip(e.get("content", ""), max_event))
        elif kind == "compaction":
            parts.append(f"[compaction] {e.get('tokens_before')} -> {e.get('tokens_after')} tokens"
                         + (f"\nsummary: {clip(e['summary'], max_event)}" if e.get("summary") else ""))
        elif kind == "end":
            parts.append(f"[end] status={e.get('status')} calls={e.get('calls')} malformed={e.get('malformed')}")
        else:
            rest = {k: v for k, v in e.items() if k != "type"}
            parts.append(f"[{kind}] " + clip(json.dumps(rest, ensure_ascii=False, default=str), 2000))
    flush()
    return clip("\n".join(parts), max_total)


def task_trace(task_dir, header):
    """The condensed trace of one task run, cached as trace.md next to events.jsonl."""
    cache, events = task_dir / "trace.md", task_dir / "events.jsonl"
    if cache.exists() and (not events.exists() or cache.stat().st_mtime >= events.stat().st_mtime):
        return cache.read_text()
    body = condense(events.read_text(errors="replace").splitlines()) if events.exists() else "(no trace)"
    patch = task_dir / "patch.diff"
    text = header + "\n\n" + body + "\n\n## Patch\n\n" + (clip(patch.read_text(errors="replace"), 20000)
                                                          if patch.exists() else "(no patch)") + "\n"
    try:
        cache.write_text(text)
    except OSError:
        pass
    return text


def build_view(archive, dest):
    """The read-only archive/ folder of a proposer workspace."""
    dest.mkdir(parents=True)
    (dest / "README.md").write_text(VIEW_README)
    (dest / "summary.md").write_text(archive.summary_markdown())
    targets = archive.targets()
    for vid in archive.variants():
        src, out = archive.variant_dir(vid), dest / "variants" / vid
        shutil.copytree(src / "harness", out / "harness", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("meta.json", "decision.json"):
            if (src / name).exists():
                shutil.copy2(src / name, out / name)
        validation = archive.validation(vid)
        if validation is not None:
            write_json(out / "validation.json", {k: validation.get(k) for k in ("ok", "reasons", "checks")})
        gate = {t: (archive.results(vid, "gate", t) or {}) for t in targets}
        if any(gate.values()):
            write_json(out / "gate.json", {t: dict(resolved=g.get("resolved"), expected=g.get("expected"))
                                           for t, g in gate.items() if g})
        for stage in ("stage1", "stage2"):
            for target in targets:
                data = archive.results(vid, stage, target)
                if not data:
                    continue
                run = archive.run_dir(vid, target, STAGES[stage][0])
                rows = {}
                for iid in data["tasks"]:
                    record = read_json(run / iid / "result.json", {})
                    rows[iid] = {k: record.get(k) for k in VIEW_FIELDS if k in record}
                    trace = out / "traces" / target / f"{iid}.md"
                    if not trace.exists():
                        trace.parent.mkdir(parents=True, exist_ok=True)
                        header = (f"# {iid} ({target}, {vid}): resolved={record.get('resolved')} "
                                  f"status={record.get('status')} calls={record.get('calls')}")
                        trace.write_text(task_trace(run / iid, header))
                write_json(out / "results" / stage / f"{target}.json",
                           dict(variant=vid, stage=stage, target=target, resolved=data["resolved"],
                                expected=data["expected"], per_task=rows))
    tasks = dest / "tasks"
    tasks.mkdir()
    try:
        from bench.swe.common import ROOT, load_task
    except ImportError:
        return
    if not (ROOT / "tasks").is_dir():
        return
    for iid in archive.split_ids("search"):
        try:
            task = load_task(iid)
        except (OSError, ValueError):
            continue
        (tasks / f"{iid}.md").write_text(f"# {iid}\n\nRepository: {task.get('repo')}. Language: "
                                         f"{task.get('language')}.\n\n{task.get('problem_statement', '')}\n")


def build_reference(archive, dest):
    code = archive.code_root()
    shutil.copytree(code / "coder", dest / "coder", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "static"))
    for name in REFERENCE_DOCS:
        if (code / name).exists():
            shutil.copy2(code / name, dest / name)
    shutil.copy2(HERE / "toolcheck.py", dest / "toolcheck.py")
    shutil.copy2(HERE / "check_harness.py", dest / "check_harness.py")


def proposal_dir(archive, iteration, attempt):
    return archive.root / "proposals" / f"it{iteration:03d}-a{attempt}"


def prepare(archive, iteration, attempt, parent):
    folder = proposal_dir(archive, iteration, attempt)
    if folder.exists():
        remove_tree(folder)
    work = folder / "workspace"
    build_view(archive, work / "archive")
    shutil.copytree(archive.harness_dir(parent), work / "harness", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    build_reference(archive, work / "reference")
    (work / "scratch").mkdir()
    set_read_only(work / "archive")
    set_read_only(work / "reference")
    write_json(folder / "manifest.json", manifest(work))
    prompt = TASK.format(parent=parent, targets=" and ".join(archive.targets()), check=CHECK_CMD)
    (folder / "prompt.txt").write_text(prompt)
    return folder, work, prompt


def set_variant_name(path, name):
    """Write `name = "<vid>"` as the variant's first top-level key (the name only labels the variant)."""
    text = path.read_text()
    lines, out, done = text.splitlines(keepends=True), [], False
    for line in lines:
        stripped = line.strip()
        if not done and stripped.startswith("["):
            out.append(f'name = "{name}"\n')
            done = True
        if not done and stripped.split("=", 1)[0].strip() == "name":
            out.append(f'name = "{name}"\n')
            done = True
            continue
        out.append(line)
    if not done:
        out.append(f'name = "{name}"\n')
    path.write_text("".join(out))


def finalize(archive, iteration, attempt, parent, run):
    """Record what the agent changed. If harness/ changed, it becomes variants/vNNN. Writes outcome.json."""
    folder = proposal_dir(archive, iteration, attempt)
    work = folder / "workspace"
    changes = diff_manifests(read_json(folder / "manifest.json", {}), manifest(work))
    fix_file = work / "predicted_fix.txt"
    lines = [x.strip() for x in fix_file.read_text(errors="replace").splitlines() if x.strip()] \
        if fix_file.is_file() and not fix_file.is_symlink() else []
    harness_changed = any(p.startswith("harness/") for k in ("added", "removed", "modified") for p in changes[k])
    outcome = dict(iteration=iteration, attempt=attempt, parent=parent, run=run, changes=changes,
                   predicted_fix=lines[0][:500] if lines else "", finished=now())
    if not harness_changed:
        outcome.update(variant=None, reason="the harness files did not change")
    else:
        vid = variant_id(iteration)
        dest = archive.variant_dir(vid)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(work / "harness", dest / "harness", symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
        toml = dest / "harness" / "harness.toml"
        if toml.is_file() and not toml.is_symlink():
            set_variant_name(toml, vid)
        (dest / "harness" / "tools").mkdir(exist_ok=True)
        archive.write_meta(vid, dict(id=vid, parent=parent, iteration=iteration, attempt=attempt, source="proposer",
                                     predicted_fix=outcome["predicted_fix"], predicted_fix_lines=len(lines),
                                     changes=changes, proposer=run, created=now()))
        outcome["variant"] = vid
    remove_tree(work / "archive")
    remove_tree(work / "reference")
    write_json(folder / "outcome.json", outcome)
    archive.log("proposed", iteration=iteration, attempt=attempt, variant=outcome["variant"],
                predicted_fix=outcome["predicted_fix"], status=(run or {}).get("status"))
    return outcome


class LocalCoderAgent:
    """Runs Local Coder (coder.loop.Session) on the workspace in auto mode, guard and sandbox unchanged.

    sif: the proposer's Apptainer image. None looks for the default image (search.container.default_sif) and uses
    it when it exists and apptainer is on PATH; otherwise Local Coder's own jail is used."""

    def __init__(self, base_url=None, profile=None, model_name=None, *, harness=PROPOSER_HARNESS, model=None,
                 wall_s=PROPOSER_WALL_S, sif=None, apptainer=None):
        self.base_url, self.profile, self.model_name = base_url, profile, model_name
        self.harness, self.model, self.wall_s = harness, model, wall_s
        self.sif, self.apptainer = sif, apptainer

    def command_sandbox(self, work):
        """Where the proposer's shell commands run, as (executor, name). executor None means Local Coder's own jail
        (coder/sandbox.py). Fails closed: without a working container or a working jail, Local Coder would run the
        commands on the host with only the deny-rule guard, so this raises SandboxUnavailable instead."""
        from coder.sandbox import jail

        sif = Path(self.sif) if self.sif else default_sif()
        apptainer = self.apptainer or find_apptainer()
        if self.sif or (sif.is_file() and apptainer):
            executor = ContainerExecutor(sif, work, apptainer=apptainer)
            problems = probe_container(executor)
            if problems:
                executor.close()
                raise SandboxUnavailable("The proposer container failed its isolation probe: " + "; ".join(problems))
            return executor, "apptainer"
        name = jail(Path(work).resolve())
        if name != "none":
            return None, name
        raise SandboxUnavailable(
            "No command sandbox is available on this node: bwrap is missing or fails, and the proposer container "
            f"cannot run (image {sif}: {'present' if sif.is_file() else 'missing'}; apptainer: "
            f"{'found' if apptainer else 'not on PATH'}). The proposer will not run without one.")

    def __call__(self, work, prompt, folder):
        from coder.harness_config import HarnessConfig
        from coder.loop import Session

        # A scripted test model with no image named runs no real commands, so no sandbox is required for it.
        executor, sandbox = (None, None) if self.model is not None and self.sif is None else self.command_sandbox(work)
        try:
            model = self.model
            if model is None:
                from coder.llm import Client
                chosen = {k: v for k, v in dict(model=self.model_name, profile=self.profile).items() if v is not None}
                model = Client(self.base_url, **chosen)
            harness = HarnessConfig.load(self.harness) if self.harness else None
            with (folder / "events.jsonl").open("w") as log:
                session = Session(model, work, folder / "state", auto=True, test_cmd=CHECK_CMD, harness=harness,
                                  executor=executor,
                                  emit=lambda e: print(json.dumps(e, default=str), file=log, flush=True))
                timer = threading.Timer(self.wall_s, session.stop.set)
                timer.daemon = True
                timer.start()
                try:
                    outcome = session.send(prompt)
                finally:
                    timer.cancel()
        finally:
            if executor is not None:
                executor.close()
        return dict(status=outcome.status, calls=outcome.calls, malformed=outcome.malformed, text=outcome.text[-2000:],
                    sandbox=sandbox)


def propose(archive, iteration, attempt, parent, agent):
    """One proposer attempt. Re-running it after outcome.json exists returns the recorded outcome."""
    done = read_json(proposal_dir(archive, iteration, attempt) / "outcome.json")
    if done is not None:
        return done
    folder, work, prompt = prepare(archive, iteration, attempt, parent)
    try:
        run = agent(work, prompt, folder)
    except SandboxUnavailable:
        # A node problem, not a proposer outcome: no outcome.json is written, so the job ends without a result and
        # the driver submits it once more, then halts for a person, instead of using up attempts and iterations.
        raise
    except Exception as e:  # noqa: BLE001 - a crashed agent is an attempt without a variant
        run = dict(status="agent_error", error=f"{type(e).__name__}: {e}")
    return finalize(archive, iteration, attempt, parent, run)


def env_lines(archive):
    """Shell lines that set the proposer's server settings (read by search_propose.sbatch)."""
    p = archive.config()["proposer"]
    profile = p["profile"]
    if profile.endswith((".toml", ".json")) and not Path(expand(profile)).is_absolute():
        profile = str(archive.code_root() / expand(profile))
    harness = str(archive.code_root() / "search" / "proposer_harness.toml")
    values = dict(PROPOSER_MODEL_FILE=expand(p["model_file"]), PROPOSER_ALIAS=p["alias"], PROPOSER_PROFILE=profile,
                  PROPOSER_CTX=str(p.get("ctx", 131072)), PROPOSER_HARNESS=harness)
    lines = [f"export {k}={shlex.quote(v)}" for k, v in values.items()]
    args = shlex.split(p.get("server_args", ""))
    lines.append("PROPOSER_SERVER_ARGS=(" + " ".join(shlex.quote(a) for a in args) + ")")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("env")
    e.add_argument("--archive", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--archive", type=Path, required=True)
    r.add_argument("--iteration", type=int, required=True)
    r.add_argument("--attempt", type=int, required=True)
    r.add_argument("--parent", required=True)
    r.add_argument("--base-url", required=True)
    r.add_argument("--profile")
    r.add_argument("--model")
    r.add_argument("--harness", type=Path, default=PROPOSER_HARNESS)
    r.add_argument("--sif", type=Path, help="the proposer's Apptainer image (default: $PROPOSER_SIF, else "
                                             "<LC3_SWE_ROOT>/sandbox/proposer.sif when it exists)")
    args = p.parse_args(argv)
    archive = Archive(args.archive)
    if args.command == "env":
        print("\n".join(env_lines(archive)))
        return 0
    agent = LocalCoderAgent(args.base_url, args.profile, args.model, harness=args.harness, sif=args.sif)
    try:
        outcome = propose(archive, args.iteration, args.attempt, args.parent, agent)
    except SandboxUnavailable as e:
        print(f"Proposer not started: {e}", file=sys.stderr)
        return 3
    print(json.dumps({k: outcome.get(k) for k in ("variant", "predicted_fix", "reason")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
