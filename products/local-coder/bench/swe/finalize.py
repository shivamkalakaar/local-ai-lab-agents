"""Freeze the splits from the build and validation records.

  python -m bench.swe.finalize [--out bench/swe/splits]

Per (split, language), the first `quota` candidates in rank order whose image built and whose validation verdict is
`ok` are kept. Fresh (leaderboard) tasks have no quota: every valid one is kept. Writes, in --out:
  search.txt, gate.txt, test.txt, fresh.txt   instance ids, one per line, in language then rank order
  manifest.jsonl                              per kept task: split, language, repo, date, image digest, SIF and task-file sha256
  dropped.tsv                                 every tried candidate that was not kept, with the reason
  SHA256SUMS                                  sha256 of the files above (check with `sha256sum -c SHA256SUMS`)
If a stratum is short, the next untried candidates are written to ROOT/batches/refill-<n>.txt (1.3x the shortfall,
plus one) and nothing is frozen until a rerun finds every quota filled (or --allow-short is given).
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from .common import FIRST_WAVE, LANGS, QUOTA, ROOT, SPLIT_NAMES, SPLITS, read_jsonl, task_dir, write_json

TASK_FILES = ("tests/test.sh", "tests/test.patch", "tests/grade.py", "tests/config.json", "solution/gold.patch",
              "solution/solve.sh", "instruction.md")


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def status(cand, root):
    """(state, reason): state is 'ok', 'failed' (a final drop) or 'untried'."""
    iid = cand["instance_id"]
    if not (task_dir(iid, root) / "task.json").exists():
        return "untried", "not_materialized"
    build = Path(root) / "builds" / f"{iid}.json"
    if not build.exists():
        return "untried", "not_built"
    b = json.loads(build.read_text())
    if not b.get("ok"):
        return "failed", "build: " + b.get("error", "?").split(":")[0][:60]
    val = Path(root) / "validation" / f"{iid}.json"
    if not val.exists():
        return "untried", "not_validated"
    v = json.loads(val.read_text())["verdict"]
    return ("ok", "ok") if v == "ok" else ("failed", "validation: " + v[:80] + cause(iid, root, v))


NETWORK = re.compile(r"Could not resolve|name resolution|dial tcp: lookup|getaddrinfo|ENOTFOUND|EAI_AGAIN|"
                     r"Network is unreachable|Temporary failure in name")


def cause(iid, root, verdict):
    """A short likely cause for a gold failure, read from the first gold run's logs (for the drop report only)."""
    if not verdict.startswith("gold_"):
        return ""
    run = Path(root) / "validation" / iid / "gold1"
    out = (run / "test.out").read_text(errors="replace") if (run / "test.out").exists() else ""
    log = (run / "test_output.log").read_text(errors="replace") if (run / "test_output.log").exists() else ""
    if "test_cmd exit code: 124" in out:
        return " (test timeout)"
    if NETWORK.search(log):
        return " (needs network)"
    return ""


def plan(cands, root):
    """Pick the kept tasks per stratum; return (kept, dropped, short, pending)."""
    kept, dropped, short, pending = {}, [], {}, {}
    strata = {}
    for c in cands:
        strata.setdefault((c["split"], c["language"]), []).append(c)
    for (split, lang), rows in sorted(strata.items()):
        rows.sort(key=lambda c: c["rank"])
        quota = None if split == "fresh" else dict(zip(SPLIT_NAMES, QUOTA[lang]))[split]
        take, waiting, untried = [], [], []
        for c in rows:
            state, reason = status(c, root)
            full = quota is not None and len(take) >= quota
            if state == "failed":
                dropped.append(dict(c, reason=reason))  # every tried candidate that failed, even past the quota
            elif full:
                continue  # valid or untried spares past the quota stay unused
            elif state == "ok":
                take.append(c)
            elif reason == "not_materialized":
                untried.append(c)
            else:
                waiting.append(c)  # built or being built, not yet validated: neither kept nor replaced
        kept[(split, lang)] = take
        if waiting:
            pending[(split, lang)] = [c["instance_id"] for c in waiting]
        if quota is not None and len(take) + len(waiting) < quota:
            need = quota - len(take) - len(waiting)
            short[(split, lang)] = dict(need=need, refill=[c["instance_id"] for c in
                                                           untried[: math.ceil(FIRST_WAVE * need) + 1]])
    return kept, dropped, short, pending


def manifest_row(c, root):
    task = json.loads((task_dir(c["instance_id"], root) / "task.json").read_text())
    build = json.loads((Path(root) / "builds" / f"{c['instance_id']}.json").read_text())
    folder = task_dir(c["instance_id"], root)
    return dict(instance_id=c["instance_id"], split=c["split"], language=c["language"], source=task["source"],
                repo=task["repo"], created_at=task["created_at"], image=task["image"], base_commit=task["base_commit"],
                sif_sha256=build["sif_sha256"], sif_bytes=build["sif_bytes"], pruned=build.get("pruned", False),
                task_files_sha256=digest([folder / f for f in TASK_FILES]), license=task.get("license"))


def write_splits(kept, dropped, root, out):
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for split in (*SPLIT_NAMES, "fresh"):
        ids = [c["instance_id"] for lang in LANGS for c in kept.get((split, lang), [])]
        (out / f"{split}.txt").write_text("".join(i + "\n" for i in ids))
        names.append(f"{split}.txt")
    rows = [manifest_row(c, root) for split in (*SPLIT_NAMES, "fresh") for lang in LANGS
            for c in kept.get((split, lang), [])]
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    lines = ["instance_id\tsplit\tlanguage\trank\treason"]
    lines += [f"{d['instance_id']}\t{d['split']}\t{d['language']}\t{d['rank']}\t{d['reason']}"
              for d in sorted(dropped, key=lambda d: (d["split"], d["language"], d["rank"]))]
    (out / "dropped.tsv").write_text("\n".join(lines) + "\n")
    names += ["manifest.jsonl", "dropped.tsv"]
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names)
    (out / "SHA256SUMS").write_text(sums)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=SPLITS)
    p.add_argument("--allow-short", action="store_true", help="freeze even if some quota is not filled")
    args = p.parse_args(argv)
    cands = read_jsonl(args.root / "candidates.jsonl")
    kept, dropped, short, pending = plan(cands, args.root)
    counts = {f"{s}/{l}": len(v) for (s, l), v in kept.items()}
    reasons = {}
    for d in dropped:
        reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
    report = dict(kept=counts, dropped=reasons, pending={f"{s}/{l}": len(v) for (s, l), v in pending.items()},
                  short={f"{s}/{l}": v["need"] for (s, l), v in short.items()})
    print(json.dumps(report, indent=1))
    if short:
        refill = [i for v in short.values() for i in v["refill"]]
        batches = args.root / "batches"
        batches.mkdir(parents=True, exist_ok=True)
        path = batches / f"refill-{len(list(batches.glob('refill-*.txt'))) + 1:02d}.txt"
        path.write_text("".join(i + "\n" for i in refill))
        print(f"short strata; {len(refill)} refill ids -> {path}")
    if (short or pending) and not args.allow_short:
        print("not frozen: rerun when the refill and pending tasks are validated")
        return report
    rows = write_splits(kept, dropped, args.root, args.out)
    write_json(args.root / "finalize_report.json", dict(report, frozen=len(rows)))
    print(f"frozen {len(rows)} tasks -> {args.out}")
    return report


if __name__ == "__main__":
    main()
