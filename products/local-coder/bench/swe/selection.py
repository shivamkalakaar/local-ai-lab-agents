"""Fetch the public datasets, rank candidate tasks per split and language, and write the task folders.

  python -m bench.swe.selection fetch          # parquet files pinned to the current HF revisions -> ROOT/data
  python -m bench.swe.selection select         # ROOT/candidates.jsonl (every ranked candidate, wave 1 marked)
  python -m bench.swe.selection materialize [--wave 2] [--ids FILE] [--force]   # ROOT/tasks/<id>/ (task.json + Harbor files)

No Hugging Face token: every source is public. Needs pyarrow and pandas (the FarmShare venv lc3/swe/.venv).
Rules (LC3-b design, approved 2026-12-20): SWE-rebench V2.1, Python + Go + TS + JS + Rust, the 12 SWE-bench repos,
Exercism, the dailycodingproblem puzzle repo, weak_f2p tasks and repos shared with SWE-bench Multilingual,
Multi-SWE-bench or SWE-PolyBench excluded. Test = newest tasks (<= 3 per repo); search and gate = seeded draws from
2023-01 up to the month before the test cutoff (<= 2 per repo); the three splits share no repos. A fifth split,
"fresh", holds the nebius/SWE-rebench-leaderboard tasks from 2026-03 on (Python, after every stated model cutoff).
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

from .common import (DATASETS, FIRST_WAVE, FRESH_START, HARBOR_FILES, HF, LANGS, PUZZLE_REPOS, QUOTA, ROOT, SEED,
                     SG_REPO_CAP, SG_START, SPLIT_NAMES, SWEBENCH_REPOS, TEMPLATES, TEST_REPO_CAP, TEST_RESERVE,
                     pull_ref, read_jsonl, task_dir, write_json)

UA = {"User-Agent": "lc3b-swe-selection"}


def http(url, attempts=4):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as response:
                return response.read()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(3 * (attempt + 1))


def revision(dataset):
    return json.loads(http(f"{HF}/api/datasets/{dataset}"))["sha"]


def fetch(root=ROOT):
    data = Path(root) / "data"
    data.mkdir(parents=True, exist_ok=True)
    sources = {}

    def get(key, dataset, rev, path, name):
        blob = http(f"{HF}/datasets/{dataset}/resolve/{rev}/{path}")
        (data / name).write_bytes(blob)
        sources[key] = dict(dataset=dataset, revision=rev, path=path, sha256=hashlib.sha256(blob).hexdigest())

    rev = revision(DATASETS["v21"])
    for i in range(6):
        get(f"v21_{i}", DATASETS["v21"], rev, f"data/train-0000{i}-of-00006.parquet", f"v21-{i}.parquet")
    rev = revision(DATASETS["leaderboard"])
    get("leaderboard", DATASETS["leaderboard"], rev, "data/test-00000-of-00001.parquet", "leaderboard.parquet")
    sources["harbor"] = dict(dataset=DATASETS["harbor"], revision=revision(DATASETS["harbor"]))
    for key in ("multilingual", "polybench"):  # the Hub's parquet conversion of the test split
        url = f"{HF}/api/datasets/{DATASETS[key]}/parquet/default/test/0.parquet"
        blob = http(url)
        (data / f"{key}.parquet").write_bytes(blob)
        sources[key] = dict(dataset=DATASETS[key], url=url, revision=revision(DATASETS[key]),
                            sha256=hashlib.sha256(blob).hexdigest())
    rev = revision(DATASETS["multi_swe_bench"])
    repos = []
    for lang in ("c", "cpp", "go", "java", "js", "kotlin", "python", "rust", "ts"):
        listing = json.loads(http(f"{HF}/api/datasets/{DATASETS['multi_swe_bench']}/tree/{rev}/{lang}"))
        repos += [re.sub(r"_dataset\.jsonl$", "", x["path"].split("/")[-1]).replace("__", "/")
                  for x in listing if x["path"].endswith("_dataset.jsonl")]
    (data / "multi_swe_bench_repos.txt").write_text("\n".join(sorted(repos)) + "\n")
    sources["multi_swe_bench"] = dict(dataset=DATASETS["multi_swe_bench"], revision=rev, repos=len(repos))
    write_json(data / "sources.json", sources)
    return sources


def benchmark_repos(data):
    import pyarrow.parquet as pq
    repos = set()
    for key in ("multilingual", "polybench"):
        repos |= set(pq.read_table(data / f"{key}.parquet", columns=["repo"]).column("repo").to_pylist())
    repos |= set((data / "multi_swe_bench_repos.txt").read_text().split())
    return {r.lower() for r in repos}


def load_v21(data):
    import pandas as pd
    import pyarrow.parquet as pq
    cols = ["instance_id", "repo", "language", "created_at", "image_name", "quality_flags", "tags"]
    t = pd.concat([pq.read_table(data / f"v21-{i}.parquet", columns=cols).to_pandas() for i in range(6)])
    t["dt"] = pd.to_datetime(t.created_at)
    t["rl"] = t.repo.str.lower()
    return t.reset_index(drop=True)


def exclusions(t, bench):
    return {
        "swebench_repo": t.rl.isin(SWEBENCH_REPOS),
        "exercism_repo": t.rl.str.startswith("exercism/"),
        "puzzle_repo": t.rl.isin(PUZZLE_REPOS),
        "weak_f2p": t.quality_flags.apply(lambda q: "weak_f2p" in list(q)) if "quality_flags" in t else False,
        "multilingual_benchmark_repo": t.rl.isin(bench),
    }


def capped(rows, cap, limit=None):
    out, per = [], {}
    for r in rows:
        if per.get(r["rl"], 0) < cap:
            out.append(r)
            per[r["rl"]] = per.get(r["rl"], 0) + 1
            if limit and len(out) >= limit:
                break
    return out


def select(root=ROOT):
    import numpy as np
    import pandas as pd
    data = Path(root) / "data"
    bench = benchmark_repos(data)
    t = load_v21(data)
    drop = exclusions(t, bench)
    mask = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in drop.values()])
    report = {"v21_rows": len(t), "excluded": {k: int(np.asarray(m, dtype=bool)[t.language.isin(LANGS)].sum())
                                               for k, m in drop.items()}}
    pool = t[t.language.isin(LANGS) & ~mask]
    report["pool"] = {k: int(v) for k, v in pool.language.value_counts().items()}
    rng = np.random.default_rng(SEED)
    cands = []
    for lang in LANGS:
        q = dict(zip(SPLIT_NAMES, QUOTA[lang]))
        p = pool[pool.language == lang].sort_values(["dt", "instance_id"], ascending=[False, True])
        rows = p.to_dict("records")
        test = capped(rows, TEST_REPO_CAP)
        reserve = test[: math.ceil(TEST_RESERVE * q["test"])]
        month = pd.Timestamp(min(r["dt"] for r in reserve)).to_period("M").start_time
        test = [r for r in test if r["dt"] >= month]  # whole months only
        banned = {r["rl"] for r in test}
        older = p[(p.dt < month) & (p.dt >= SG_START) & ~p.rl.isin(banned)]
        repos = sorted(older.rl.unique())
        repos = [repos[i] for i in rng.permutation(len(repos))]
        gate_repos = {r for i, r in enumerate(repos) if i % 7 in (0, 1, 2)}  # about 3/7 of repos: 60 of 140 slots
        shuffled = older.iloc[rng.permutation(len(older))].to_dict("records")
        splits = {"test": test,
                  "gate": capped([r for r in shuffled if r["rl"] in gate_repos], SG_REPO_CAP),
                  "search": capped([r for r in shuffled if r["rl"] not in gate_repos], SG_REPO_CAP)}
        report.setdefault("test_months", {})[lang] = dict(start=str(month.date()), newest=str(rows[0]["dt"].date()))
        for split, rs in splits.items():
            wave1 = math.ceil(FIRST_WAVE * q[split])
            report.setdefault("available", {})[f"{lang}/{split}"] = len(rs)
            for rank, r in enumerate(rs):
                cands.append(dict(instance_id=r["instance_id"], source="v2.1", language=lang, split=split, rank=rank,
                                  wave=1 if rank < wave1 else 2, repo=r["repo"], created_at=str(r["dt"]),
                                  image=r["image_name"]))
    # fresh: nebius/SWE-rebench-leaderboard, 2026-03 onward, same repo exclusions
    import pyarrow.parquet as pq
    lb = pq.read_table(data / "leaderboard.parquet").to_pandas()
    lb = lb[lb.created_at >= FRESH_START].copy()
    lb["rl"] = lb.repo.str.lower()
    lb["quality_flags"] = [[] for _ in range(len(lb))]
    ld = exclusions(lb, bench)
    lmask = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in ld.values()])
    report["fresh"] = {"rows": len(lb), "excluded": {k: int(np.asarray(m, dtype=bool).sum()) for k, m in ld.items()}}
    lb = lb[~lmask].sort_values(["created_at", "instance_id"], ascending=[False, True])
    for rank, r in enumerate(lb.to_dict("records")):
        cands.append(dict(instance_id=r["instance_id"], source="leaderboard", language="python", split="fresh",
                          rank=rank, wave=1, repo=r["repo"], created_at=str(r["created_at"]), image=r["docker_image"]))
    report["fresh"]["kept"] = int(len(lb))
    out = Path(root) / "candidates.jsonl"
    out.write_text("".join(json.dumps(c) + "\n" for c in cands))
    write_json(Path(root) / "selection_report.json", report)
    return cands, report


# ---- task folders ---------------------------------------------------------------------------------------------

def hub_digest(image):
    """Resolve a Docker Hub tag to its digest through the Hub API (not a registry pull)."""
    repo, _, tag = image.removeprefix("docker.io/").partition(":")
    ns, name = repo.split("/")
    info = json.loads(http(f"https://hub.docker.com/v2/namespaces/{ns}/repositories/{name}/tags/{tag or 'latest'}"))
    return f"docker.io/{ns}/{name}:{tag or 'latest'}@{info['digest']}", info.get("full_size")


def patch_files(patch):
    files = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+?) b/(.+)$", line)
            if m:
                for f in m.groups():
                    if f not in files:
                        files.append(f)
    return files


def render(template, **fields):
    text = (TEMPLATES / template).read_text()
    for key, value in fields.items():
        text = text.replace(f"@@{key}@@", value)
    assert "@@" not in text, template
    return text


def shell_words(items):
    import shlex
    return " ".join(shlex.quote(i) for i in items)


def materialize_v21(row, cand, folder, harbor_rev):
    def one(path):
        blob = http(f"{HF}/datasets/{DATASETS['harbor']}/resolve/{harbor_rev}/tasks/{cand['instance_id']}/{path}")
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(blob)
    for path in HARBOR_FILES:
        one(path)
    return dict(workdir=row["workdir"], env={e["name"]: e["value"] for e in row["env"]},
                test_env={e["name"]: e["value"] for e in row["test_env"]}, test_files=list(row["test_files"]),
                image=row["image_name"], shell_prelude="", base_commit=row["base_commit"],
                problem_statement=row["problem_statement"], quality_flags=list(row["quality_flags"]),
                license=row["license"], test_cmd=row["install_config"]["test_cmd"],
                log_parser=row["install_config"]["log_parser"])


# Batch 001 showed the leaderboard images have no /opt/miniconda3: activate a testbed conda env only if one exists,
# else use the image's own PATH (to be confirmed on a real image; see the LC3-b status).
PRELUDE = ('for a in /opt/miniconda3/bin/activate /opt/conda/bin/activate; do '
           'if [ -f "$a" ]; then source "$a" && conda activate testbed || exit 1; break; fi; done')


def materialize_leaderboard(row, cand, folder, pinned=None):
    # On a --force re-render keep the digest already pinned (and built): the :latest tag may have moved since.
    image, size = (pinned, None) if pinned else hub_digest(row["docker_image"])
    ic = row["install_config"]
    workdir = "/testbed"
    test_files = patch_files(row["test_patch"])
    cmd = f"{PRELUDE} && {ic['test_cmd']}"
    (folder / "tests").mkdir(parents=True, exist_ok=True)
    (folder / "solution").mkdir(parents=True, exist_ok=True)
    (folder / "tests/test.sh").write_text(render("test.sh.tmpl", WORKDIR=workdir, TEST_FILES=shell_words(test_files),
                                                 TEST_CMD=cmd))
    (folder / "solution/solve.sh").write_text(render("solve.sh.tmpl", WORKDIR=workdir))
    (folder / "tests/test.patch").write_text(row["test_patch"])
    (folder / "solution/gold.patch").write_text(row["patch"])
    (folder / "tests/grade.py").write_text((TEMPLATES / "grade_pytest.py").read_text())
    (folder / "tests/config.json").write_text(json.dumps({"FAIL_TO_PASS": list(row["FAIL_TO_PASS"]),
                                                          "PASS_TO_PASS": list(row["PASS_TO_PASS"])}, indent=1))
    (folder / "instruction.md").write_text(row["problem_statement"])
    assert ic["log_parser"] == "parse_log_pytest", ic["log_parser"]
    return dict(workdir=workdir, env={}, test_env={}, test_files=test_files, image=image, compressed_bytes=size,
                shell_prelude=PRELUDE, base_commit=row["base_commit"], problem_statement=row["problem_statement"],
                quality_flags=[], license=row.get("license_name"), test_cmd=cmd, log_parser=ic["log_parser"])


def materialize(root=ROOT, wave=1, ids=None, force=False):
    import pyarrow.parquet as pq
    data = Path(root) / "data"
    sources = json.loads((data / "sources.json").read_text())
    cands = [c for c in read_jsonl(Path(root) / "candidates.jsonl")
             if (ids is not None and c["instance_id"] in ids) or (ids is None and c["wave"] <= wave)]
    want = {c["instance_id"]: c for c in cands}
    rows = {}
    for i in range(6):
        tbl = pq.read_table(data / f"v21-{i}.parquet").to_pandas()
        tbl = tbl[tbl.instance_id.isin(want)]
        rows.update({r["instance_id"]: r for r in tbl.to_dict("records")})
    lb = pq.read_table(data / "leaderboard.parquet").to_pandas()
    rows.update({r["instance_id"]: r for r in lb[lb.instance_id.isin(want)].to_dict("records")})

    def work(cand):
        folder = task_dir(cand["instance_id"], root)
        if (folder / "task.json").exists() and not force:
            return cand["instance_id"], "exists"
        old = json.loads((folder / "task.json").read_text()) if (folder / "task.json").exists() else {}
        folder.mkdir(parents=True, exist_ok=True)
        row = rows[cand["instance_id"]]
        if cand["source"] == "v2.1":
            extra = materialize_v21(row, cand, folder, sources["harbor"]["revision"])
        else:
            extra = materialize_leaderboard(row, cand, folder, old.get("image"))
        record = dict(instance_id=cand["instance_id"], source=cand["source"], language=cand["language"],
                      split=cand["split"], rank=cand["rank"], repo=cand["repo"], created_at=cand["created_at"], **extra)
        if old.get("compressed_bytes") and not record.get("compressed_bytes"):
            record["compressed_bytes"] = old["compressed_bytes"]
        record["pull"] = pull_ref(record["image"])
        write_json(folder / "task.json", record)
        return cand["instance_id"], "ok"

    done = {}
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for future in concurrent.futures.as_completed([pool.submit(work, c) for c in cands]):
            try:
                iid, status = future.result()
            except Exception as error:  # recorded, not fatal: the task is simply not built
                iid, status = "?", f"error: {error}"
            done[iid] = status
    bad = {k: v for k, v in done.items() if v not in ("ok", "exists")}
    print(f"materialized {sum(v == 'ok' for v in done.values())}, existing {sum(v == 'exists' for v in done.values())},"
          f" errors {len(bad)}", file=sys.stderr)
    for k, v in bad.items():
        print(f"  {k}: {v}", file=sys.stderr)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch", "select", "materialize"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--wave", type=int, default=1)
    parser.add_argument("--ids", type=Path, help="file of instance ids to materialize (overrides --wave)")
    parser.add_argument("--force", action="store_true", help="rewrite task folders that already exist")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        print(json.dumps(fetch(args.root), indent=1))
    elif args.command == "select":
        _, report = select(args.root)
        print(json.dumps(report, indent=1, default=str))
    else:
        ids = set(args.ids.read_text().split()) if args.ids else None
        materialize(args.root, args.wave, ids, args.force)


if __name__ == "__main__":
    main()
