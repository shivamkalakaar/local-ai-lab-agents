"""Build task SIFs from the pinned Docker Hub images, at most 90 pulls per hour, and check git hygiene.

  python -m bench.swe.build --wave 1 [--workers 3] [--batch 40] [--submit-validation]

Runs inside one CPU Slurm job (build.sbatch). For each task in build order (rank-interleaved across strata, so
every split and language fills early): pull by name@digest into a node-local cache, `apptainer build` the SIF,
unpack it, and check the repo's git state with the host's git. History after base_commit is pruned when present
(refs, tags, remotes, stash, reflog and unreachable objects), and the SIF is then rebuilt from the pruned sandbox.
Every 40 finished builds, a validation array for that batch is submitted (validate.sbatch).
Pull log: ROOT/pulls.log (one UNIX time per pull), read at start so the hourly limit also holds across jobs.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .common import ROOT, load_task, read_jsonl, write_json

PULLS_PER_HOUR = 90
WINDOW = 3600.0


class Limiter:
    def __init__(self, log, per_hour=PULLS_PER_HOUR):
        self.log, self.per_hour, self.lock = Path(log), per_hour, threading.Lock()
        self.times = [float(x) for x in self.log.read_text().split()] if self.log.exists() else []

    def acquire(self):
        while True:
            with self.lock:
                now = time.time()
                recent = [t for t in self.times if now - t < WINDOW]
                if len(recent) < self.per_hour:
                    self.times.append(now)
                    with self.log.open("a") as fh:
                        fh.write(f"{now:.1f}\n")
                    return
                wait = WINDOW - (now - min(recent)) + 1
            time.sleep(min(wait, 60))


def git(repo, *args):
    r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f"ERR:{r.stderr.strip()[:200]}"


def hygiene(repo, base):
    out = dict(head=git(repo, "rev-parse", "HEAD"), base=base)
    out["head_is_base"] = out["head"] == base
    out["refs"] = len([x for x in git(repo, "for-each-ref", "--format=%(refname)").splitlines() if x])
    out["remotes"] = len([x for x in git(repo, "remote").splitlines() if x])
    out["commits_after_base"] = int(git(repo, "rev-list", "--count", "--all", "--not", base) or 0) \
        if not git(repo, "rev-list", "--count", "--all", "--not", base).startswith("ERR") else -1
    out["reflog"] = len([x for x in git(repo, "reflog", "--all").splitlines() if x and not x.startswith("ERR")])
    fsck = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "fsck", "--unreachable", "--no-reflogs",
                           "--no-progress"], capture_output=True, text=True, timeout=900)
    out["unreachable_commits"] = sum(1 for line in fsck.stdout.splitlines() if line.startswith("unreachable commit"))
    out["clean"] = (out["head_is_base"] and out["refs"] == 0 and out["remotes"] == 0 and out["commits_after_base"] == 0
                    and out["reflog"] == 0 and out["unreachable_commits"] == 0)
    return out


def prune(repo):
    """Keep only HEAD's history: detach, delete every ref, expire reflogs, drop unreachable objects."""
    run = lambda *a: subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *a], capture_output=True, text=True)
    run("checkout", "-q", "--detach")
    for ref in run("for-each-ref", "--format=%(refname)").stdout.split():
        run("update-ref", "-d", ref)
    for name in run("remote").stdout.split():
        run("remote", "remove", name)
    for f in ("ORIG_HEAD", "FETCH_HEAD", "MERGE_HEAD", "packed-refs"):
        (Path(repo) / ".git" / f).unlink(missing_ok=True)
    run("reflog", "expire", "--expire=now", "--all")
    shutil.rmtree(Path(repo) / ".git/logs", ignore_errors=True)
    run("gc", "--prune=now", "--quiet")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def build_one(task, root, local, limiter, apptainer="apptainer"):
    iid = task["instance_id"]
    rec_path = root / "builds" / f"{iid}.json"
    sif = root / "sif" / f"{iid}.sif"
    if rec_path.exists() and json.loads(rec_path.read_text()).get("ok") and sif.exists():
        return json.loads(rec_path.read_text())
    work = Path(tempfile.mkdtemp(prefix=f"b-{iid[:40]}-", dir=local))
    env = dict(os.environ, APPTAINER_CACHEDIR=str(work / "cache"), APPTAINER_TMPDIR=str(work / "tmp"))
    (work / "cache").mkdir()
    (work / "tmp").mkdir()
    rec = dict(instance_id=iid, pull=task["pull"], image=task["image"], ok=False, node=os.uname().nodename)
    try:
        limiter.acquire()
        t0 = time.monotonic()
        tmp_sif = work / "image.sif"
        r = subprocess.run([apptainer, "build", "--force", str(tmp_sif), f"docker://{task['pull']}"], env=env,
                           capture_output=True, text=True, timeout=3600)
        rec["build_s"] = round(time.monotonic() - t0, 1)
        if r.returncode:
            rec["error"] = "build_failed: " + (r.stderr or r.stdout)[-600:]
            return rec
        rec["layers_bytes"] = sum(f.stat().st_size for f in (work / "cache").rglob("*") if f.is_file())
        shutil.rmtree(work / "cache", ignore_errors=True)
        rootfs = work / "rootfs"
        t0 = time.monotonic()
        r = subprocess.run([apptainer, "build", "--sandbox", str(rootfs), str(tmp_sif)], env=env, capture_output=True,
                           text=True, timeout=1800)
        rec["unpack_s"] = round(time.monotonic() - t0, 1)
        if r.returncode:
            rec["error"] = "unpack_failed: " + (r.stderr or r.stdout)[-600:]
            return rec
        rec["sandbox_bytes"] = int(subprocess.run(["du", "-sb", str(rootfs)], capture_output=True, text=True)
                                   .stdout.split()[0])
        repo = rootfs / task["workdir"].lstrip("/")
        if not (repo / ".git").exists():
            rec["error"] = f"no_git_repo_at_{task['workdir']}"
            return rec
        rec["git"] = hygiene(repo, task["base_commit"])
        if not rec["git"]["head_is_base"]:
            rec["error"] = "head_not_base"
            return rec
        rec["pruned"] = False
        if not rec["git"]["clean"]:
            prune(repo)
            rec["git_after_prune"] = after = hygiene(repo, task["base_commit"])
            if not after["clean"]:
                rec["error"] = "prune_failed"
                return rec
            r = subprocess.run([apptainer, "build", "--force", str(tmp_sif), str(rootfs)], env=env, capture_output=True,
                               text=True, timeout=3600)
            if r.returncode:
                rec["error"] = "rebuild_failed: " + (r.stderr or r.stdout)[-600:]
                return rec
            rec["pruned"] = True
        sif.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_sif), str(sif))
        rec.update(ok=True, sif_bytes=sif.stat().st_size, sif_sha256=sha256(sif))
        return rec
    except Exception as error:  # recorded per task; the job continues
        rec["error"] = f"exception: {error}"
        return rec
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(work)], capture_output=True)
        shutil.rmtree(work, ignore_errors=True)
        write_json(rec_path, rec)


def build_order(cands, wave):
    picked = [c for c in cands if c["wave"] <= wave]
    order = {"test": 0, "fresh": 1, "search": 2, "gate": 3}
    return sorted(picked, key=lambda c: (c["rank"], order[c["split"]], c["language"]))


def own_jobs():
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-r", "-o", "%j"], capture_output=True, text=True)
    return sum(1 for name in r.stdout.split() if name.startswith("lc3b-"))


def submit_validation(root, batch_ids, index, code, max_jobs=20):
    path = root / "batches" / f"batch-{index:03d}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(batch_ids) + "\n")
    n = math.ceil(len(batch_ids) / 10)
    while own_jobs() + n > max_jobs:
        time.sleep(60)
    r = subprocess.run(["sbatch", "--parsable", f"--array=1-{n}", str(code / "bench/swe/validate.sbatch"), str(path)],
                       capture_output=True, text=True)
    line = f"{time.strftime('%F %T')} batch {index:03d} ({len(batch_ids)} tasks) -> {r.stdout.strip() or r.stderr.strip()}"
    with (root / "batches" / "submitted.log").open("a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--wave", type=int, default=1)
    p.add_argument("--ids", type=Path, help="build only these instance ids (one per line)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--submit-validation", action="store_true")
    p.add_argument("--local", default=os.environ.get("TMPDIR", "/tmp"))
    args = p.parse_args(argv)
    root, code = args.root, Path(__file__).resolve().parents[2]
    cands = read_jsonl(root / "candidates.jsonl")
    if args.ids:
        want = set(args.ids.read_text().split())
        todo = [c for c in cands if c["instance_id"] in want]
    else:
        todo = build_order(cands, args.wave)
    tasks = []
    for c in todo:
        try:
            tasks.append(load_task(c["instance_id"], root))
        except FileNotFoundError:
            print(f"skip {c['instance_id']}: no task folder", flush=True)
    limiter = Limiter(root / "pulls.log")
    done_ok, batch, index = 0, [], len(list((root / "batches").glob("batch-*.txt"))) if (root / "batches").exists() else 0
    print(f"{len(tasks)} tasks to build, {args.workers} workers, <= {PULLS_PER_HOUR} pulls/hour", flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(build_one, t, root, args.local, limiter): t for t in tasks}
        for future in concurrent.futures.as_completed(futures):
            rec = future.result()
            status = "ok" if rec.get("ok") else rec.get("error", "?")[:120]
            print(f"{time.strftime('%T')} {rec['instance_id']}: {status} build {rec.get('build_s')}s "
                  f"sif {rec.get('sif_bytes', 0) / 1e9:.2f} GB pruned {rec.get('pruned')}", flush=True)
            if rec.get("ok"):
                done_ok += 1
                batch.append(rec["instance_id"])
                if args.submit_validation and len(batch) >= args.batch:
                    index += 1
                    submit_validation(root, batch, index, code)
                    batch = []
    if args.submit_validation and batch:
        submit_validation(root, batch, index + 1, code)
    print(f"done: {done_ok}/{len(tasks)} built", flush=True)


if __name__ == "__main__":
    main()
