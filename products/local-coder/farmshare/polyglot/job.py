"""FarmShare orchestration around the frozen runner. Deployed as bench.farmshare_job."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

from .colab import smoke_gate
from .execution import isolation
from .protocol import CONFIG, atomic_json, digest
from .run import read
from .server import launch, stop

CACHE = Path("/opt/c1/cache")
VENDOR = Path("/opt/c1/vendor")
RESULTS = Path("/results")


def invoke(module, *args):
    subprocess.run([sys.executable, "-u", "-m", "bench."+module, *map(str, args)], check=True)


def cpu_checks(out):
    args = ["--mode", "check", "--vendor", VENDOR, "--cache", CACHE, "--out", out]
    # One allocation. Each worker gets two CPU cores' worth of independent work.
    workers = min(6, max(1, len(os.sched_getaffinity(0))//2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda i: invoke("run", *args, "--shard", f"{i}/{workers}"), range(1, workers+1)))
    invoke("run", *args, "--shard", "1/1")
    summary = read(out/"selfcheck/report-1-1.json")
    if summary["covered"] != 225:
        raise ValueError("Incomplete self-check coverage")
    return {k: summary[k] for k in ("covered", "verified", "exceptions")}


def verified_server():
    root = Path("/b12931")
    model = Path("/models")/CONFIG["gguf"]
    if digest(model) != CONFIG["gguf_sha256"]:
        raise ValueError("GGUF digest differs from the freeze")
    binary = root/"llama-b12931/llama-server"
    for name, expected in CONFIG["cuda_archives"].items():
        archive = root/name
        if digest(archive) != expected:
            raise ValueError(f"Archive digest mismatch: {name}")
        with tarfile.open(archive) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                if Path(member.name).name == "llama-server" or ".so" in Path(member.name).name:
                    with tar.extractfile(member) as f:
                        if digest(root/member.name) != hashlib.file_digest(f, "sha256").hexdigest():
                            raise ValueError(f"Extracted binary mismatch: {member.name}")
    libs = [binary.parent, root/"cudart-llama-b12931-bin-ubuntu-cuda-12.8-x64"]
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([*map(str, libs), os.environ.get("LD_LIBRARY_PATH", "")]))
    devices = subprocess.check_output([binary, "--list-devices"], env=env, stderr=subprocess.STDOUT, text=True)
    if not re.search(r"CUDA\d+\s*:.*L40S\b", devices, re.I):
        raise RuntimeError("The b12931 server did not detect an L40S: "+devices[-500:])
    return binary, model, env


def probe_slots(logs, binary, env, model):
    n = 1
    while True:
        try:
            proc, _, _ = launch(logs, binary, env, model, n)
        except RuntimeError as exc:
            if n == 1 or not re.search(r"memory|allocat|cudaMalloc|out of space", str(exc), re.I):
                raise
            return n-1
        stop(proc)
        print(f"Verified {n} slots at {CONFIG['per_slot_context']} tokens each.", flush=True)
        n += 1


def gpu_run(mode, shard, out, logs):
    first = RESULTS/"shard-1"
    checks = read(first/"selfcheck/report-1-1.json")
    if checks["covered"] != 225:
        raise ValueError("Complete all self-checks before GPU work")
    if mode == "full" and (issue := smoke_gate(first, VENDOR)):
        raise ValueError(issue)
    if out != first and not (out/"selfcheck").exists():
        (out/"selfcheck").symlink_to("../shard-1/selfcheck", target_is_directory=True)
    if mode == "smoke" and shard != "1/1":
        raise ValueError("Run the smoke as a single array task")
    binary, model, env = verified_server()
    slot_file = first/"farmshare-slots.json"
    if slot_file.exists():
        record = read(slot_file)
        if record["protocol"] != CONFIG:
            raise ValueError("Use the output directory for this freeze")
        slots = record["slots"]
    else:
        slots = probe_slots(logs, binary, env, model)
        atomic_json(slot_file, {"protocol": CONFIG, "slots": slots})
    proc, base, flags = launch(logs, binary, env, model, slots)
    try:
        manifest = dict(build=CONFIG["llama_cpp"], hardware="FarmShare NVIDIA L40S",
                        image_sha256=CONFIG["farmshare_image_sha256"], executable_sha256=digest(binary),
                        model=CONFIG["gguf"], sha256=CONFIG["gguf_sha256"], flags=["-m", model.name, *flags],
                        parallel=slots, context_per_slot=CONFIG["per_slot_context"])
        if mode == "full" and read(first/"smoke/config.json")["server"] != manifest:
            raise ValueError("Server differs from the scored smoke")
        record = logs/"server.json"
        atomic_json(record, manifest)
        invoke("run", "--mode", mode, "--shard", shard, "--cache", CACHE, "--vendor", VENDOR,
               "--out", out, "--base-url", base+"/v1", "--server-record", record)
    finally:
        stop(proc)
    folder = out/mode
    invoke("report", folder, "--vendor", VENDOR, "--mode", mode)
    invoke("recount", folder)
    stats = read(folder/"report-r1.json")
    stats.update(hardware=manifest["hardware"], image_sha256=manifest["image_sha256"])
    atomic_json(folder/"report-r1.json", stats)
    with (folder/"report-r1.md").open("a") as f:
        f.write(f"\nHardware: FarmShare NVIDIA L40S. Image SHA-256: {manifest['image_sha256']}.\n")
        f.write("The wall-clock limits apply on the L40S. L4 timings and scores are not directly comparable.\n")
    if mode == "smoke" and stats["scored"] != 18:
        raise ValueError(f"Only {stats['scored']}/18 smoke rows scored")
    result = {k: stats[k] for k in ("scored", "total", "runtime_hours_per_100", "isolation")}
    result.update(slots=slots, selfcheck_verified=checks["verified"])
    for metric in ("passed", "crashes", "timeouts", "proxy_502", "scorer_failures", "above_reference"):
        result[metric] = {h: s[metric] for h, s in stats["harnesses"].items()}
    return result


def main(mode, shard, job):
    if isolation(CACHE) != "bwrap":
        raise RuntimeError("Bubblewrap must be active for every harness")
    out = RESULTS/("shard-"+shard.split("/")[0])
    logs = out/f"{mode}-job-{job}"
    logs.mkdir(parents=True, exist_ok=True)
    start = time.time()
    stats = cpu_checks(out) if mode == "check" else gpu_run(mode, shard, out, logs)
    summary = dict(mode=mode, shard=shard, job=job, elapsed_s=round(time.time()-start),
                   hardware="FarmShare CPU" if mode == "check" else "FarmShare NVIDIA L40S",
                   image_sha256=CONFIG["farmshare_image_sha256"], **stats)
    atomic_json(logs/"summary.json", summary)
    print("LOCAL_CODER_POLYGLOT "+json.dumps(summary, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
