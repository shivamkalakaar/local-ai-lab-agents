"""Run the Local Coder notebook's model checks in a FarmShare GPU allocation."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess

from farmshare_agent import check_example, run_agent


NOTEBOOK = Path(__file__).with_name("spike.ipynb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--test-command")
    args = parser.parse_args()
    if (args.workspace is None) != (args.task is None):
        parser.error("Provide both --workspace and --task.")
    job = os.environ["SLURM_JOB_ID"]
    scratch = Path("/scratch/users") / os.environ["USER"]
    work = scratch / "local-coder-spike" / job
    work.mkdir(parents=True, exist_ok=False)
    model = scratch / "models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf"
    image = scratch / "sif/llama-server-cuda.sif"
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]}
    scope = {"__name__": "farmshare_spike"}

    def run_cell(name):
        exec(compile(cells[name], f"{NOTEBOOK}#{name}", "exec"), scope)

    run_cell("setup")
    scope["work"] = work
    report = scope["report"]
    report.update(platform="FarmShare", job_id=job, node=socket.gethostname())
    probe = scope["probe"]
    command = scope["command"]
    launch = ["apptainer", "exec", "--nv", "--env", "LD_LIBRARY_PATH=/app:/usr/local/cuda/lib64:/.singularity.d/libs",
              "--bind", f"{model}:{model}:ro", str(image), "/app/llama-server"]

    def host():
        fields = command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader,nounits"]).splitlines()
        if len(fields) != 1:
            raise RuntimeError(f"Expected one allocated GPU, found {fields}")
        name, driver, vram = fields[0].split(", ")
        return dict(gpu=name, driver=driver, vram_mib=int(vram), n_ctx=65536, quant="Q4")

    def build():
        devices = subprocess.run([*launch, "--list-devices"], capture_output=True, text=True,
                                 check=True, timeout=120)
        if "CUDA0:" not in devices.stdout + devices.stderr:
            raise RuntimeError("llama-server did not list a CUDA device")
        labels = json.loads(command(["apptainer", "inspect", "--json", str(image)]))["data"]["attributes"]["labels"]
        return dict(tag=labels.get("org.opencontainers.image.version"),
                    commit=labels.get("org.opencontainers.image.revision"), image=str(image))

    def model_source():
        metadata = model.parent / ".cache/huggingface/download" / (model.name + ".metadata")
        revision = metadata.read_text().splitlines()[0] if metadata.exists() else None
        return str(model), model.name, revision

    try:
        probe("host", host)
        probe("bubblewrap", scope["probe_bwrap"])
        probe("build", build)
        run_cell("model")
        scope["server_env"] = os.environ.copy()
        probe("model", lambda: scope["start_model"](server_command=launch, model_source=model_source))
        if report["model"]["ok"]:
            api = report["model"]["api"]
            if args.workspace is None:
                probe("coding_task", lambda: check_example(api, work))
            else:
                probe("coding_task", lambda: run_agent(api, args.workspace.resolve(strict=True), args.task,
                                                       args.test_command, work))
        if args.workspace is None:
            run_cell("probes")
    finally:
        scope["stop_model"]()
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("LOCAL_CODER_SPIKE", json.dumps(report), flush=True)

    checks = ["host", "build", "model", "coding_task"]
    if args.workspace is None:
        checks += ["initial_prompt", "effort", "native_calls", "window", "sse_fixture"]
    return int(any(not report.get(name, {}).get("ok") for name in checks))


if __name__ == "__main__":
    raise SystemExit(main())
