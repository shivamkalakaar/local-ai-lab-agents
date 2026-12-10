#!/bin/bash
# Shared entry point, sourced by both Slurm jobs.
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
cd "$SLURM_SUBMIT_DIR"
run_dir=$(pwd -P)
image=$(realpath "$run_dir/toolchain.sif")
expected=$(python3 -c 'import json; print(json.load(open("release/bench/config.json"))["farmshare_image_sha256"])')
actual=$(sha256sum "$image" | cut -d' ' -f1)
[[ "$actual" == "$expected" ]] || { echo "Toolchain image digest mismatch"; exit 1; }
idx=${SLURM_ARRAY_TASK_ID:-1}
count=${SLURM_ARRAY_TASK_COUNT:-1}
mkdir -p "$run_dir/shard-$idx"
localtmp=$(mktemp -d "/tmp/c1-$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf "$localtmp"' EXIT
appt=(apptainer exec --containall --cleanenv --no-mount cwd --pwd /opt/c1/source
      --bind "$localtmp:/tmp" --bind "$run_dir:/results"
      --bind "$run_dir/release:/opt/c1/source:ro")
if [[ "$MODE" != check ]]; then
    [[ "$MODE" == smoke || "$MODE" == full ]] || exit 2
    appt+=(--nv --bind "/scratch/users/$USER/local-coder-c2/b12931:/b12931:ro"
           --bind "/scratch/users/$USER/models/inkling-2-mini:/models:ro")
fi
exec 8>"shard-$idx/$MODE.lock"
flock -n 8 || { echo "This shard already has an active job"; exit 1; }
"${appt[@]}" "$image" /opt/c1/venv/bin/python -u -m bench.farmshare_job "$MODE" "$idx/$count" "$SLURM_JOB_ID"
