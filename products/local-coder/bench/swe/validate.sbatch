#!/bin/bash
#SBATCH --job-name=lc3b-validate
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/logs/%x-%A_%a.out
# LC3-b Step 2: gold-twice / empty-once validation, network off, a fresh container per run.
# Usage: sbatch --array=1-N validate.sbatch BATCH_FILE [--redo]   (array task I takes every N-th task). Claude (LC3-b), 2026-12-20.
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
R=/scratch/users/$USER/lc3/swe
cd "$R/code"
export TMPDIR=$(mktemp -d "/tmp/lc3b-val.${SLURM_JOB_ID}.XXXXXX")
trap 'chmod -R u+w "$TMPDIR" 2>/dev/null; rm -rf "$TMPDIR"' EXIT
"$R/.venv/bin/python" -u -m bench.swe.validate "$1" --shard "${SLURM_ARRAY_TASK_ID:-1}/${SLURM_ARRAY_TASK_COUNT:-1}" --scratch "$TMPDIR" "${@:2}"
