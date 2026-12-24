#!/bin/bash
#SBATCH --job-name=lc3b-build
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/logs/%x-%j.out
# LC3-b Step 2: build the task SIFs (<= 90 Docker Hub pulls per hour) and submit validation batches.
# Usage: sbatch build.sbatch [--wave N | --ids FILE]   Claude (LC3-b), 2026-12-20.
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
R=/scratch/users/$USER/lc3/swe
cd "$R/code"
export TMPDIR=$(mktemp -d "/tmp/lc3b-build.$SLURM_JOB_ID.XXXXXX")
trap 'chmod -R u+w "$TMPDIR" 2>/dev/null; rm -rf "$TMPDIR"' EXIT
"$R/.venv/bin/python" -u -m bench.swe.build --submit-validation --local "$TMPDIR" "$@"
