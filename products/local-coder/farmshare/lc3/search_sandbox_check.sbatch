#!/bin/bash
# Harness search: check the proposer's command sandbox on a CPU node (search/container.py).
# Builds the proposer's Apptainer image if it is missing (python:3.12 with git, Local Coder's runtime packages and
# pytest; one Docker Hub pull), then runs the full check on a throwaway proposer-style workspace on scratch. The check
# shows that writes outside the workspace fail, archive/ and reference/ are read-only, the network is off, caller
# Apptainer settings and variables do not reach the container, `python -m pytest` and the proposer's own check
# command run inside, a timeout stops a command, and Local Coder's guard still refuses commands before the container.
#
#   cd /scratch/users/$USER/lc3/swe/code && sbatch farmshare/lc3/search_sandbox_check.sbatch
#   [PROPOSER_SIF=<path>]   default: /scratch/users/$USER/lc3/swe/sandbox/proposer.sif
#
# Results: logs/lc3-sandbox-check-<job>.out and sandbox/check-<job>.json under /scratch/users/$USER/lc3/swe.
#SBATCH --job-name=lc3-sandbox-check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/logs/%x-%j.out
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
R=/scratch/users/$USER/lc3/swe
CODE=${CODE:-$R/code}
PY=${PY:-$R/.venv/bin/python}
export LC3_SWE_ROOT=$R
SIF=${PROPOSER_SIF:-$R/sandbox/proposer.sif}
# Node-local temporary space for the image build and the containers' /tmp.
export TMPDIR=$(mktemp -d "/tmp/lc3-sandbox.$SLURM_JOB_ID.XXXXXX")
trap 'chmod -R u+w "$TMPDIR" 2>/dev/null; rm -rf "$TMPDIR"' EXIT
mkdir -p "$R/sandbox"
echo "node $(hostname), $(apptainer --version), kernel $(uname -r)"
cd "$CODE"
if [[ ! -s "$SIF" ]]; then
  echo "building $SIF"
  "$PY" -u -m search.container build --sif "$SIF"
fi
"$PY" -u -m search.container check --sif "$SIF" --dir "$R/sandbox/check-$SLURM_JOB_ID" \
  --out "$R/sandbox/check-$SLURM_JOB_ID.json"
