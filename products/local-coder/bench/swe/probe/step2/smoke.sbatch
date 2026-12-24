#!/bin/bash
#SBATCH --job-name=lc3b-smoke
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/probe3/%x-%j.out
# LC3-b: bench.swe.run with a scripted model on real SIFs (agent sandbox exec, diff, fresh-container grade).
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
R=/scratch/users/$USER/lc3/swe
cd "$R/code"
export TMPDIR=$(mktemp -d "/tmp/lc3b-smoke.${SLURM_JOB_ID}.XXXXXX")
trap "chmod -R u+w $TMPDIR 2>/dev/null; rm -rf $TMPDIR" EXIT
run() {
  "$R/.venv/bin/python" "$R/probe3/make_replies.py" "$1" "$2" "$TMPDIR/$1.json"
  rm -rf "$R/probe3/smoke-$1"
  "$R/.venv/bin/python" -u -m bench.swe.run "$1" --out "$R/probe3/smoke-$1" --fake-model "$TMPDIR/$1.json" --scratch "$TMPDIR" || echo "run failed: $1"
}
run streamlink__streamlink-6127 "python -c \"import streamlink; print(\\\"import-ok\\\", streamlink.__version__)\""
run gotenberg__gotenberg-812 "go build ./... && echo build-ok"
