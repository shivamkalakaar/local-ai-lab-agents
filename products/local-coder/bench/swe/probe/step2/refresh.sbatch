#!/bin/bash
#SBATCH --job-name=lc3b-refresh
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/logs/%x-%j.out
# LC3-b: re-render the 105 fresh (leaderboard) task folders with the conditional conda prelude; keeps pinned digests.
set -euo pipefail
R=/scratch/users/$USER/lc3/swe
cd "$R/code"
"$R/.venv/bin/python" -u -m bench.swe.selection materialize --ids "$R/batches/fresh-redo.txt" --force
grep -c "/opt/conda/bin/activate" "$R"/tasks/*/tests/test.sh | grep -c ":1$"
