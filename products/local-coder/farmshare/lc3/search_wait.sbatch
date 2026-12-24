#!/bin/bash
# S11 search: a short CPU job that calls `next` again. search/drive.py submits it with --begin=now+20minutes when
# the next GPU jobs would take the user past 4 GPUs, so the search keeps going once GPUs are free.
#SBATCH --job-name=s11-wait
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --exclude=barley-02,oat-01
set -eu
: "${S11_ARCHIVE:?}"
ROOT=/scratch/users/$USER
CODE=${S11_CODE:-$ROOT/lc3/swe/code}
PY=${S11_PYTHON:-$ROOT/lc3/swe/.venv/bin/python}
cd "$CODE"
"$PY" -m search.drive next --archive "$S11_ARCHIVE" --ending-job "$SLURM_JOB_ID"
