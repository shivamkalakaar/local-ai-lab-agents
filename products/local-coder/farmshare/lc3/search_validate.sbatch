#!/bin/bash
# S11 search: validate a proposed variant before any GPU evaluation (search/validate.py): the path allow-list,
# the config and the files it names, the content hash, and a small test subset with the variant loaded.
# CPU only. search/drive.py passes S11_ARCHIVE, S11_VARIANT, S11_CODE and S11_PYTHON; the job calls `next` at the end.
#SBATCH --job-name=s11-validate
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=barley-02,oat-01
set -eo pipefail
set -u
: "${S11_ARCHIVE:?}" "${S11_VARIANT:?}"
ROOT=/scratch/users/$USER
CODE=${S11_CODE:-$ROOT/lc3/swe/code}
PY=${S11_PYTHON:-$ROOT/lc3/swe/.venv/bin/python}
trap 'cd "$CODE" && "$PY" -m search.drive next --archive "$S11_ARCHIVE" --ending-job "$SLURM_JOB_ID" || true' EXIT
cd "$CODE"
"$PY" -u -m search.validate --archive "$S11_ARCHIVE" --variant "$S11_VARIANT"
