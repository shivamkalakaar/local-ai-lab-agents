#!/bin/bash
#SBATCH --job-name=lrag-fetch
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=4:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/local-rag/logs/%x-%j.out
# Download every pinned Local RAG benchmark source file (about 8.2 GB) and check each one's size and SHA-256 or Git
# object ID. Files already present and valid are kept, so the job can be resubmitted after a failure.
# Usage, from the code folder on FarmShare:  sbatch farmshare/bench_fetch.sbatch [dataset or source ...]
# Needs only the Python standard library (3.11 or later). No access token is used: every source is public.
set -euo pipefail
ROOT=${LOCAL_RAG_ROOT:-/scratch/users/$USER/local-rag}
cd "$ROOT/code"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version'
echo "host $(hostname)  start $(date -u +%FT%TZ)"
status=0
"$PY" -m bench fetch --raw "$ROOT/bench/raw" "$@" || status=$?
du -sh "$ROOT/bench/raw"/* 2>/dev/null || true
echo "end $(date -u +%FT%TZ)  status $status"
exit $status
