#!/bin/bash
#SBATCH --job-name=lrag-convert
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/local-rag/logs/%x-%j.out
# Convert fetched Local RAG benchmark sources to the common format, split them and write SHA256SUMS.
# Usage, from the code folder on FarmShare:  sbatch farmshare/bench_convert.sbatch [dataset ...]
# Run after farmshare/bench_fetch.sbatch. Output: $ROOT/bench/data/<dataset>/ (questions, gold, corpus, report.json).
set -euo pipefail
ROOT=${LOCAL_RAG_ROOT:-/scratch/users/$USER/local-rag}
cd "$ROOT/code"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version'
echo "host $(hostname)  start $(date -u +%FT%TZ)"
"$PY" -m bench convert --raw "$ROOT/bench/raw" --out "$ROOT/bench/data" "$@"
for d in "$ROOT"/bench/data/*/; do (cd "$d" && sha256sum -c --quiet SHA256SUMS && echo "$(basename "$d"): SHA256SUMS ok"); done
echo "end $(date -u +%FT%TZ)"
