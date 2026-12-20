#!/bin/bash
#SBATCH --job-name=legal-rag-score
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
SPLIT=${SPLIT:-dev}
RUN=${RUN:-$SPLIT-${MODE:-pipeline}}
run "$PY" -m eval.score --gold "$DATA/splits/gold/$SPLIT.jsonl" --predictions "$DATA/runs/$RUN" \
    --index "$DATA/index/eval-714" --out "$DATA/runs/$RUN/score.json"
