#!/bin/bash
#SBATCH --job-name=legal-rag-summaries
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/%u/legal-rag/logs/%x-%j.out
# One-line document summaries from Gemma 4 31B on llama.cpp (one GPU). They are cached in
# $DATA/index/<corpus>.summaries.sqlite, so a second run resumes; index.sbatch then builds the index from the cache.
# The log directory must exist before submission. From the product checkout:
#   sbatch --export=ALL,CORPUS=eval-714 farmshare/summaries.sbatch
#   bash farmshare/summaries.sbatch --dry-run
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
CORPUS=${CORPUS:-eval-714}
# S8 check H4: LEGAL_RAG_MANIFEST and LEGAL_RAG_INDEX place another corpus (the S2 course data) outside corpora/
# and index/; unset, they keep the paths above. The summary cache is <index>.summaries.sqlite beside the index.
MANIFEST=${LEGAL_RAG_MANIFEST:-$DATA/corpora/$CORPUS.json}
INDEX=${LEGAL_RAG_INDEX:-$DATA/index/$CORPUS}
run mkdir -p "$(dirname "$INDEX")"
# Recorded here so that a GPU that torch cannot use is known before the index job runs.
gpu_check || echo "torch cannot use this GPU; index.sbatch would stop"
start_server
run "$PY" -m legal_rag.cli summaries --corpus "$MANIFEST" --out "$INDEX" --model-url "$URL"
stop_server
