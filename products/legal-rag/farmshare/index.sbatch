#!/bin/bash
#SBATCH --job-name=legal-rag-index
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/users/%u/legal-rag/logs/%x-%j.out
# EmbeddingGemma vectors and the LanceDB index from the summaries that summaries.sbatch cached; no generator is
# started, and the build stops at the first document without a cached summary. EmbeddingGemma must already be in
# the Hugging Face cache (gated: hf auth login, then bash farmshare/fetch_models.sh embedder on a login node).
#   sbatch --dependency=afterok:<summaries job> --export=ALL,CORPUS=eval-714 farmshare/index.sbatch
#   bash farmshare/index.sbatch --dry-run
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
CORPUS=${CORPUS:-eval-714}
# S8 check H4: LEGAL_RAG_MANIFEST and LEGAL_RAG_INDEX as in summaries.sbatch; unset, they keep these paths.
MANIFEST=${LEGAL_RAG_MANIFEST:-$DATA/corpora/$CORPUS.json}
INDEX=${LEGAL_RAG_INDEX:-$DATA/index/$CORPUS}
gpu_check
run "$PY" -m legal_rag.cli index --corpus "$MANIFEST" --out "$INDEX"
