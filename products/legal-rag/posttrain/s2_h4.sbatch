#!/bin/bash
# S8 check H4 in one GPU allocation: build the S2 index (farmshare/summaries.sbatch, then farmshare/index.sbatch) unless
# it exists, then run the base and the fine-tuned arm one after the other with farmshare/eval.sbatch under the frozen
# configuration. Both arms share the node, the GPU and every setting; only LEGAL_RAG_LORA differs. The corpus folder
# (eval/s2_corpus.py corpus) and the query-only questions (splits/s2.jsonl) must already be on scratch.
#   ADAPTER=<adapter.gguf> sbatch --export=ALL --exclude=<nodes> posttrain/s2_h4.sbatch    (from the product checkout)
#   ADAPTER=x.gguf bash posttrain/s2_h4.sbatch --dry-run
#SBATCH --job-name=legal-rag-s2-h4
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=23500M
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/%u/legal-rag/logs/%x-%j.out
set -euo pipefail
unset LEGAL_RAG_LORA  # the summaries and the base arm use the base weights alone
ROOT=${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
DATA=${LEGAL_RAG_DATA:-/scratch/users/$USER/legal-rag}
ADAPTER=${ADAPTER:?set ADAPTER to the fine-tuned LoRA adapter (GGUF)}
export LEGAL_RAG_ROOT=$ROOT CORPUS=s2 LEGAL_RAG_MANIFEST=$DATA/corpora-s2/s2.json LEGAL_RAG_INDEX=$DATA/index-s2
if [[ ! -d "$LEGAL_RAG_INDEX" ]]; then
    bash "$ROOT/farmshare/summaries.sbatch" "$@"
    bash "$ROOT/farmshare/index.sbatch" "$@"
fi
export SPLIT=s2 TRACE=1 K=20 RERANK=1 THRESHOLD=0 ROUTE_MIN_SCORE=0.58 ROUTE_MIN_MARGIN=0 SHARDS=1 MODE=pipeline
env -u LEGAL_RAG_LORA RUN=s2-base bash "$ROOT/farmshare/eval.sbatch" "$@"
env LEGAL_RAG_LORA="$ADAPTER" RUN=s2-ft bash "$ROOT/farmshare/eval.sbatch" "$@"
