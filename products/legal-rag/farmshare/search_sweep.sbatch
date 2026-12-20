#!/bin/bash
# Search-mode sweep on the dev split (no generator, CPU only): k in {5, 10, 20}, without and with the reranker.
# Each array task writes one run directory and scores it. Routing thresholds come from eval/route_sweep.py on dev.
#SBATCH --job-name=legal-rag-search-sweep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=1-6
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
SPLIT=dev
SETTINGS=("5 0" "10 0" "20 0" "5 1" "10 1" "20 1")
# By default each array task runs one setting whole. With SETTING=<1-6> the array instead splits that one setting into
# SHARDS parts (the reranker is slow on CPU); score it afterwards with farmshare/score.sbatch and RUN=<run name>.
if [[ -n "${SETTING:-}" ]]; then
    IDX=$SETTING SHARD=${SLURM_ARRAY_TASK_ID:-1}/${SHARDS:-1}
else
    IDX=${SLURM_ARRAY_TASK_ID:-1} SHARD=1/1
fi
read -r K RERANK <<< "${SETTINGS[$(( IDX - 1 ))]}"
RUN=$SPLIT-search-k$K-rerank$RERANK
EXTRA=()
if [[ "$RERANK" == 1 ]]; then EXTRA+=(--rerank); fi
if [[ -n "${ROUTE_MIN_SCORE:-}" ]]; then EXTRA+=(--route-min-score "$ROUTE_MIN_SCORE"); fi
if [[ -n "${ROUTE_MIN_MARGIN:-}" ]]; then EXTRA+=(--route-min-margin "$ROUTE_MIN_MARGIN"); fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} CUDA_VISIBLE_DEVICES=""
run "$PY" -m eval.run --questions "$DATA/splits/$SPLIT.jsonl" --index "$DATA/index/eval-714" --mode search \
    --k "$K" --shard "$SHARD" --out "$DATA/runs/$RUN" --resume ${EXTRA[@]+"${EXTRA[@]}"}
if [[ "$SHARD" != 1/1 ]]; then exit 0; fi
run "$PY" -m eval.score --gold "$DATA/splits/gold/$SPLIT.jsonl" --predictions "$DATA/runs/$RUN" \
    --index "$DATA/index/eval-714" --out "$DATA/runs/$RUN/score.json"
