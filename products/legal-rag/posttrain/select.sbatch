#!/bin/bash
# After the dev runs of both epoch checkpoints: choose one with posttrain/select.py (rule fixed in advance), then
# submit the fine-tuned model's test run on the 776 mini questions (query-only file; the gold stays on the Mac).
#   RUN=<training run name> sbatch --dependency=afterany:<dev jobs> posttrain/select.sbatch
#SBATCH --job-name=s8-select
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
S8=${S8_DIR:-$SCRATCH_ROOT/s8}
RUN=${RUN:?set RUN}
DIR=$S8/runs/$RUN
run "$PY" -m posttrain.select --gold "$DATA/splits/gold/dev.jsonl" \
    --runs "$DATA/runs/dev-$RUN-epoch1" "$DATA/runs/dev-$RUN-epoch2" \
    --adapters "$DIR/adapter-epoch1.gguf" "$DIR/adapter-epoch2.gguf" \
    --base "$DATA/runs/dev-pipeline-k20-rerank1" --out "$DIR/selection.json"
ADAPTER=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['chosen']['adapter'])" "$DIR/selection.json")
[[ -f "$DATA/splits/mini776.jsonl" ]] || { echo "query-only mini776.jsonl is not on FarmShare yet"; exit 1; }
# oat-01 lost its GPUs after the 2026-12-16 FarmShare outage (CUDA found no device; the server loaded on CPU and was killed).
run sbatch --parsable -c 6 --mem 23500M -t 02:00:00 --exclude=barley-02,oat-01 \
    --export=ALL,LEGAL_RAG_ROOT=$ROOT,LEGAL_RAG_LORA=$ADAPTER,SPLIT=mini776,RUN=test-ft-$RUN,TRACE=1,K=20,RERANK=1,THRESHOLD=0,ROUTE_MIN_SCORE=0.58,ROUTE_MIN_MARGIN=0,SHARDS=8 \
    "$ROOT/farmshare/eval.sbatch"
