#!/bin/bash
# S8 serving-cost analysis: the fine-tuned model's generator throughput on one L40S at several concurrency levels.
#   LORA=<adapter.gguf> TRACES=<runs>/test-ft-ft-v1 sbatch posttrain/throughput.sbatch
# Only the llama.cpp server uses the GPU here (no retrieval models), so the whole card serves the generator.
#SBATCH --job-name=s8-throughput
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=23500M
#SBATCH --time=02:30:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
export LEGAL_RAG_LORA=${LORA:?set LORA to the adapter GGUF}
TRACES=${TRACES:?set TRACES to a traced pipeline run}
EVERY=${EVERY:-4}
OUT=${OUT:-$DATA/runs/throughput-ft}
run nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
status=0
for c in ${LEVELS:-1 4 8}; do
    # One shared KV cache: the evaluated 32,768 tokens for one request at a time, 65,536 tokens when serving several
    # (job 2170109: 32,768 tokens shared by 4 requests ran out of KV space on long prompts and the server returned 500).
    export LEGAL_RAG_PARALLEL=$c LEGAL_RAG_CTX=$(( c > 1 ? 65536 : 32768 ))
    echo "== concurrency $c, context $LEGAL_RAG_CTX"
    if ! start_server; then
        echo "server did not start at concurrency $c"; tail -20 "$DATA/llama-${SLURM_JOB_ID}.log"; status=1; stop_server; continue
    fi
    run "$PY" -m posttrain.throughput --traces "$TRACES" --url "$URL" --concurrency "$c" --every "$EVERY" \
        --out "$OUT-c$c" || status=1
    run nvidia-smi --query-gpu=memory.used --format=csv,noheader
    stop_server
    cp "$DATA/llama-${SLURM_JOB_ID}.log" "$OUT-c$c.llama.log" 2>/dev/null || true
done
exit $status
