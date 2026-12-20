#!/bin/bash
# Run from the product checkout, also when Slurm copies the submitted script.
set -euo pipefail
ROOT=${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
DATA=${LEGAL_RAG_DATA:-/scratch/users/$USER/legal-rag}
SCRATCH_ROOT=${LEGAL_RAG_SCRATCH:-/scratch/users/$USER}
PY=${LEGAL_RAG_PYTHON:-$ROOT/.venv/bin/python}
# llama.cpp release b13146 runs as a host binary with the CUDA runtime from its cudart archive, as in the S6 jobs.
# LEGAL_RAG_LLAMA_DIR holds the extracted release archives; LEGAL_RAG_LLAMA_SERVER selects another binary.
LLAMA_DIR=${LEGAL_RAG_LLAMA_DIR:-$SCRATCH_ROOT/llama/b13146}
PORT=$((20000 + ${SLURM_JOB_ID:-1} % 20000))
URL="http://127.0.0.1:$PORT/v1"
DRY=false
for arg in "$@"; do [[ "$arg" != --dry-run ]] || DRY=true; done
run() {
    printf '%q ' "$@"
    printf '\n'
    if ! $DRY; then "$@"; fi
}
gpu_check() {
    # GPU, driver, and whether torch can use CUDA (uv.lock pins torch wheels built for CUDA 13).
    run nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    run "$PY" -c 'import torch; ok = torch.cuda.is_available(); print("torch", torch.__version__, "cuda", torch.version.cuda, "available", ok); raise SystemExit(0 if ok else 1)'
}
start_server() {
    # S10: LEGAL_RAG_WEIGHTS serves another GGUF (a looped copy of the base file); its checksum goes to the job log.
    local weights=${LEGAL_RAG_WEIGHTS:-$SCRATCH_ROOT/models/gemma-4-31B-it/gemma-4-31B-it-Q8_0.gguf}
    local bin=${LEGAL_RAG_LLAMA_SERVER:-} libs=""
    [[ -n "$bin" ]] || bin=$(find "$LLAMA_DIR" -name llama-server -type f 2>/dev/null | head -1 || true)
    if [[ -n "$bin" ]]; then
        libs=$(find "$LLAMA_DIR" -name '*.so*' -printf '%h\n' 2>/dev/null | sort -u | paste -sd: - || true)
    elif $DRY; then
        bin="$LLAMA_DIR/llama-server"  # placeholder when the release is not present, e.g. a dry run away from FarmShare
    else
        echo "llama-server not found under $LLAMA_DIR; set LEGAL_RAG_LLAMA_SERVER" >&2
        return 1
    fi
    # SERVER_GPU (set by eval.sbatch with GPU_SPLIT=1) pins the generator to one GPU of a two-GPU job.
    local cmd=(env ${SERVER_GPU:+CUDA_VISIBLE_DEVICES=$SERVER_GPU}
        "LD_LIBRARY_PATH=$(dirname "$bin")${libs:+:$libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$bin")
    local args=(-m "$weights" --alias google/gemma-4-31b-it --host 127.0.0.1 --port "$PORT" -ngl 999 -fa on
        -c "${LEGAL_RAG_CTX:-32768}" -np "${LEGAL_RAG_PARALLEL:-1}" --jinja --chat-template-kwargs '{"enable_thinking":false}')
    # S8 serving-cost analysis: LEGAL_RAG_PARALLEL > 1 serves that many requests at once from one shared KV cache.
    if (( ${LEGAL_RAG_PARALLEL:-1} > 1 )); then args+=(--kv-unified); fi
    # S8: LEGAL_RAG_LORA serves a fine-tuned LoRA adapter (GGUF) on top of the same Q8_0 base weights.
    if [[ -n "${LEGAL_RAG_LORA:-}" ]]; then
        args+=(--lora "$LEGAL_RAG_LORA")
        $DRY || sha256sum "$LEGAL_RAG_LORA"
    fi
    run "${cmd[@]}" --version  # records the llama.cpp build in the job log
    if $DRY; then run "${cmd[@]}" "${args[@]}"; return; fi
    if [[ -n "${LEGAL_RAG_WEIGHTS:-}" ]]; then
        sha256sum "$weights"
    else
        printf '%s  %s\n' d5808e5874e660a85ab45b2da00c9e3b4a003621249a333772232d1a703e4d67 "$weights" | sha256sum -c -
    fi
    "${cmd[@]}" "${args[@]}" > "$DATA/llama-${SLURM_JOB_ID:-local}.log" 2>&1 &
    SERVER_PID=$!
    trap stop_server EXIT
    for ((i=0; i<240; i++)); do
        if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then return; fi
        kill -0 "$SERVER_PID" || return 1
        sleep 5
    done
    return 1
}
stop_server() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" || true
        unset SERVER_PID
    fi
}
cd "$ROOT"
# Model weights for the embedder, reranker and verifier are cached on scratch. HF_HOME keeps its default, so a
# Hugging Face login still stores its token in ~/.cache/huggingface/token.
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE=${HF_HUB_CACHE:-$SCRATCH_ROOT/hf/hub} HF_XET_CACHE=${HF_XET_CACHE:-$SCRATCH_ROOT/hf/xet}
