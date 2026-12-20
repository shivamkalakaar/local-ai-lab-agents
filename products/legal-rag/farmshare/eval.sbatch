#!/bin/bash
# One L40S holds the generator (Q8_0) and the embedder, reranker and verifier (40.5 of 46 GB in the Modal smoke test).
#SBATCH --job-name=legal-rag-eval
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --array=1-8%4
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
MODE=${MODE:-pipeline}
SPLIT=${SPLIT:-dev}
run mkdir -p "$DATA"
EXTRA=()
# S10: GPU_SPLIT=1 (a two-GPU job) serves the generator alone on the first GPU and runs the retrieval models on the
# second, so a larger (looped) model file leaves them room; the generator's computation is unchanged.
PY_ENV=()
if [[ "${GPU_SPLIT:-0}" == 1 ]]; then
    IFS=, read -r SERVER_GPU PY_GPU _ <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
    PY_ENV=(env "CUDA_VISIBLE_DEVICES=$PY_GPU")
    echo "generator on GPU $SERVER_GPU, retrieval models on GPU $PY_GPU"
fi
if [[ "$MODE" == agent || "$MODE" == pipeline ]]; then
    start_server
    EXTRA+=(--model-url "$URL")
    # S10 arm A3: stop early unless the server returns Gemma's reasoning apart from the answer text.
    if [[ "${THINKING:-0}" == 1 ]] && ! $DRY; then
        "$PY" - "$URL" <<'PY'
import sys, httpx
body = dict(model="google/gemma-4-31b-it", temperature=0, max_tokens=4096, chat_template_kwargs={"enable_thinking": True},
            messages=[dict(role="user", content="Is 91 a prime number? Reply with one word.")])
message = httpx.post(sys.argv[1] + "/chat/completions", json=body, timeout=600).json()["choices"][0]["message"]
reasoning, content = message.get("reasoning_content") or "", message.get("content") or ""
ok = bool(reasoning) and "channel" not in content and not content.lstrip().lower().startswith("thought")
print("thinking probe:", "ok" if ok else "FAILED", len(reasoning), "reasoning characters; answer", repr(content[:80]))
sys.exit(0 if ok else 3)
PY
    fi
fi
if [[ "${RERANK:-0}" == 1 ]]; then EXTRA+=(--rerank); fi
# S8 post-training data: TRACE=1 stores exact prompts and replies; HINT_GOLD=1 adds the training gold sentence IDs.
if [[ "${TRACE:-0}" == 1 ]]; then EXTRA+=(--trace); fi
if [[ "${HINT_GOLD:-0}" == 1 ]]; then EXTRA+=(--hint-gold "$DATA/splits/gold/$SPLIT.jsonl"); fi
# S10: THINKING=1 turns on Gemma reasoning (arm A3); MAX_TOKENS sets the output limit; VARIANT labels a looped model
# served through LEGAL_RAG_WEIGHTS, so its rows cannot mix with base rows.
if [[ "${THINKING:-0}" == 1 ]]; then EXTRA+=(--thinking); fi
if [[ -n "${MAX_TOKENS:-}" ]]; then EXTRA+=(--max-tokens "$MAX_TOKENS"); fi
if [[ -n "${VARIANT:-}" ]]; then EXTRA+=(--variant "$VARIANT"); fi
# Routing thresholds selected on dev with eval/route_sweep.py; the code defaults apply when these are unset.
if [[ -n "${ROUTE_MIN_SCORE:-}" ]]; then EXTRA+=(--route-min-score "$ROUTE_MIN_SCORE"); fi
if [[ -n "${ROUTE_MIN_MARGIN:-}" ]]; then EXTRA+=(--route-min-margin "$ROUTE_MIN_MARGIN"); fi
# S8 check H4: LEGAL_RAG_INDEX searches another index (the S2 course data); unset, the evaluation index.
# QUESTIONS selects a subset file (e.g. the S8 hinted re-run); hints still come from the split's gold file.
# ${EXTRA[@]+...} keeps an empty array valid under set -u in older bash releases.
run ${PY_ENV[@]+"${PY_ENV[@]}"} "$PY" -m eval.run --questions "${QUESTIONS:-$DATA/splits/$SPLIT.jsonl}" --index "${LEGAL_RAG_INDEX:-$DATA/index/eval-714}" --mode "$MODE" \
    --shard "${SLURM_ARRAY_TASK_ID:-1}/${SHARDS:-8}" --threshold "${THRESHOLD:-0.5}" --k "${K:-10}" \
    --gpus 1 --out "$DATA/runs/${RUN:-$SPLIT-$MODE}" --resume ${EXTRA[@]+"${EXTRA[@]}"}
