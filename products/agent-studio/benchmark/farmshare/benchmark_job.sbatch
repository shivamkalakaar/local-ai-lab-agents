#!/bin/bash
#SBATCH --job-name=rag-bench
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/%u/rag-benchmark/slurm-%j.out
#
# RAG benchmark job: one model, both harnesses, N runs, all on one FarmShare GPU node: our own llama.cpp
# server for the model, the metering proxy, and both harnesses in the Apptainer jail.
#   sbatch benchmark_job.sbatch <gemma|gpt-oss|mistral> [runs] [extra run_benchmark.py args...]
# Results: /scratch/users/$USER/rag-benchmark/runs/<time>/ (report.md, results.json, proxy.jsonl).
#
# Same settings for both harnesses: temperature 0, 4096 output tokens, and each model's own
# reasoning default (Gemma 4: thinking off; Mistral Small 4: reasoning "none"), except
# gpt-oss at effort "low", the setting our harness uses. 2 GPUs per model leave room for
# 8 conversations at once (262k tokens of shared context), so neither harness runs out.
set -euo pipefail
if ! type module >/dev/null 2>&1; then set +u; source /etc/profile >/dev/null 2>&1 || true; set -u; fi  # Lmod loads only in login shells
module load apptainer
KEY=${1:?model key: gemma, gpt-oss or mistral}
RUNS=${2:-3}
shift $(( $# >= 2 ? 2 : $# ))
S=/scratch/users/$USER
M=$S/models
first() { ls "$@" 2>/dev/null | head -1 || true; }  # ls fails if any pattern has no match; keep the first match anyway
case $KEY in
  gemma)   MODEL=google/gemma-4-31b-it;        GGUF=$(first $M/gemma-4-31B-it/*Q8_0*.gguf);              KW='{"enable_thinking": false}' ;;
  gpt-oss) MODEL=openai/gpt-oss-120b;          GGUF=$(first $M/gpt-oss-120b/*00001-of-*.gguf $M/gpt-oss-120b/*.gguf); KW='{"reasoning_effort": "low"}' ;;
  mistral) MODEL=mistralai/mistral-small-2603; GGUF=$(first $M/mistral-small-4/MXFP4_MOE/*00001-of-*.gguf); KW='{"reasoning_effort": "none"}' ;;
  *) echo "unknown model key: $KEY"; exit 1 ;;
esac
[ -f "$GGUF" ] || { echo "weights not found for $KEY"; exit 1; }
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
LOG=$S/rag-benchmark/llama-$SLURM_JOB_ID.log
echo "job $SLURM_JOB_ID on $(hostname): $MODEL from $(basename "$GGUF"), $RUNS run(s)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Optional: CHAT_TEMPLATE_FILE replaces the template stored in the model file (sbatch --export=ALL,CHAT_TEMPLATE_FILE=...).
# Used for the Mistral rerun, whose stock template rejects a user message that follows tool calls.
TEMPLATE_ARGS=()
LABEL_NOTE=
if [ -n "${CHAT_TEMPLATE_FILE:-}" ]; then
  TEMPLATE_ARGS=(--bind "$(dirname "$CHAT_TEMPLATE_FILE")")
  LABEL_NOTE=", template $(basename "$CHAT_TEMPLATE_FILE")"
fi
apptainer exec --nv --env LD_LIBRARY_PATH=/app:/usr/local/cuda/lib64 --bind "$M" "${TEMPLATE_ARGS[@]}" "$S/sif/llama-server-cuda.sif" /app/llama-server \
  -m "$GGUF" --alias "$MODEL" --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -fa on -c 262144 -np 8 --kv-unified --jinja --chat-template-kwargs "$KW" --metrics \
  ${CHAT_TEMPLATE_FILE:+--chat-template-file "$CHAT_TEMPLATE_FILE"} \
  > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "llama-server exited:"; tail -40 "$LOG"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "llama-server not ready after 20 min"; tail -40 "$LOG"; exit 1; }
grep -m1 -E 'build:|version' "$LOG" || true
# Quick look at how the server handles plain chat and a tool call (mini relies on tool calls).
probe() { curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$1" | head -c 900; echo; }
TOOL='{"type":"function","function":{"name":"bash","description":"Run a bash command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}'
echo "== probe: plain"; probe "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in three words.\"}],\"max_tokens\":64,\"temperature\":0}"
echo "== probe: tool call"; probe "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"List the files in the current directory.\"}],\"tools\":[$TOOL],\"max_tokens\":512,\"temperature\":0}"

cd ~/tinkering/cs329z-homework/hw1
.venv/bin/python ../agent-studio/harness_benchmark/run_benchmark.py --backend server \
  --server-url "http://127.0.0.1:$PORT/v1" --served-name "$MODEL" \
  --server-extra "{\"chat_template_kwargs\": $KW}" \
  --server-label "FarmShare 2xL40S llama.cpp $(basename "$GGUF")$LABEL_NOTE" \
  --models "$MODEL" --runs "$RUNS" --workers 4 \
  --sif "$S/sif/ubuntu-24.04.sif" --work-root "$S/rag-benchmark/work" --out "$S/rag-benchmark/runs" "$@"
