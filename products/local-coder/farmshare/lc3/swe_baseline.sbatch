#!/bin/bash
# LC3 Phase 1 (and S11 evaluations): one model on one L40S with llama.cpp b13559, Local Coder on whole SWE splits.
# Server flags follow the S4 Polyglot protocol (bench/config.json): all layers on the GPU, flash attention, q8_0 KV
# cache, 65,536-token slots, 8,192 output tokens, context checkpoints; sampling and effort come from the profile.
#
#   sbatch --export=ALL,MODEL_FILE=<gguf under models/>,PROFILE=<name or .toml>,ALIAS=<served name>,RUN=<name> \
#          [SLOTS=4] [SPLITS="search gate"] [HARNESS=<.toml>] [LIMIT=N] [EXTRA="<server flags>"] swe_baseline.sbatch
#SBATCH --job-name=lc3-swe
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/baselines/logs/%x-%j.out
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
ROOT=/scratch/users/$USER
R=$ROOT/lc3/swe
L=$ROOT/llama/b13559
SERVER=$(find "$L" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH=$(dirname "$SERVER"):$(find "$L" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
SLOTS=${SLOTS:-4}
SPLITS=${SPLITS:-search gate}
OUT=$ROOT/lc3/baselines/runs/$RUN
mkdir -p "$OUT"
export TMPDIR=$(mktemp -d "/tmp/lc3-swe.${SLURM_JOB_ID}.XXXXXX")
trap 'kill ${SPID:-0} 2>/dev/null; chmod -R u+w $TMPDIR 2>/dev/null; rm -rf $TMPDIR' EXIT
PORT=$((18000 + SLURM_JOB_ID % 1000))
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$SERVER" -m "$ROOT/models/$MODEL_FILE" --alias "$ALIAS" --host 127.0.0.1 --port $PORT --jinja \
  -ngl all --fit off -fa on -ctk q8_0 -ctv q8_0 -n 8192 --ctx-checkpoints 8 --cache-ram 2048 --slots --no-webui \
  -np $SLOTS -c $((SLOTS * 65536)) ${EXTRA:-} > "$OUT/server-$SLURM_JOB_ID.log" 2>&1 &
SPID=$!
for i in $(seq 600); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "llama-server exited"; tail -30 "$OUT/server-$SLURM_JOB_ID.log"; exit 1; }
  sleep 2
done
curl -s "http://127.0.0.1:$PORT/props" | python3 -c "import json,sys; d=json.load(sys.stdin); print('slots', d.get('total_slots'), 'n_ctx', d.get('default_generation_settings',{}).get('n_ctx'))"
cd "$R/code"
ARGS=(--split $SPLITS --out "$OUT" --base-url "http://127.0.0.1:$PORT/v1" --profile "$PROFILE" --model "$ALIAS" \
      --workers $((SLOTS + 2)) --scratch "$TMPDIR")
[[ -n "${HARNESS:-}" ]] && ARGS+=(--harness-config "$HARNESS")
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
"$R/.venv/bin/python" -u -m bench.swe.batch "${ARGS[@]}"
cat "$OUT/summary.json"
