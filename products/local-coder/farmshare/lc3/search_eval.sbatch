#!/bin/bash
# S11 search: one harness variant on one target model (one L40S), on one stage's tasks. search/drive.py submits
# it with S11_ARCHIVE, S11_VARIANT, S11_TARGET, S11_STAGE, S11_CODE and S11_PYTHON. The server flags are the S4
# settings of swe_baseline.sbatch (tests/test_search_drive.py checks that they match). The job runs
# bench.swe.batch from the variant's code tree with --harness-config, books its GPU-hours, records the results,
# and calls `next` when it ends, whatever the outcome.
#SBATCH --job-name=s11-eval
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=barley-02,oat-01
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
: "${S11_ARCHIVE:?}" "${S11_VARIANT:?}" "${S11_TARGET:?}" "${S11_STAGE:?}"
ROOT=/scratch/users/$USER
CODE=${S11_CODE:-$ROOT/lc3/swe/code}
PY=${S11_PYTHON:-$ROOT/lc3/swe/.venv/bin/python}
cleanup() {
  kill ${SPID:-0} 2>/dev/null || true
  [[ -n "${TMPDIR:-}" && "$TMPDIR" == /tmp/s11-eval.* ]] && { chmod -R u+w "$TMPDIR" 2>/dev/null; rm -rf "$TMPDIR"; }
  cd "$CODE" && "$PY" -m search.drive next --archive "$S11_ARCHIVE" --ending-job "$SLURM_JOB_ID" || true
}
trap cleanup EXIT
cd "$CODE"
eval "$("$PY" -m search.evaluate env --archive "$S11_ARCHIVE" --variant "$S11_VARIANT" --target "$S11_TARGET" --stage "$S11_STAGE")"
[[ "${S11_SKIP:-0}" == 1 ]] && { echo "results already recorded"; exit 0; }
"$PY" -m search.evaluate start --archive "$S11_ARCHIVE" --job "$SLURM_JOB_ID" --gpus 1 \
  --variant "$S11_VARIANT" --target "$S11_TARGET" --stage "$S11_STAGE"
L=$ROOT/llama/b13559
SERVER=$(find "$L" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH=$(dirname "$SERVER"):$(find "$L" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
export LC3_SWE_ROOT=$ROOT/lc3/swe
mkdir -p "$RUN_DIR"
export TMPDIR=$(mktemp -d "/tmp/s11-eval.${SLURM_JOB_ID}.XXXXXX")
PORT=$((18000 + SLURM_JOB_ID % 1000))
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$GPU_NAME"
"$SERVER" -m "$ROOT/models/$MODEL_FILE" --alias "$ALIAS" --host 127.0.0.1 --port $PORT --jinja \
  -ngl all --fit off -fa on -ctk q8_0 -ctv q8_0 -n 8192 --ctx-checkpoints 8 --cache-ram 2048 --slots --no-webui \
  -np $SLOTS -c $((SLOTS * 65536)) ${SERVER_EXTRA[@]+"${SERVER_EXTRA[@]}"} > "$RUN_DIR/server-$SLURM_JOB_ID.log" 2>&1 &
SPID=$!
for i in $(seq 600); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "llama-server exited"; tail -30 "$RUN_DIR/server-$SLURM_JOB_ID.log"; exit 1; }
  sleep 2
done
cd "$VARIANT_CODE"
ARGS=(--split "$SPLIT" --out "$RUN_DIR" --base-url "http://127.0.0.1:$PORT/v1" --profile "$PROFILE" --model "$ALIAS" \
      --harness-config "$HARNESS" --workers $((SLOTS + 2)) --scratch "$TMPDIR")
[[ -n "$LIMIT" ]] && ARGS+=(--limit "$LIMIT")
PYTHONPATH="$VARIANT_CODE" "$PY" -u -m bench.swe.batch "${ARGS[@]}"
cd "$CODE"
"$PY" -m search.evaluate finish --archive "$S11_ARCHIVE" --variant "$S11_VARIANT" --target "$S11_TARGET" \
  --stage "$S11_STAGE" --job "$SLURM_JOB_ID" --elapsed "$SECONDS" --gpus 1 --gpu-name "$GPU_NAME"
