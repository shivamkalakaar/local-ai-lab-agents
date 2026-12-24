#!/bin/bash
# S11 search: the proposer step. Serves the proposer model (search.json [proposer]; DeepSeek V4.1 Flash on 4 L40S
# by default, as in proposer_probe.sbatch), then runs Local Coder in auto mode on a workspace with a read-only view
# of the archive and a writable copy of the current best harness (search/propose.py). The result becomes a new
# variant folder. search/drive.py sets --gpus and passes S11_ARCHIVE, S11_ITERATION, S11_ATTEMPT, S11_PARENT,
# S11_CODE and S11_PYTHON. The job books its GPU-hours and calls `next` when it ends.
#SBATCH --job-name=s11-propose
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=4
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --exclude=barley-02,oat-01
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
set -u
: "${S11_ARCHIVE:?}" "${S11_ITERATION:?}" "${S11_ATTEMPT:?}" "${S11_PARENT:?}"
ROOT=/scratch/users/$USER
CODE=${S11_CODE:-$ROOT/lc3/swe/code}
PY=${S11_PYTHON:-$ROOT/lc3/swe/.venv/bin/python}
GPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}
cleanup() {
  kill ${SPID:-0} 2>/dev/null || true
  cd "$CODE" && "$PY" -m search.drive record-job --archive "$S11_ARCHIVE" --job "$SLURM_JOB_ID" --kind propose \
    --gpus "$GPUS" --elapsed "$SECONDS" || true
  "$PY" -m search.drive next --archive "$S11_ARCHIVE" --ending-job "$SLURM_JOB_ID" || true
}
trap cleanup EXIT
cd "$CODE"
eval "$("$PY" -m search.propose env --archive "$S11_ARCHIVE")"
L=$ROOT/llama/b13559
SERVER=$(find "$L" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH=$(dirname "$SERVER"):$(find "$L" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
export LC3_SWE_ROOT=$ROOT/lc3/swe
LOG=$S11_ARCHIVE/logs/proposer-server-$SLURM_JOB_ID.log
PORT=$((19000 + SLURM_JOB_ID % 1000))
"$SERVER" -m "$ROOT/models/$PROPOSER_MODEL_FILE" --alias "$PROPOSER_ALIAS" --host 127.0.0.1 --port $PORT \
  --jinja -fa on --no-webui --parallel 1 -c "$PROPOSER_CTX" ${PROPOSER_SERVER_ARGS[@]+"${PROPOSER_SERVER_ARGS[@]}"} > "$LOG" 2>&1 &
SPID=$!
for i in $(seq 1800); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SPID 2>/dev/null || { echo "proposer server exited"; tail -30 "$LOG"; exit 1; }
  sleep 3
done
"$PY" -u -m search.propose run --archive "$S11_ARCHIVE" --iteration "$S11_ITERATION" --attempt "$S11_ATTEMPT" \
  --parent "$S11_PARENT" --base-url "http://127.0.0.1:$PORT/v1" --profile "$PROPOSER_PROFILE" \
  --model "$PROPOSER_ALIAS" --harness "$PROPOSER_HARNESS"
