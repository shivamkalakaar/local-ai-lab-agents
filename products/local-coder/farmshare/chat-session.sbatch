#!/bin/bash
#SBATCH --job-name=inkling-chat
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/%u/local-coder-chat/slurm-%j.out
#
# Keeps Inkling 2 Mini running on one FarmShare GPU so you can talk to the coding agent.
#   mkdir -p /scratch/users/$USER/local-coder-chat     (once)
#   sbatch chat-session.sbatch                         then, when it is running:
#   bash chat.sh ~/path/to/a/repo
# The session ends at its time limit (2 hours), or earlier with: scancel <job id>.
# It holds a GPU while it runs, and FarmShare allows 4 GPUs per user, so stop it when you are done.
#
# Server settings match the Local Coder notebook (notebooks/spike.ipynb, cell "model").
# Without a GPU (slower, but starts when the GPU queue is full):
#   sbatch -p interactive --qos=interactive --gpus=0 -c 16 --mem=48G --export=ALL,NGL=0,CTX=32768 chat-session.sbatch
# CTX must be above 8192: the agent keeps 8192 tokens free for each reply.
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
S=/scratch/users/$USER
MODEL=$S/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf
IMAGE=$S/sif/llama-server-cuda.sif
DIR=$S/local-coder-chat
mkdir -p "$DIR"
NGL=${NGL:-all}
CTX=${CTX:-65536}
THREADS=${SLURM_CPUS_PER_TASK:-4}  # llama.cpp otherwise starts one thread per core of the whole node
NV=--nv
[ "$NGL" = 0 ] && NV=
PORT=$(( 30000 + SLURM_JOB_ID % 20000 ))
LOG=$DIR/llama-$SLURM_JOB_ID.log
READY=$DIR/ready-$SLURM_JOB_ID
STAGE=/tmp/$USER-inkling-$SLURM_JOB_ID
trap 'rm -f "$READY"; rm -rf "$STAGE"' EXIT
trap 'exit 143' TERM INT  # scancel or the time limit: exit normally so the cleanup above runs

# On a GPU the server reads the model from scratch quickly (Gemma 4, 33 GB: 50 s). A CPU-only
# server reads it in small pieces from the network drive (about 13 MB/s), so for CPU tests copy
# it to the node's local disk first with parallel reads (about 240 MB/s).
if [ "$NGL" = 0 ]; then
  echo "job $SLURM_JOB_ID on $(hostname): copying the model to local disk"
  bash ~/tinkering/local-ai-lab-agents/products/local-coder/farmshare/stage_model.sh "$STAGE" "$MODEL"
  MODEL=$STAGE/$(basename "$MODEL")
fi

# The image needs LD_LIBRARY_PATH=/app, or llama-server cannot find libllama-server-impl.so.
apptainer exec $NV --env LD_LIBRARY_PATH=/app:/usr/local/cuda/lib64 --bind "$(dirname "$MODEL")" "$IMAGE" \
  /app/llama-server -m "$MODEL" --host 127.0.0.1 --port "$PORT" --alias thinkingmachines/inkling-2-mini \
  -ngl "$NGL" -t "$THREADS" --fit off -c "$CTX" -np 1 -fa on -ctk q8_0 -ctv q8_0 --reasoning-effort medium -n 8192 \
  --temp 1 --top-p 1 --top-k 0 --min-p 0 --ctx-checkpoints 8 --cache-ram 2048 >"$LOG" 2>&1 &
SERVER=$!

echo "job $SLURM_JOB_ID on $(hostname): loading Inkling 2 Mini (ngl=$NGL, context $CTX, $THREADS threads)"
for _ in $(seq 1 300); do
  if curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then
    echo "$SLURM_JOB_ID $(hostname) $PORT" >"$READY"
    echo "ready on $(hostname):$PORT. On the login node, run: bash chat.sh <workspace>"
    wait "$SERVER"
    exit $?
  fi
  if ! kill -0 "$SERVER" 2>/dev/null; then
    echo "llama-server stopped while loading. Last lines of $LOG:"
    tail -20 "$LOG"
    exit 1
  fi
  sleep 2
done
echo "llama-server was not ready after 10 minutes. See $LOG"
exit 1
