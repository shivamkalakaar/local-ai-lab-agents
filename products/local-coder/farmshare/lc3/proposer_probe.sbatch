#!/bin/bash
# LC3 proposer feasibility (plan Phase 0 step 5): DeepSeek V4.1 Flash 1214 UD-Q4_K_XL on 4x L40S with experts and
# the engram table offloaded as llama.cpp's --fit and --lazy-mode decide (no -ngl: an explicit -ngl disables --fit),
# then Muse Glimmer 1.5 Q8_0 as the fallback. SKIP_GLIMMER=1 runs DeepSeek only.
#SBATCH --job-name=lc3-probe
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=4
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/proposer/logs/probe-%j.out
set -euo pipefail
ROOT=/scratch/users/$USER
L=$ROOT/llama/b13559
SERVER=$(find "$L" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH=$(dirname "$SERVER"):$(find "$L" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
OUT=$ROOT/lc3/proposer/results/$SLURM_JOB_ID
IN=$ROOT/lc3/proposer/inputs
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -g | head -2
df -h /tmp | tail -1
"$SERVER" --version 2>&1 | head -2

DS=$(ls $ROOT/models/deepseek-v4.1-flash-1214/UD-Q4_K_XL/*00001-of-*.gguf | head -1)
python3 $ROOT/lc3/proposer/proposer_probe.py --label deepseek-v4.1-flash-q4 --server "$SERVER" --model "$DS" \
  --extra "--load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd.weight=CPU -t 48 --chat-template-kwargs '{\"reasoning_effort\":75}' --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0" \
  --ctx 131072 --inputs "$IN" --out "$OUT" || echo "deepseek probe failed"

if [[ "${SKIP_GLIMMER:-0}" == 1 ]]; then ls -la "$OUT"; exit 0; fi
GL=$ROOT/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Q8_0.gguf
CUDA_VISIBLE_DEVICES=0 python3 $ROOT/lc3/proposer/proposer_probe.py --label muse-glimmer-1.5-q8 --server "$SERVER" \
  --model "$GL" --extra "-ngl 999 -t 12" --ctx 131072 --inputs "$IN" --out "$OUT" --port 18081 || echo "glimmer probe failed"
ls -la "$OUT"
