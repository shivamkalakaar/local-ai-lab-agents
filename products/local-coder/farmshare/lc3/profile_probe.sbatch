#!/bin/bash
# LC3 Phase 1: profile checks for the candidate target models on llama.cpp b13559 (one GPU, models one after another).
#SBATCH --job-name=lc3-profiles
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/baselines/logs/profiles-%j.out
set -euo pipefail
ROOT=/scratch/users/$USER
L=$ROOT/llama/b13559
SERVER=$(find "$L" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH=$(dirname "$SERVER"):$(find "$L" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
OUT=$ROOT/lc3/baselines/profiles/$SLURM_JOB_ID
mkdir -p "$OUT"
M=$ROOT/models
probe() { python3 $ROOT/lc3/baselines/profile_probe.py --label "$1" --server "$SERVER" --model "$2" --out "$OUT" || echo "probe failed: $1"; }
probe inkling-2-mini "$M/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf"
probe muse-glimmer-1.5 "$M/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Q8_0.gguf"
probe gemma-4-31b "$M/gemma-4-31B-it/gemma-4-31B-it-Q8_0.gguf"
for f in $M/devstral-small-2-24b/*.gguf; do [[ -f $f ]] && probe devstral-small-2 "$f"; done
for f in $M/nemotron-cascade-3-30b/*.gguf; do [[ -f $f ]] && probe nemotron-cascade-3 "$f"; done
ls -la "$OUT"
