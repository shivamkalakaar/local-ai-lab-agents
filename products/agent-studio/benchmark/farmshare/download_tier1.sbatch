#!/bin/bash
#SBATCH --job-name=dl-tier1
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/users/%u/rag-benchmark/dl-tier1-%j.out
# Weights for the three "tier 1" models added on 2026-12-10, checked against the SHA-256 sums Hugging Face publishes.
# Exits non-zero if any file is missing or does not match, so jobs that depend on it (afterok) never start on bad weights.
#   sbatch download_tier1.sbatch
set -uo pipefail
S=/scratch/users/$USER
export HF_HOME=$S/hf UV_CACHE_DIR=$S/uv-cache PATH=$HOME/.local/bin:$PATH
hf() { uv tool run -q --from 'huggingface_hub[cli]' hf "$@"; }
BAD=0
get() {  # repo file folder sha256
  hf download "$1" "$2" --local-dir "$S/models/$3" >/dev/null
  if echo "$4  $S/models/$3/$2" | sha256sum -c --quiet; then echo "OK $2"; else echo "SHA MISMATCH $2"; BAD=1; fi
}
get ggml-org/Qwen3.8-27B-GGUF Qwen3.8-27B-Q8_0.gguf qwen3.8-27b 33adc1230e22c8b7acfc075e4fdb0f115ce3d396c1494f7b623dea4d672660d7
get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-Q8_0.gguf gemma-4-26B-A4B-it 5f7cbd0f4564e84342fc34321a09acb54b1a3da9215124e5bf444baa6dda152c
get ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf nemotron-3.5-super-vl fe82c76e29a4af50ea8ebe577c6736fddeac9ec403eed303b688bccc4e372c4b
du -sh $S/models/qwen3.8-27b $S/models/gemma-4-26B-A4B-it $S/models/nemotron-3.5-super-vl
exit $BAD
