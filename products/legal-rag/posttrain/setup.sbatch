#!/bin/bash
# S8 setup (CPU): training environment, Gemma 4 31B weights for training, and the llama.cpp b13146 converter.
# Submit from the product checkout: sbatch posttrain/setup.sbatch
#SBATCH --job-name=s8-setup
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
ROOT=${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
SCRATCH_ROOT=${LEGAL_RAG_SCRATCH:-/scratch/users/$USER}
S8=${S8_DIR:-$SCRATCH_ROOT/s8}
UV=${UV:-$HOME/.local/bin/uv}
SRC=$SCRATCH_ROOT/llama/src-b13146
export UV_CACHE_DIR=$SCRATCH_ROOT/uv-cache HF_HUB_CACHE=$SCRATCH_ROOT/hf/hub HF_XET_CACHE=$SCRATCH_ROOT/hf/xet
mkdir -p "$S8"
cd "$ROOT"

# 1. Environment. Unsloth needs a GPU to import, so only the other packages are imported here.
[[ -x "$S8/.venv/bin/python" ]] || "$UV" venv --python 3.12 "$S8/.venv"
"$UV" pip install --python "$S8/.venv/bin/python" -r posttrain/requirements.txt
# xformers needs mslk built for the same CUDA and torch release (torch 2.14.1+cu130 -> mslk 1.4.0; PyPI mslk is an empty
# placeholder). It loads only on GPU nodes (libcuda.so.1).
"$UV" pip install --python "$S8/.venv/bin/python" --reinstall-package mslk \
    --index-url https://download.pytorch.org/whl/cu130 "mslk==1.4.0"

# 2. llama.cpp source at the serving release, for convert_lora_to_gguf.py and its gguf package.
if [[ ! -f "$SRC/convert_lora_to_gguf.py" ]]; then
    mkdir -p "$SRC"
    curl -fsSL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13146 | tar -xz -C "$SRC" --strip-components=1
fi
"$UV" pip install --python "$S8/.venv/bin/python" "$SRC/gguf-py"

# 3. Weights. Training loads Unsloth's 4-bit copy; the converter reads the configuration and tokenizer of the
#    full-precision repository at the commit whose template matches the served Q8_0 file (S8-training-stack.md).
"$S8/.venv/bin/python" - "$S8" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
s8 = Path(sys.argv[1])
pins = {"unsloth/gemma-4-31B-it-unsloth-bnb-4bit": "8e256fc6d63003fc0ca8c91b976e6dcc38433385",
        "unsloth/gemma-4-31B-it": "51c9f6265ea38755c708a6e356dfc1af4a436e35"}
small = ["*.json", "*.jinja", "tokenizer*", "*.model"]
paths = {}
for repo, rev in pins.items():
    info = HfApi().model_info(repo, revision=rev)
    assert not info.gated and info.card_data.get("license") == "apache-2.0", repo
    patterns = None if repo.endswith("bnb-4bit") else small
    paths[repo] = snapshot_download(repo, revision=rev, allow_patterns=patterns)
    print(repo, rev, paths[repo])
(s8 / "models.json").write_text(json.dumps({r: {"revision": pins[r], "path": p} for r, p in paths.items()}, indent=1))
PY

# 4. Versions for the record. No imports: transformers pulls in torchao and mslk, which need the CUDA driver and so
#    load only on GPU nodes (the feasibility job imports everything there).
"$S8/.venv/bin/python" - <<'PY'
import importlib.metadata as m
for p in ["torch", "unsloth", "unsloth_zoo", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets", "gguf"]:
    print(p, m.version(p))
PY
echo "setup done"
