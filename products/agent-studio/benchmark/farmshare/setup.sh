#!/bin/bash
# One-time FarmShare setup for the RAG benchmark. Run on a login node:
#   nohup bash ~/tinkering/cs329z-homework/agent-studio/harness_benchmark/farmshare/setup.sh > ~/benchmark-setup.log 2>&1 &
# Same package versions as the Mac runs (the two requirements files are pip freezes from there).
set -euo pipefail
if ! type module >/dev/null 2>&1; then set +u; source /etc/profile >/dev/null 2>&1 || true; set -u; fi  # Lmod loads only in login shells
S=/scratch/users/$USER
HERE=~/tinkering/cs329z-homework/agent-studio/harness_benchmark/farmshare
export APPTAINER_CACHEDIR=$S/apptainer-cache UV_CACHE_DIR=$S/uv-cache UV_LINK_MODE=copy
mkdir -p $S/sif $S/models $S/hf $S/rag-benchmark
command -v uv >/dev/null || [ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH

echo "== venvs"
cd ~/tinkering/cs329z-homework/hw1
uv venv -q --clear --python-preference only-managed --python 3.13 .venv
uv pip install -q --python .venv/bin/python -r $HERE/hw1-requirements.txt
cd ~/tinkering/local-ai-lab-agents/products/local-coder/pilot
uv venv -q --clear --python-preference only-managed --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r $HERE/mini-requirements.txt -e vendor/mini-swe-agent

echo "== images"
module load apptainer
[ -f $S/sif/ubuntu-24.04.sif ] || apptainer pull $S/sif/ubuntu-24.04.sif docker://ubuntu:24.04
[ -f $S/sif/llama-server-cuda.sif ] || apptainer pull $S/sif/llama-server-cuda.sif docker://ghcr.io/ggml-org/llama.cpp:server-cuda
ls -la $S/sif
echo SETUP_DONE
