#!/bin/bash
# Model weights to scratch (purged after 90 days without changes). Run on a login node:
#   nohup bash ~/tinkering/cs329z-homework/agent-studio/harness_benchmark/farmshare/download.sh > ~/benchmark-download.log 2>&1 &
set -uo pipefail
S=/scratch/users/$USER
export HF_HOME=$S/hf UV_CACHE_DIR=$S/uv-cache PATH=$HOME/.local/bin:$PATH
hf() { uv tool run -q --from 'huggingface_hub[cli]' hf "$@"; }
hf download unsloth/gemma-4-31B-it-GGUF gemma-4-31B-it-Q8_0.gguf --local-dir $S/models/gemma-4-31B-it && echo DONE gemma
hf download ggml-org/gpt-oss-120b-GGUF --include '*MXFP4*' --local-dir $S/models/gpt-oss-120b && echo DONE gpt-oss
hf download unsloth/Mistral-Small-4-119B-2603-GGUF --include 'MXFP4_MOE/*' --local-dir $S/models/mistral-small-4 && echo DONE mistral
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir $S/models/inkling-2-mini && echo DONE inkling
du -sh $S/models/*
echo DOWNLOADS_DONE
