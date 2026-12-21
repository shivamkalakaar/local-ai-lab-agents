#!/bin/bash
# Weights and engine for the two models added on 2026-12-10, checked against the published SHA-256 sums.
# Run on a login node:
#   nohup bash ~/tinkering/cs329z-homework/agent-studio/harness_benchmark/farmshare/download_new_models.sh > ~/new-models-download.log 2>&1 &
# Qwen4 needs llama.cpp support added on 2026-12-03 (PR #33626) and fixed through 2026-12-10, newer than the
# llama-server-cuda.sif used for the first three models (build 12949). Both new models use release b13146.
set -uo pipefail
S=/scratch/users/$USER
export HF_HOME=$S/hf UV_CACHE_DIR=$S/uv-cache PATH=$HOME/.local/bin:$PATH
hf() { uv tool run -q --from 'huggingface_hub[cli]' hf "$@"; }
check() { echo "$1  $2" | sha256sum -c --quiet && echo "OK $(basename "$2")" || echo "SHA MISMATCH $2"; }

L=$S/llama/b13146; mkdir -p $L
for f in llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz; do
  [ -f $L/$f ] || curl -sSfL -o $L/$f https://github.com/ggml-org/llama.cpp/releases/download/b13146/$f
done
check 70791e56bc2887a4d1639b2080a86dfd4e47e153d3e7566e84cc75e0105594c0 $L/llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz
check 413ff751602f8c267e48c8836a08092123f1173ef3d1d93e52b673f029908d23 $L/cudart-llama-b13146-bin-ubuntu-cuda-12.8-x64.tar.gz
for f in $L/*.tar.gz; do d=${f%.tar.gz}; [ -d $d ] || { mkdir -p $d && tar -xzf $f -C $d; }; done
echo DONE llama b13146

N=$S/models/nemotron-3.5-lightning
hf download ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf --local-dir $N
check dad34ec5cb8da3147ad8666bde0d59c4c7845e5d070a8011b29108326d741a06 $N/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf
echo DONE nemotron

Q=$S/models/qwen4-35b-a3b
hf download ggml-org/Qwen4-35B-A3B-GGUF --include 'Qwen4-35B-A3B-Q8_0-0000*-of-00003.gguf' --local-dir $Q
check b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97 $Q/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
check 3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7 $Q/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf
check 1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d $Q/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf
echo DONE qwen4
du -sh $N $Q $L
echo DOWNLOADS_DONE
