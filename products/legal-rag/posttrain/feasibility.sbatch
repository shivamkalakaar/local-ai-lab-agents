#!/bin/bash
# S8 feasibility test on one L40S, before any real training:
#   1. tokenize a sample (including the longest prompts) exactly as llama-server renders it, checked against the
#      server's own prompt token counts; record base replies on 3 prompts;
#   2. 10 QLoRA steps, longest examples first (peak memory, speed, loss, gradient norm);
#   3. convert the untrained and the trained adapter to GGUF with the llama.cpp b13146 converter;
#   4. serve the untrained adapter on the Q8_0 base: replies must equal the base replies exactly;
#   5. serve the trained adapter and run 5 dev questions through the Legal RAG pipeline.
# Submit from the product checkout after posttrain/setup.sbatch: SFT=<sft jsonl> sbatch posttrain/feasibility.sbatch
#SBATCH --job-name=s8-feasibility
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=23500M
#SBATCH --time=02:30:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
S8=${S8_DIR:-$SCRATCH_ROOT/s8}
T=$S8/.venv/bin/python
SRC=$SCRATCH_ROOT/llama/src-b13146
SFT=${SFT:-$DATA/sft/plain.jsonl}
OUT=$S8/feasibility-${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
export PYTHONPATH=$ROOT TRITON_CACHE_DIR=$S8/cache/triton UNSLOTH_COMPILE_LOCATION=$S8/cache/unsloth
model_path() { "$T" -c "import json,sys; print(json.load(open('$S8/models.json'))[sys.argv[1]]['path'])" "$1"; }
MODEL=$(model_path unsloth/gemma-4-31B-it-unsloth-bnb-4bit)
BASECFG=$(model_path unsloth/gemma-4-31B-it)
gpu_check

echo "== 1. tokenize and base replies"
start_server
run "$T" -m posttrain.tokenize_sft --sft "$SFT" --server "http://127.0.0.1:$PORT" --out "$OUT/data" \
    --limit 40 --longest 5 --check 10 --val 0
run "$T" -m posttrain.probe --sft "$SFT" --server "http://127.0.0.1:$PORT" --n 3 --out "$OUT/base.json"
stop_server

echo "== 2. 10 QLoRA steps"
(cd "$OUT" && run "$T" -m posttrain.train --model "$MODEL" --data "$OUT/data" --out "$OUT/train" \
    --max-steps 10 --grad-accum 1 --longest-first)

echo "== 3. adapters to GGUF"
for a in adapter-step0 adapter; do
    run "$T" "$SRC/convert_lora_to_gguf.py" "$OUT/train/$a" --base "$BASECFG" --outtype f16 --outfile "$OUT/$a.gguf"
done

echo "== 4. untrained adapter reproduces the base"
LEGAL_RAG_LORA=$OUT/adapter-step0.gguf start_server
run "$T" -m posttrain.probe --sft "$SFT" --server "http://127.0.0.1:$PORT" --n 3 --out "$OUT/step0.json"
stop_server
run "$T" -m posttrain.probe --compare "$OUT/base.json" "$OUT/step0.json"

echo "== 5. trained adapter, 5 dev questions"
awk 'NR % 262 == 1' "$DATA/splits/dev.jsonl" > "$OUT/dev5.jsonl"
LEGAL_RAG_LORA=$OUT/adapter.gguf start_server
run "$PY" -m eval.run --questions "$OUT/dev5.jsonl" --index "$DATA/index/eval-714" --mode pipeline \
    --model-url "$URL" --rerank --k 20 --route-min-score 0.58 --route-min-margin 0 --threshold 0 --gpus 1 \
    --out "$OUT/dev5"
stop_server
"$PY" - "$OUT/dev5" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(p.read_bytes()) for p in Path(sys.argv[1]).glob("*/*.json")]
for r in rows:
    print(r["id"], "claims", len(r.get("claims", [])), "errors", r.get("errors"), "seconds", r.get("seconds"))
assert len(rows) == 5 and not any(r.get("errors") for r in rows)
PY
echo "feasibility done: $OUT"
