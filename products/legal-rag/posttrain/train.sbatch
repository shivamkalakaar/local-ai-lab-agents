#!/bin/bash
# S8 LoRA training on one L40S, in chunks that resubmit themselves until training is complete.
#   SFT=<sft jsonl> RUN=<name> sbatch posttrain/train.sbatch     (from the product checkout)
# 1. First chunk: tokenize the whole set exactly as llama-server renders it (100 examples held out for validation
#    loss, which is monitored only; the checkpoint is chosen by dev F1).
# 2. Train 2 epochs (r 16, alpha 32, LR 1e-4, effective batch 16) with a checkpoint at each epoch end; each chunk
#    saves and stops after about 3.2 h, then this script resubmits itself and the next chunk resumes.
# 3. When training is complete, convert the epoch-end adapters to GGUF for the dev runs (served with --lora on the
#    unchanged Q8_0 base).
# Small requests (6 CPUs, 23.5 GB, 4 h) start soonest on FarmShare's GPU nodes, where CPUs and memory run out first.
#SBATCH --job-name=s8-train
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=23500M
#SBATCH --time=04:00:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
S8=${S8_DIR:-$SCRATCH_ROOT/s8}
T=$S8/.venv/bin/python
SRC=$SCRATCH_ROOT/llama/src-b13146
SFT=${SFT:?set SFT to the fine-tuning set}
RUN=${RUN:?set RUN to a run name}
DIR=$S8/runs/$RUN
mkdir -p "$DIR" "$S8/logs"
export PYTHONPATH=$ROOT TRITON_CACHE_DIR=$S8/cache/triton UNSLOTH_COMPILE_LOCATION=$S8/cache/unsloth
# Job 2154991 ran out of GPU memory at step 4 (peak 35.6 -> 39.6 -> 41.0 GB over steps 1-3): Unsloth kept one layer's
# activations in "free" memory (4.5 GB) and mixed sequence lengths fragmented the allocator. Recompute every layer
# and let the allocator grow segments instead.
export UNSLOTH_GC_KEEP_LAYERS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
model_path() { "$T" -c "import json,sys; print(json.load(open('$S8/models.json'))[sys.argv[1]]['path'])" "$1"; }
MODEL=$(model_path unsloth/gemma-4-31B-it-unsloth-bnb-4bit)
BASECFG=$(model_path unsloth/gemma-4-31B-it)
gpu_check

if [[ ! -f "$DIR/data/stats.json" ]]; then
    echo "== tokenize"
    start_server
    run "$T" -m posttrain.tokenize_sft --sft "$SFT" --server "http://127.0.0.1:$PORT" --out "$DIR/data" --check 20 --val 100
    stop_server
fi

if [[ ! -f "$DIR/train/summary.json" ]]; then
    echo "== train (chunk)"
    # A failed chunk is resubmitted once (TRIES), so one transient fault does not stop the unattended chain.
    if ! (cd "$DIR" && run "$T" -m posttrain.train --model "$MODEL" --data "$DIR/data" --out "$DIR/train" --epochs 2 \
            --grad-accum 16 --save-epochs --stop-after-seconds 11400 --resume); then
        if (( ${TRIES:-0} < 1 )); then
            run sbatch --parsable --exclude=barley-02 -o "$S8/logs/%x-%j.out" \
                --export=ALL,LEGAL_RAG_ROOT=$ROOT,SFT=$SFT,RUN=$RUN,TRIES=$(( ${TRIES:-0} + 1 )) "$ROOT/posttrain/train.sbatch"
        fi
        exit 1
    fi
fi

if [[ ! -f "$DIR/train/summary.json" ]]; then
    echo "== not finished; resubmitting"
    run sbatch --parsable --exclude=barley-02 -o "$S8/logs/%x-%j.out" \
        --export=ALL,LEGAL_RAG_ROOT=$ROOT,SFT=$SFT,RUN=$RUN,TRIES=0 "$ROOT/posttrain/train.sbatch"
    exit 0
fi

echo "== convert epoch-end adapters"
for c in "$DIR"/train/checkpoint-*; do
    epoch=$("$T" -c "import json,sys; e=json.load(open(sys.argv[1]+'/trainer_state.json'))['epoch']; print(round(e) if abs(e-round(e))<1e-6 else '')" "$c")
    [[ -n "$epoch" ]] || continue
    out="$DIR/adapter-epoch$epoch.gguf"
    [[ -f "$out" ]] || run "$T" "$SRC/convert_lora_to_gguf.py" "$c" --base "$BASECFG" --outtype f16 --outfile "$out"
done
ls -la "$DIR"/adapter-epoch*.gguf
echo "training done: $DIR"

# Unattended continuation (CHAIN=1): dev runs of both epoch checkpoints (frozen configuration, threshold 0), then
# posttrain/select.sbatch picks one by the rule fixed in posttrain/select.py and submits its test run.
if [[ "${CHAIN:-0}" == 1 && ! -f "$DIR/chain.submitted" ]]; then
    deps=()
    for e in 1 2; do
        id=$(sbatch --parsable -c 6 --mem 23500M -t 02:00:00 --exclude=barley-02 -o "$S8/logs/dev-$RUN-epoch$e-%A_%a.out" \
            --export=ALL,LEGAL_RAG_ROOT=$ROOT,LEGAL_RAG_LORA=$DIR/adapter-epoch$e.gguf,SPLIT=dev,RUN=dev-$RUN-epoch$e,K=20,RERANK=1,THRESHOLD=0,ROUTE_MIN_SCORE=0.58,ROUTE_MIN_MARGIN=0,SHARDS=8 \
            "$ROOT/farmshare/eval.sbatch")
        echo "dev run epoch $e: $id"
        deps+=("$id")
    done
    sel=$(sbatch --parsable --dependency=afterany:${deps[0]}:${deps[1]} -o "$S8/logs/%x-%j.out" \
        --export=ALL,LEGAL_RAG_ROOT=$ROOT,RUN=$RUN "$ROOT/posttrain/select.sbatch")
    echo "selection: $sel"
    echo "${deps[*]} $sel" > "$DIR/chain.submitted"
fi
