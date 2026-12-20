#!/bin/bash
# S10 Stage A (no training; the gate in handoff/tasks/S10-looped-gemma.md). Builds the fixed dev subset and the two
# looped GGUFs on a CPU node, then submits the three arms at low priority, at most two GPUs at a time, so S8 jobs
# always go first in the queue.
#   sbatch posttrain/s10_stage_a.sbatch     (from the product checkout)
#SBATCH --job-name=s10-stage-a
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
S10=$SCRATCH_ROOT/s10
GPY=${S10_PYTHON:-$SCRATCH_ROOT/s8/.venv/bin/python}  # the S8 venv carries gguf-py from llama.cpp b13146
BASE=$SCRATCH_ROOT/models/gemma-4-31B-it/gemma-4-31B-it-Q8_0.gguf
# Fixed before any run: block 6 (layers 30-35: five sliding-window layers and one global layer, 0.50-0.60 of depth)
# runs twice. Two blocks do not fit one L40S beside the retrieval models at the served 32k context.
START=30 END=36 PASSES=2
SUB=$DATA/splits/dev400-s10.jsonl
run mkdir -p "$S10/models" "$S10/logs"
[[ -s "$SUB" ]] || run "$GPY" -m posttrain.subset --questions "$DATA/splits/dev.jsonl" --n 400 --seed 0 --out "$SUB"
$DRY || sha256sum "$SUB"
$DRY || printf '%s  %s\n' d5808e5874e660a85ab45b2da00c9e3b4a003621249a333772232d1a703e4d67 "$BASE" | sha256sum -c -
declare -A WEIGHTS
for mode in naive damped; do
    out=$S10/models/gemma-4-31B-it-Q8_0-loop$START-$((END - 1))x$PASSES-$mode.gguf
    if [[ ! -s "$out" ]]; then
        run "$GPY" -m posttrain.loop_gguf --src "$BASE" --out "$out.part" --start $START --end $END \
            --passes $PASSES --mode $mode
        run mv "$out.part" "$out"
    fi
    $DRY || sha256sum "$out"
    WEIGHTS[$mode]=$out
done
FIXED=LEGAL_RAG_ROOT=$ROOT,SPLIT=dev,QUESTIONS=$SUB,K=20,RERANK=1,THRESHOLD=0,ROUTE_MIN_SCORE=0.58,ROUTE_MIN_MARGIN=0
OPTS=(--parsable -c 6 --mem 23500M --exclude=barley-02 --nice=10000)
ids=()
for arm in 1:naive 2:damped; do
    n=${arm%%:*} mode=${arm#*:}
    ids+=("$(run sbatch "${OPTS[@]}" --array=1-2%1 -t 02:00:00 -o "$S10/logs/a$n-$mode-%A_%a.out" \
        --export=ALL,$FIXED,LEGAL_RAG_WEIGHTS=${WEIGHTS[$mode]},VARIANT=loop$START-$((END - 1))x$PASSES-$mode,RUN=s10-a$n-$mode,SHARDS=2 \
        "$ROOT/farmshare/eval.sbatch" | tail -1)")
done
# A3 (thinking on, base weights) after A1 and A2, so S10 holds at most two GPUs at a time.
run sbatch "${OPTS[@]}" --dependency=afterany:${ids[0]}:${ids[1]} --array=1-4%2 -t 04:00:00 \
    -o "$S10/logs/a3-thinking-%A_%a.out" \
    --export=ALL,$FIXED,THINKING=1,MAX_TOKENS=8192,RUN=s10-a3-thinking,SHARDS=4 "$ROOT/farmshare/eval.sbatch"
