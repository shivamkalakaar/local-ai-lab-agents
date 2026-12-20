#!/bin/bash
# After the hinted (STaR) re-run: check that it covered every question it was given, then build the fine-tuning set
# from the plain and hinted runs with eval/sft_build.py (selection rules fixed in the S8 plan).
#   OUT=<sft jsonl> sbatch --dependency=afterany:<hinted job> posttrain/build_sft.sbatch
#SBATCH --job-name=s8-build-sft
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
source "${LEGAL_RAG_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/farmshare/common.sh"
OUT=${OUT:?set OUT to the output jsonl}
have=$(find "$DATA/runs/train-hinted" -mindepth 2 -name '*.json' | wc -l)
want=$(grep -c . "$DATA/splits/train-hint.jsonl")
if [[ "$have" -ne "$want" ]]; then
    echo "hinted run incomplete: $have of $want questions" >&2
    exit 1
fi
run "$PY" -m eval.sft_build --gold "$DATA/splits/gold/train.jsonl" --plain "$DATA/runs/train-plain" \
    --hinted "$DATA/runs/train-hinted" --out "$OUT"
wc -l "$OUT"
