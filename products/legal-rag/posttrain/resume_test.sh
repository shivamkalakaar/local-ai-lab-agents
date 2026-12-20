#!/bin/bash
# Check of chunked training on the feasibility data: chunk 1 stops early with a checkpoint, chunk 2 resumes and
# finishes. Run as a short GPU job: sbatch -p gpu --gpus 1 -c 6 --mem 23500M -t 40 posttrain/resume_test.sh <data dir>
set -euo pipefail
S8=${S8_DIR:-/scratch/users/$USER/s8}
T=$S8/.venv/bin/python
DATA=${1:?tokenized data directory}
export PYTHONPATH=${SLURM_SUBMIT_DIR:-$PWD} TRITON_CACHE_DIR=$S8/cache/triton UNSLOTH_COMPILE_LOCATION=$S8/cache/unsloth HF_HUB_OFFLINE=1
MODEL=$("$T" -c "import json; print(json.load(open('$S8/models.json'))['unsloth/gemma-4-31B-it-unsloth-bnb-4bit']['path'])")
R=$S8/resume-test-${SLURM_JOB_ID:-local}
mkdir -p "$R"
cd "$R"
common=(-m posttrain.train --model "$MODEL" --data "$DATA" --out "$R/train" --max-steps 6 --grad-accum 1 --save-steps 2 --resume)
"$T" "${common[@]}" --stop-after-seconds 45
[[ ! -f "$R/train/summary.json" ]] && echo "chunk 1 stopped early as intended: $(ls "$R/train" | tr '\n' ' ')"
"$T" "${common[@]}"
"$T" - "$R/train" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
s = json.loads((d / "summary.json").read_text())
steps = [json.loads(l)["step"] for l in (d / "metrics.jsonl").read_text().splitlines() if '"loss"' in l]
print("resume test: final steps", s["steps"], "logged steps", steps)
assert s["steps"] == 6 and sorted(set(steps)) == list(range(1, 7)), "resume did not continue where it stopped"
PY
echo "resume test passed"
