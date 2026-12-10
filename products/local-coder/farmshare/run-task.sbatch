#!/bin/bash
#SBATCH --job-name=inkling-coder
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#
# On FarmShare: sbatch run-task.sbatch /absolute/path/to/repo "Coding request" ["test command"]
set -eo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: sbatch run-task.sbatch WORKSPACE TASK [TEST_COMMAND]" >&2
    exit 2
fi
repo=$(realpath -- "$1")
source /etc/profile >/dev/null 2>&1
module load apptainer
product=~/tinkering/local-ai-lab-agents/products/local-coder
args=(--workspace "$repo" --task "$2")
if [[ $# == 3 ]]; then args+=(--test-command "$3"); fi
exec "$product/pilot/.venv/bin/python" -u "$product/notebooks/farmshare_spike.py" "${args[@]}"
