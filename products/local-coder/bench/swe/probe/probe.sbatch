#!/bin/bash
#SBATCH --job-name=lc3b-probe
#SBATCH --partition=normal
#SBATCH --array=1-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/logs/%x-%A_%a.out
# LC3-b Step 1: build and check one SWE-rebench V2.1 task image per array task (CPU only). Claude (LC3-b), 2026-12-20.
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
C=/scratch/users/$USER/lc3/swe/code/probe
IFS=$'\t' read -r ID IMAGE WD BASE < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$C/probe_tasks.tsv")
echo "task $SLURM_ARRAY_TASK_ID: $ID on $(hostname), apptainer $(apptainer --version)"
exec bash "$C/probe_task.sh" "$ID" "$IMAGE" "$WD" "$BASE"
