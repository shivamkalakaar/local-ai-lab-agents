#!/bin/bash
#SBATCH --job-name=c1-shard
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=1-1
#SBATCH --output=gpu-%A-%a.log
MODE=${1:?Pass smoke or full}
source "$SLURM_SUBMIT_DIR/job.sh"
