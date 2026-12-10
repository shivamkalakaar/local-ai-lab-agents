#!/bin/bash
#SBATCH --job-name=c1-check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=check-%j.log
MODE=check
source "$SLURM_SUBMIT_DIR/job.sh"
