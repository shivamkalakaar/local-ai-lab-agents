#!/bin/bash
#SBATCH --job-name=feeder
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/users/%u/rag-benchmark/feeder-%j.out
# Keeps the gpu queue filled. The gpu QOS allows 32 submitted jobs per user; a batch of model runs can need more.
#   sbatch feeder.sbatch QUEUE SMOKES
# QUEUE: one job per line, "<model key> <sbatch arguments>", submitted in file order.
# SMOKES: "<model key> <smoke job id>" per line. A model's lines are submitted only after its smoke job COMPLETED;
# if the smoke ended any other way (failed, cancelled, timed out), that model's lines are skipped and logged.
# At most CAP (default 30) of our jobs sit in the gpu QOS at once, leaving room for manual reruns.
# Submitted and skipped lines are appended to QUEUE.done, so a restarted feeder carries on where it stopped.
set -uo pipefail
QUEUE=${1:?queue file}; SMOKES=${2:?smoke map}; CAP=${CAP:-30}
DONE=$QUEUE.done; touch "$DONE"
cd "$HOME/tinkering/cs329z-homework/agent-studio/harness_benchmark/farmshare"
while :; do
  left=0
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    grep -qxF -- "$line" "$DONE" && continue
    key=${line%% *}; args=${line#* }
    smoke=$(awk -v k="$key" '$1==k{print $2}' "$SMOKES")
    state=$(sacct -n -X -P -j "${smoke:-0}" -o State 2>/dev/null | head -1)
    case $state in
      COMPLETED) ;;
      PENDING|RUNNING|REQUEUED|CONFIGURING|"") left=1; continue ;;
      *) echo "$(date '+%F %T') skip $key (smoke $smoke: $state): $args"; echo "$line" >> "$DONE"; continue ;;
    esac
    if [ "$(squeue -u "$USER" -q gpu -h | wc -l)" -ge "$CAP" ]; then left=1; break; fi
    if out=$(eval sbatch "$args" 2>&1); then
      echo "$(date '+%F %T') $out: $key $args"; echo "$line" >> "$DONE"
    else
      echo "$(date '+%F %T') sbatch failed ($out): $key $args"; left=1; break
    fi
  done < "$QUEUE"
  if [ $left = 0 ]; then echo "$(date '+%F %T') queue done"; exit 0; fi
  sleep 120
done
