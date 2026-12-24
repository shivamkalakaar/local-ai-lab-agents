#!/bin/bash
# Fetch the Harbor task folders (verifier and reference files) for the probe tasks from the public
# ibragim-bad/SWE-rebench-V2.1-harbor dataset. No token. Usage: fetch_tasks.sh probe_tasks.tsv OUT_DIR
# LC3-b Step 1, Claude, 2026-12-20.
set -euo pipefail
LIST=$1; OUT=$2
BASE=https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1-harbor/resolve/main/tasks
FILES=(task.toml instruction.md solution/solve.sh solution/gold.patch tests/test.sh tests/test.patch tests/grade.py tests/config.json)
while IFS=$'\t' read -r id _; do
  [ -n "$id" ] || continue
  for f in "${FILES[@]}"; do
    mkdir -p "$OUT/$id/$(dirname "$f")"
    curl -sfL --retry 3 -m 120 -o "$OUT/$id/$f" "$BASE/$id/$f"
  done
  echo "$id: $(du -sh "$OUT/$id" | cut -f1)"
done < "$LIST"
