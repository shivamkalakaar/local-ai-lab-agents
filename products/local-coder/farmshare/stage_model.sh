#!/bin/bash
# Copy model files from FarmShare scratch (a network drive) to this node's local disk, reading
# in parallel, so the model server loads from local disk.
#   stage_model.sh DEST_DIR FILE [FILE ...]
# Measured on 2026-12-03: the server loading straight from scratch read about 13 MB/s; one
# sequential reader got about 50 MB/s; eight parallel readers got about 240 MB/s together.
# After the copy, 1 MiB at 16 evenly spaced offsets is compared with the source.
set -euo pipefail
DEST=$1
shift
STREAMS=${STAGE_STREAMS:-8}
BS=$((16 * 1024 * 1024))
mkdir -p "$DEST"
for SRC in "$@"; do
  OUT=$DEST/$(basename "$SRC")
  SIZE=$(stat -c %s "$SRC")
  if [ -f "$OUT.done" ] && [ "$(stat -c %s "$OUT")" = "$SIZE" ]; then
    continue
  fi
  rm -f "$OUT.done"
  truncate -s "$SIZE" "$OUT"
  BLOCKS=$(( (SIZE + BS - 1) / BS ))
  PER=$(( (BLOCKS + STREAMS - 1) / STREAMS ))
  T0=$(date +%s)
  PIDS=()
  for k in $(seq 0 $((STREAMS - 1))); do
    dd if="$SRC" of="$OUT" bs=$BS skip=$((k * PER)) seek=$((k * PER)) count=$PER \
      iflag=fullblock conv=notrunc status=none &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do
    wait "$p"
  done
  for i in $(seq 0 15); do
    OFF=$(( SIZE / 16 * i / 1048576 ))
    if ! cmp -s <(dd if="$SRC" bs=1M skip=$OFF count=1 status=none) <(dd if="$OUT" bs=1M skip=$OFF count=1 status=none); then
      echo "stage_model: copy of $(basename "$SRC") differs at $OFF MiB" >&2
      exit 1
    fi
  done
  touch "$OUT.done"
  SECS=$(( $(date +%s) - T0 ))
  echo "staged $(basename "$SRC"): $((SIZE / 1048576)) MiB in ${SECS} s"
done
