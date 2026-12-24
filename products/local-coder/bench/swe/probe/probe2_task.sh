#!/bin/bash
# LC3-b Step 1 follow-up probe on the SIFs built by probe_task.sh. Findings from probe 1: --fakeroot preloads the
# host's libfakeroot.so and fails on images with glibc < 2.38; Go's module cache sits under /root, so a non-root
# HOME makes `go test` try the network. This probe tests:
#   a. --fakeroot --ignore-fakeroot-command (root-mapped user namespace, no preload) on the SIF, with an overlay dir;
#   b. the dataset verifier, network off, fresh container per run, in two runtimes:
#      sandbox: unpacked sandbox --writable, our own uid, HOME=/root;
#      overlay: SIF + fresh --overlay dir + --fakeroot --ignore-fakeroot-command (uid 0, HOME=/root).
#      Tests and reference files are bind-mounted read-only only for the grading run.
# Usage: probe2_task.sh ID WORKDIR. Claude (LC3-b), 2026-12-20.
set -uo pipefail
ID=$1; WD=$2
R=/scratch/users/$USER/lc3/swe
SIF=$R/sif/$ID.sif; TASK=$R/tasks/$ID; OUT=$R/probe2/$ID
L=$(mktemp -d "/tmp/lc3swe2.${SLURM_JOB_ID:-x}.XXXXXX")
cleanup() { chmod -R u+w "$L" 2>/dev/null; rm -rf "$L"; }
trap cleanup EXIT
mkdir -p "$OUT"; rm -rf "${OUT:?}"/*
kv() { echo "$1=$2" | tee -a "$OUT/result.env"; }
now() { date +%s.%N; }
since() { python3 -c "import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 1))" "$1" "$(now)"; }
kv node "$(hostname)"
RM=(--fakeroot --ignore-fakeroot-command)

P='echo "uid=$(id -u) home=$HOME"; cd '"$WD"' && echo "head=$(git rev-parse HEAD 2>&1 | tail -1)"
(touch .lc3probe && rm -f .lc3probe && echo repo_write=ok) 2>/dev/null || echo repo_write=fail
(mkdir -p /root/.cache/lc3probe && echo rootdir_write=ok) 2>/dev/null || echo rootdir_write=fail
(timeout 5 bash -c "exec 3<>/dev/tcp/1.1.1.1/443" 2>/dev/null && echo tcp=open) || echo tcp=blocked'
mode() {
  local name=$1; shift
  mkdir -p "$L/w-$name"
  timeout 120 apptainer exec --containall --cleanenv --no-home --workdir "$L/w-$name" "$@" env HOME=/root bash -c "$P" \
    > "$OUT/exec-$name.txt" 2>&1
  kv "exec_${name}_rc" $?
  grep -v '^$' "$OUT/exec-$name.txt" | sed "s/^/  [$name] /" | head -8
}
mode rootmapped_sif "${RM[@]}" "$SIF"
mkdir -p "$L/o1"; mode rootmapped_overlay "${RM[@]}" --overlay "$L/o1" "$SIF"
mkdir -p "$L/o2"; mode rootmapped_overlay_netnone "${RM[@]}" --net --network none --overlay "$L/o2" "$SIF"
mkdir -p "$L/o3"; mode plain_overlay --overlay "$L/o3" "$SIF"

grade() {  # name, runtime (sandbox|overlay), patch (empty|gold)
  local name=$1 rt=$2 patch=$3 root args t0 v="$L/v-$1"
  mkdir -p "$v" "$L/wg-$name"
  t0=$(now)
  if [ "$rt" = sandbox ]; then
    root="$L/g-$name"; apptainer build --sandbox "$root" "$SIF" > /dev/null 2>&1
    mkdir -p "$root/tests" "$root/solution" "$root/logs/verifier"
    args=(--writable); img=$root
  else
    mkdir -p "$L/ov-$name"; args=("${RM[@]}" --overlay "$L/ov-$name"); img=$SIF
  fi
  kv "grade_${name}_prepare_s" "$(since "$t0")"
  local common=(--containall --cleanenv --no-home --net --network none --workdir "$L/wg-$name" "${args[@]}")
  if [ "$patch" = gold ]; then
    timeout 600 apptainer exec "${common[@]}" -B "$TASK/solution:/solution:ro" "$img" env HOME=/root bash /solution/solve.sh \
      > "$OUT/grade-$name-solve.log" 2>&1
    kv "grade_${name}_solve_rc" $?
  fi
  t0=$(now)
  timeout 2700 apptainer exec "${common[@]}" -B "$TASK/tests:/tests:ro" -B "$v:/logs/verifier" "$img" env HOME=/root bash /tests/test.sh \
    > "$OUT/grade-$name-test.out" 2>&1
  kv "grade_${name}_test_rc" $?
  kv "grade_${name}_test_s" "$(since "$t0")"
  mkdir -p "$OUT/grade-$name"; cp "$v"/* "$OUT/grade-$name/" 2>/dev/null
  kv "grade_${name}_reward_container" "$(cat "$v/reward.txt" 2>/dev/null || echo missing)"
  if [ -s "$v/test_output.log" ]; then
    python3 -I -S "$TASK/tests/grade.py" "$TASK/tests/config.json" "$v/test_output.log" \
      "$OUT/grade-$name/host-report.json" "$OUT/grade-$name/host-results.json" > "$OUT/grade-$name/host-grade.out" 2>&1
    local prc=$?
    kv "grade_${name}_pass_host" "$([ $prc -eq 0 ] && echo 1 || echo 0)"
    tail -2 "$OUT/grade-$name/host-grade.out" | sed "s/^/  [grade $name] /"
  else
    kv "grade_${name}_pass_host" no_log
  fi
  grep -m3 -E 'TEST_PATCH_APPLY_FAILED|GRADER_PYTHON_UNAVAILABLE|test_cmd exit code|rror' "$OUT/grade-$name-test.out" | sed "s/^/  [grade $name] /"
  chmod -R u+w "$L/g-$name" "$L/ov-$name" 2>/dev/null; rm -rf "$L/g-$name" "$L/ov-$name"
}
grade sandbox_empty sandbox empty
grade sandbox_gold sandbox gold
grade overlay_empty overlay empty
grade overlay_gold overlay gold
kv total_job_s "$SECONDS"
echo "done: $OUT"
