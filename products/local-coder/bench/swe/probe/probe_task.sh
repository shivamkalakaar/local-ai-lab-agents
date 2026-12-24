#!/bin/bash
# LC3-b Step 1 probe for one SWE-rebench V2.1 task on a FarmShare CPU node (no root, no subuid entry).
#   1. docker:// image -> SIF: time, size, Docker Hub pull budget before and after.
#   2. How a command runs: SIF read-only, SIF + writable overlay dir, unpacked sandbox --writable,
#      and SIF with a host repo copy bound at the workdir; each with and without --fakeroot.
#   3. Network isolation without root: --net --network none.
#   4. Git hygiene of the repo in the image (HEAD vs base_commit, refs, commits after base).
#   5. The dataset's own verifier (tests/test.sh + grade.py) on an empty patch and on the gold patch,
#      each in a freshly unpacked container with no network; grade.py is also run on the host.
# Usage: probe_task.sh ID IMAGE WORKDIR BASE_COMMIT   (results in $R/probe/ID/). Claude (LC3-b), 2026-12-20.
set -uo pipefail
ID=$1; IMAGE=$2; WD=$3; BASE=$4
R=/scratch/users/$USER/lc3/swe
SIF=$R/sif/$ID.sif; TASK=$R/tasks/$ID; OUT=$R/probe/$ID
L=$(mktemp -d "/tmp/lc3swe.${SLURM_JOB_ID:-x}.XXXXXX")
cleanup() { chmod -R u+w "$L" 2>/dev/null; rm -rf "$L"; }
trap cleanup EXIT
mkdir -p "$R/sif" "$OUT"
rm -rf "${OUT:?}"/*
export APPTAINER_CACHEDIR=$L/cache APPTAINER_TMPDIR=$L/tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
kv() { echo "$1=$2" | tee -a "$OUT/result.env"; }
now() { date +%s.%N; }
since() { python3 -c "import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 1))" "$1" "$(now)"; }
kv node "$(hostname)"; kv kernel "$(uname -r)"; kv cpus "$(nproc)"
kv tmp_free_bytes "$(df -B1 --output=avail /tmp | tail -1 | tr -d ' ')"

# Docker Hub anonymous pull budget (HEAD requests on ratelimitpreview/test do not count as pulls).
ratelimit() {
  local tok
  tok=$(curl -s -m 30 "https://auth.docker.io/token?service=registry.docker.io&scope=repository:ratelimitpreview/test:pull" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])' 2>/dev/null) || return 0
  curl -s -m 30 --head -H "Authorization: Bearer $tok" https://registry-1.docker.io/v2/ratelimitpreview/test/manifests/latest \
    | tr -d '\r' | grep -i '^ratelimit-' | sed 's/^/  /'
}
echo "ratelimit before:"; ratelimit | tee "$OUT/ratelimit-before.txt"

# 1. Build. containers/image refuses name:tag@digest, so pull by name@digest only.
NAME=${IMAGE%@*}; DIGEST=${IMAGE#*@}; REF=${NAME%%:*}@$DIGEST
kv ref "$REF"
t=$(now)
apptainer build --force "$SIF" "docker://$REF" > "$OUT/build.log" 2>&1; kv build_rc $?
kv build_s "$(since "$t")"
kv sif_bytes "$(stat -c %s "$SIF" 2>/dev/null || echo 0)"
kv layer_cache_bytes "$(du -sb "$APPTAINER_CACHEDIR" | cut -f1)"
rm -rf "$APPTAINER_CACHEDIR"; mkdir -p "$APPTAINER_CACHEDIR"
echo "ratelimit after:"; ratelimit | tee "$OUT/ratelimit-after.txt"
[ -s "$SIF" ] || { echo "build failed"; tail -20 "$OUT/build.log"; exit 1; }
sha256sum "$SIF" | cut -d' ' -f1 > "$OUT/sif.sha256"

t=$(now)
apptainer build --sandbox "$L/rootfs" "$SIF" > "$OUT/unpack.log" 2>&1; kv unpack_rc $?
kv unpack_s "$(since "$t")"
kv sandbox_bytes "$(du -sb "$L/rootfs" | cut -f1)"

# 2. Exec modes. P prints identity, whether /root is readable, HEAD, and whether the repo is writable.
P='echo "uid=$(id -u) home=$HOME"; (ls /root >/dev/null 2>&1 && echo rootdir=readable) || echo rootdir=denied
cd '"$WD"' && echo "head=$(git rev-parse HEAD 2>&1 | tail -1)"
(touch .lc3probe && rm -f .lc3probe && echo repo_write=ok) 2>/dev/null || echo repo_write=fail
(mkdir -p "$HOME/.cache/lc3" && echo home_write=ok) 2>/dev/null || echo home_write=fail'
cp -a "$L/rootfs$WD" "$L/repo"   # host copy of the repo for the bind mode
run_mode() {  # name, then apptainer exec args up to the image
  local name=$1; shift
  mkdir -p "$L/w-$name"
  timeout 180 apptainer exec --containall --cleanenv --workdir "$L/w-$name" "$@" bash -c "$P" > "$OUT/exec-$name.txt" 2>&1
  local rc=$?
  kv "exec_${name}_rc" $rc
  sed "s/^/  [$name] /" "$OUT/exec-$name.txt" | grep -v '^  \[.*\] *$' | head -12
}
run_mode sif "$SIF"
run_mode sif_fakeroot --fakeroot "$SIF"
mkdir -p "$L/ovl"; run_mode overlay --overlay "$L/ovl" "$SIF"
mkdir -p "$L/ovl2"; run_mode overlay_fakeroot --fakeroot --overlay "$L/ovl2" "$SIF"
run_mode sandbox --writable "$L/rootfs"
run_mode sandbox_fakeroot --fakeroot --writable "$L/rootfs"
run_mode bind --bind "$L/repo:$WD" "$SIF"
run_mode bind_fakeroot --fakeroot --bind "$L/repo:$WD" "$SIF"

# 3. Network. TCP to 1.1.1.1:443 and a DNS lookup, with and without --net --network none.
N='(timeout 5 bash -c "exec 3<>/dev/tcp/1.1.1.1/443" 2>/dev/null && echo tcp=open) || echo tcp=blocked
(getent hosts pypi.org >/dev/null 2>&1 && echo dns=ok) || echo dns=fail
echo "ifaces=$(tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d " " | tr "\n" " ")"'
net_mode() {
  local name=$1; shift
  mkdir -p "$L/n-$name"
  timeout 60 apptainer exec --containall --cleanenv --workdir "$L/n-$name" "$@" bash -c "$N" > "$OUT/net-$name.txt" 2>&1
  kv "net_${name}_rc" $?
  sed "s/^/  [net $name] /" "$OUT/net-$name.txt" | head -6
}
net_mode default --writable "$L/rootfs"
net_mode none --net --network none --writable "$L/rootfs"
net_mode none_fakeroot --fakeroot --net --network none --writable "$L/rootfs"
net_mode none_sif --net --network none "$SIF"

# 4. Git hygiene, read with the host's git on the unpacked repo.
(
  cd "$L/rootfs$WD" || exit 0
  g() { git -c safe.directory='*' "$@"; }
  echo "head=$(g rev-parse HEAD)"; echo "base=$BASE"
  echo "head_is_base=$([ "$(g rev-parse HEAD)" = "$BASE" ] && echo yes || echo no)"
  echo "shallow=$(g rev-parse --is-shallow-repository)"
  echo "commits_from_head=$(g rev-list --count HEAD)"
  echo "commits_all_refs=$(g rev-list --count --all)"
  echo "commits_after_base=$(g rev-list --count --all --not "$BASE")"
  echo "tags=$(g tag | wc -l)"; echo "refs=$(g for-each-ref | wc -l)"
  echo "remotes=$(g remote | wc -l)"; echo "stash=$(g stash list | wc -l)"
  echo "reflog_entries=$(g reflog --all 2>/dev/null | wc -l)"
  echo "dirty_files=$(g status --porcelain | wc -l)"
  echo "unreachable_commits=$(timeout 300 git -c safe.directory='*' fsck --unreachable --no-reflogs 2>/dev/null | grep -c 'unreachable commit')"
  echo "refs_list:"; g for-each-ref --format='  %(refname)' | head -10
  echo "packed_refs=$(wc -l < .git/packed-refs 2>/dev/null || echo 0)"
  g count-objects -vH | sed 's/^/  /'
) > "$OUT/git.txt" 2>&1
sed 's/^/  [git] /' "$OUT/git.txt"

# 5. The dataset's verifier, run as Harbor runs it, in a fresh container per run, network off.
grade() {  # name, patch (empty|gold), fakeroot (yes|no), net (none|on)
  local name=$1 patch=$2 fr=$3 net=$4 g="$L/g-$1" args=(--containall --cleanenv --writable)
  [ "$fr" = yes ] && args+=(--fakeroot)
  [ "$net" = none ] && args+=(--net --network none)
  local t0; t0=$(now)
  apptainer build --sandbox "$g" "$SIF" > /dev/null 2>&1
  kv "grade_${name}_fresh_unpack_s" "$(since "$t0")"
  mkdir -p "$g/tests" "$g/solution" "$g/logs/verifier" "$L/wg-$name"
  cp -a "$TASK/tests/." "$g/tests/"; cp -a "$TASK/solution/." "$g/solution/"
  if [ "$patch" = gold ]; then
    timeout 600 apptainer exec "${args[@]}" --workdir "$L/wg-$name" "$g" bash /solution/solve.sh > "$OUT/grade-$name-solve.log" 2>&1
    kv "grade_${name}_solve_rc" $?
  fi
  t0=$(now)
  timeout 2700 apptainer exec "${args[@]}" --workdir "$L/wg-$name" "$g" bash /tests/test.sh > "$OUT/grade-$name-test.out" 2>&1
  kv "grade_${name}_test_rc" $?
  kv "grade_${name}_test_s" "$(since "$t0")"
  mkdir -p "$OUT/grade-$name"; cp -a "$g/logs/verifier/." "$OUT/grade-$name/" 2>/dev/null
  kv "grade_${name}_reward_container" "$(cat "$g/logs/verifier/reward.txt" 2>/dev/null || echo missing)"
  if [ -s "$OUT/grade-$name/test_output.log" ]; then
    python3 -I -S "$TASK/tests/grade.py" "$TASK/tests/config.json" "$OUT/grade-$name/test_output.log" \
      "$OUT/grade-$name/host-report.json" "$OUT/grade-$name/host-results.json" > "$OUT/grade-$name/host-grade.out" 2>&1
    kv "grade_${name}_pass_host" "$([ $? -eq 0 ] && echo 1 || echo 0)"
  else
    kv "grade_${name}_pass_host" "no_log"
  fi
  grep -m3 -E 'TEST_PATCH_APPLY_FAILED|GRADER_PYTHON_UNAVAILABLE|test_cmd exit code' "$OUT/grade-$name-test.out" | sed "s/^/  [grade $name] /"
  chmod -R u+w "$g" 2>/dev/null; rm -rf "$g"
}
grade empty_fr empty yes none
grade gold_fr gold yes none
grade gold_plain gold no none
grep -q '^grade_gold_fr_pass_host=1' "$OUT/result.env" || grade gold_fr_neton gold yes on

kv total_job_s "$SECONDS"
echo "done: $OUT"
