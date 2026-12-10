#!/bin/bash
#SBATCH --job-name=c1-image
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=build-%j.log
set -eo pipefail
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
set -u
cd "$SLURM_SUBMIT_DIR"
exec 9>build.lock
flock -n 9 || { echo "Another image build is active"; exit 1; }
if [[ -s image.sha256 ]]; then sha256sum -c image.sha256; exit; fi
stage=$(mktemp -d "/tmp/c1-image.$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf "$stage"' EXIT
export APPTAINER_TMPDIR=$stage/tmp APPTAINER_CACHEDIR=$stage/cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
cp -r source toolchain.def "$stage/"
git clone -q dataset.bundle "$stage/vendor"
git -C "$stage/vendor" checkout -q --detach "$(python3 -c 'import json;print(json.load(open("source/bench/config.json"))["dataset"])')"
cp /etc/ssl/certs/ca-certificates.crt "$stage/"
base=/scratch/users/$USER/sif/ubuntu-24.04.sif
sha256sum "$base" > base.sha256
# Use FarmShare's uv only to retrieve the pinned bootstrap binary.
"$HOME/.local/bin/uv" pip install --target "$stage/bootstrap" --python /usr/bin/python3 uv==0.13.0
cp "$stage/bootstrap/bin/uv" "$stage/uv"
cd "$stage"
apptainer build --fakeroot --mksquashfs-args '-processors 8' --build-arg "BASE=$base" toolchain.sif toolchain.def
# Confirm the mandatory inner command jail using an ordinary, unprivileged invocation.
apptainer exec --containall --cleanenv --pwd /opt/c1/source toolchain.sif /opt/c1/venv/bin/python -c 'from bench.execution import isolation; from pathlib import Path; assert isolation(Path("/opt/c1/cache")) == "bwrap"'
cd "$SLURM_SUBMIT_DIR"
cp "$stage/toolchain.sif" "toolchain-$SLURM_JOB_ID.partial"
mv "toolchain-$SLURM_JOB_ID.partial" toolchain.sif
sha256sum toolchain.sif > image.sha256.tmp
mv image.sha256.tmp image.sha256
cat image.sha256
