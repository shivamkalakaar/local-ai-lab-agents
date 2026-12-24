#!/bin/bash
#SBATCH --job-name=lc3b-probe3
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --exclude=barley-02,oat-01
#SBATCH --output=/scratch/users/%u/lc3/swe/probe3/%x-%j.out
source /etc/profile >/dev/null 2>&1 || true
module load apptainer
cd /scratch/users/$USER/lc3/swe
for s in schemathesis__schemathesis-4087 aallan__vera-662_interface; do
  echo "== $s"
  apptainer exec --containall --cleanenv --no-home sif/$s.sif bash -lc "ls /opt /; command -v python python3 pytest conda uv; ls -d /opt/*/bin /testbed/.venv /root/.venv 2>/dev/null; head -1 /etc/os-release; echo PATH=\$PATH; python -c \"import sys; print(sys.prefix)\"" 2>&1 | grep -v "^INFO"
  apptainer inspect --environment sif/$s.sif 2>/dev/null | grep -iE "path|venv|conda" | head
done
