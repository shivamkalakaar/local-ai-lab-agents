"""A small Slurm interface for the driver: the user's live jobs, submission and accounting.

Slurm reads squeue, scontrol, sbatch and sacct. DryRun prints sbatch commands and submits nothing. The driver
never cancels or changes a job; it only submits new ones.
"""

import os
import re
import shlex
import subprocess

ALIVE = {"PENDING", "RUNNING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING", "SUSPENDED"}


def parse_gpus(text):
    """GPU count from scontrol or sacct TRES text: gres/gpu=2, gres/gpu:l40s=2, TresPerJob=gres/gpu:2, gpu:l40s:1."""
    counts = [int(n) for n in re.findall(r"gres/gpu(?::[\w.-]+)?[=:](\d+)", text or "")]
    counts += [int(n) for n in re.findall(r"(?<![\w/])gpu(?::[\w.-]+)?:(\d+)", text or "")]
    return max(counts, default=0)


class Slurm:
    def __init__(self, user=None, runner=subprocess.run):
        self.user = user or os.environ.get("USER", "")
        self.runner = runner

    def _run(self, argv, check=True):
        return self.runner(argv, capture_output=True, text=True, timeout=120, check=check).stdout or ""

    def jobs(self):
        """The user's live jobs (all of them, not only the search's): id, name, state and GPU count."""
        out = []
        for line in self._run(["squeue", "-h", "-u", self.user, "-o", "%i|%j|%T"]).splitlines():
            parts = line.strip().split("|")
            if len(parts) < 3 or parts[2] not in ALIVE:
                continue
            detail = self._run(["scontrol", "show", "job", "-o", parts[0]], check=False)
            out.append(dict(id=parts[0], name=parts[1], state=parts[2], gpus=parse_gpus(detail)))
        return out

    def submit(self, argv):
        return self._run(argv).strip().split(";")[0]

    def gpu_hours(self, job_id, gpus):
        """GPU-hours of a finished job from sacct, or None if sacct has no record."""
        out = self._run(["sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "ElapsedRaw,AllocTRES"], check=False)
        for line in out.splitlines():
            elapsed, _, tres = line.partition("|")
            if elapsed.strip().isdigit():
                return int(elapsed) / 3600 * (parse_gpus(tres) or gpus)
        return None


class DryRun:
    """Prints each sbatch command instead of submitting it."""

    def __init__(self, out=print):
        self.out, self.n = out, 0

    def jobs(self):
        return []

    def submit(self, argv):
        self.n += 1
        self.out(shlex.join(argv))
        return f"dry-run-{self.n}"

    def gpu_hours(self, job_id, gpus):
        return None
