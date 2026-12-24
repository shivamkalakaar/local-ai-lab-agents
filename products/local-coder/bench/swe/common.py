"""Constants and small helpers shared by the bench/swe scripts. Standard library only."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "templates"
SPLITS = HERE / "splits"
# FarmShare work folder; override with LC3_SWE_ROOT (tests use a temporary folder).
ROOT = Path(os.environ.get("LC3_SWE_ROOT", f"/scratch/users/{os.environ.get('USER', 'user')}/lc3/swe"))

SEED = 20261220
LANGS = ("python", "go", "ts", "js", "rust")
# (search, gate, test) per language: 80 / 60 / 160 in total.
QUOTA = {"python": (28, 20, 52), "go": (13, 10, 27), "ts": (13, 10, 27), "js": (13, 10, 27), "rust": (13, 10, 27)}
SPLIT_NAMES = ("search", "gate", "test")
FIRST_WAVE = 1.3      # images built first per stratum, as a multiple of its quota
TEST_REPO_CAP, SG_REPO_CAP = 3, 2
TEST_RESERVE = 2.0    # test candidates whose repos are kept out of search and gate
SG_START = "2023-01-01"
FRESH_START = "2026-03-01"  # nebius/SWE-rebench-leaderboard tasks after every stated model cutoff

SWEBENCH_REPOS = {
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask", "psf/requests",
    "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn", "sphinx-doc/sphinx",
    "sympy/sympy",
}
PUZZLE_REPOS = {"vaskoz/dailycodingproblem-go"}

HF = "https://huggingface.co"
DATASETS = {
    "v21": "ibragim-bad/SWE-rebench-V2.1",
    "harbor": "ibragim-bad/SWE-rebench-V2.1-harbor",
    "leaderboard": "nebius/SWE-rebench-leaderboard",
    "multilingual": "SWE-bench/SWE-bench_Multilingual",
    "polybench": "AmazonScience/SWE-PolyBench",
    "multi_swe_bench": "ByteDance-Seed/Multi-SWE-bench",
}
HARBOR_FILES = ("task.toml", "instruction.md", "solution/solve.sh", "solution/gold.patch", "tests/test.sh",
                "tests/test.patch", "tests/grade.py", "tests/config.json")


def task_dir(instance_id, root=None):
    return Path(root or ROOT) / "tasks" / instance_id


def load_task(instance_id, root=None):
    return json.loads((task_dir(instance_id, root) / "task.json").read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def pull_ref(image):
    """containers/image refuses name:tag@digest, so pull by name@digest."""
    name, at, digest = image.partition("@")
    if not at:
        raise ValueError(f"Image {image!r} is not pinned by digest.")
    repo = name.rsplit("/", 1)
    base = repo[-1].split(":", 1)[0]
    return f"{repo[0]}/{base}@{digest}" if len(repo) == 2 else f"{base}@{digest}"
