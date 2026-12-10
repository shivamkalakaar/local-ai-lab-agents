"""Stage the reviewed runner and dataset for a FarmShare build (no credentials or run history)."""
import ast
import base64
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def stage(dest):
    dest.mkdir(parents=True, exist_ok=True)
    # The notebook's verified payload is the same restricted file set that ran in freeze 5.
    cells = json.loads((ROOT/"notebooks/polyglot.ipynb").read_text())["cells"]
    source = next("".join(c["source"]) for c in cells if any("payload = base64.b64decode(" in line for line in c["source"]))
    value = ast.parse(source).body[0].value.args[0]
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(ast.literal_eval(value))))
    archive.extractall(dest/"source")
    cfg = json.loads((dest/"source/bench/config.json").read_text())
    current = json.loads((ROOT/"bench/config.json").read_text())
    for key in ("coder_snapshot", "apt_snapshot"):
        cfg[key] = current[key]
    if cfg != current:
        raise ValueError("The FarmShare protocol differs from the reviewed runner.")
    (dest/"source/bench/config.json").write_text(json.dumps(cfg, indent=2)+"\n")
    vendor = ROOT/"pilot/vendor/polyglot-benchmark"
    head = subprocess.check_output(["git","-C",vendor,"rev-parse","HEAD"],text=True).strip()
    if head != cfg["dataset"]:
        raise ValueError("Fetch the pinned dataset before staging.")
    subprocess.run(["git","-C",vendor,"bundle","create",str(dest.resolve()/"dataset.bundle"),"HEAD"],check=True)
    for name in ("build.sbatch", "toolchain.def"):
        shutil.copyfile(HERE/name, dest/name)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
