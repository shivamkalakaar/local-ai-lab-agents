"""Build the self-contained Colab notebook from a local snapshot, without publishing code."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import textwrap
import zipfile

from .protocol import ROOT


def build(snapshot):
    repo = ROOT.parents[1]
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", f"{snapshot}^{{commit}}"], text=True).strip()
    folder = "products/local-coder/"
    files = subprocess.check_output(["git", "-C", repo, "ls-tree", "-r", "--name-only", commit, "--",
                                     folder+"bench", folder+"coder", folder+"licenses", folder+"pilot/proxy.py"], text=True).splitlines()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files):
            name = path.removeprefix(folder)
            if name in {"bench/notebook.py", "bench/colab_install.py", "coder/server.py", "coder/cli.py", "coder/web_demo.py", "coder/review.py"}:
                continue
            npm_input = name in {f"bench/{group}/{file}" for group in ("node", "js", "pi") for file in ("package.json", "package-lock.json")}
            if npm_input or (name.startswith("bench/") and len(Path(name).parts) == 2 and Path(name).suffix in
                    {".py", ".mjs", ".c", ".json", ".sh", ".txt"}) or (name.startswith("coder/") and name.endswith(".py")) or name.startswith("licenses/") or name == "pilot/proxy.py":
                data = subprocess.check_output(["git", "-C", repo, "show", f"{commit}:{path}"])
                if name == "bench/config.json":
                    cfg = json.loads(data)
                    cfg["coder_snapshot"] = commit
                    data = (json.dumps(cfg, indent=2)+"\n").encode()
                    (ROOT/name).write_bytes(data)
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, data)
    blob = buf.getvalue()
    cells = []
    def add(kind, source):
        cell = {"cell_type": kind, "metadata": {}, "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add("markdown", """
        # Local Coder · Aider Polyglot
        Choose **diagnose** for a short check of the download services and one Python exercise. It runs on CPU or T4 without installing toolchains or mounting Drive. Choose **check** for all 225 reference/stub checks or **smoke** on an L4 for six exercises with all three agents. Use **Run all**. Benchmark runs save results to Drive.

        Share the last line after smoke and wait for Claude and the benchmark owner to review it. After approval, choose **full**. Give each concurrent L4 a different shard, such as 1/3, 2/3 or 3/3. Reuse the same Drive folder and shard after a disconnect.
    """)
    add("code", '''
        #@title Choose a run
        MODE = "diagnose" #@param ["diagnose", "check", "smoke", "full"]
        SHARD = "1/1" #@param {type:"string"}
        DRIVE_FOLDER = "LocalCoder/polyglot-c1" #@param {type:"string"}
        from pathlib import Path
        import base64, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
        from google.colab import drive
        print(f"Kernel connected. Mode: {MODE}", flush=True)
        if MODE != "diagnose":
            drive.mount("/content/drive")
        rel = Path(DRIVE_FOLDER)
        assert not rel.is_absolute() and ".." not in rel.parts
        out = Path("/content/drive/MyDrive") / rel
        if MODE != "diagnose":
            out.mkdir(parents=True, exist_ok=True)
        i, n = map(int, SHARD.split("/"))
        assert 1 <= i <= n
        if MODE in {"smoke", "full"}:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
            assert "L4" in gpu, f"Choose an L4 runtime. Detected {gpu}"
        private = Path("/content/lc-c1-private")
        private.mkdir(exist_ok=True, mode=0o700)
        private.chmod(0o700)
        src = private / "source"
        src.mkdir(exist_ok=True)
        vendor = private / "polyglot-benchmark"
        cache = Path("/content/lc-c1-toolchain")
        venv = Path("/content/lc-c1-venv")
        py = venv / "bin/python"
        def run(args, **kwargs):
            return subprocess.run([str(x) for x in args], check=True, **kwargs)
    ''')
    encoded = base64.b64encode(blob).decode()
    add("code", "#@title Load the frozen runner\npayload = base64.b64decode(\n"
        + "\n".join("    "+repr(s) for s in textwrap.wrap(encoded, 120))+"\n)\n"
        + f'assert hashlib.sha256(payload).hexdigest() == "{hashlib.sha256(blob).hexdigest()}"\n'
        + 'with zipfile.ZipFile(io.BytesIO(payload)) as archive:\n    archive.extractall(src)\nos.chdir(src)\n'
        + f'print("Coder snapshot {commit}")')
    installer = (Path(__file__).with_name("colab_install.py")).read_text()
    add("code", "#@title Diagnose or install the toolchains\n" + installer + "\n" + textwrap.dedent("""
        cfg = json.loads((src / "bench/config.json").read_text())
        common = ["--vendor", vendor, "--cache", cache, "--out", out]
        if MODE == "diagnose":
            probes = diagnose_setup(cfg)
        else:
            install_toolchains(cfg, src, vendor, cache, venv, out, hashlib.sha256(payload).hexdigest())
    """))
    add("code", '''
        #@title Check the reference and the stub without a model
        # All 225 records live on Drive. A new runtime skips completed checks with the same toolchains.
        if MODE != "diagnose":
            check_shard = SHARD if MODE == "check" else "1/1"
            run([py, "-m", "bench.run", *common, "--mode", "check", "--shard", check_shard])
            path = out / "selfcheck" / ("report-" + check_shard.replace("/", "-") + ".json")
            coverage = json.loads(path.read_text())
            exceptions = {r["exercise"]: r["exception"] for r in coverage["exceptions"]}
            check_summary = {"covered": coverage["covered"], "verified": coverage["verified"], "exceptions": sorted(exceptions)}
            print(json.dumps(check_summary))
            if exceptions:
                print(json.dumps(exceptions, indent=2))
    ''')
    add("code", '''
        #@title Run the selected model sessions
        failure = None
        if MODE in {"smoke", "full"}:
            # Run service setup in the pinned environment. It stops the server in finally.
            command = [py, "-m", "bench.colab", *common, "--mode", MODE, "--shard", SHARD]
            result = subprocess.run([str(x) for x in command])
            if result.returncode:
                failure = f"Runner exited {result.returncode}. See the preceding output and saved logs."
    ''')
    add("code", '''
        #@title Copy the compact report
        summary = {"mode": MODE, "setup_checks": probes} if MODE == "diagnose" else {
            "mode": MODE, "shard": SHARD, "selfcheck": check_summary}
        if MODE in {"smoke", "full"}:
            folder = out / MODE
            if (folder/"config.json").exists():
                # Other L4s can finish pairs while this shard recounts. Take one
                # local copy of the atomic pair records and audit that view.
                import shutil
                with tempfile.TemporaryDirectory() as directory:
                    view = Path(directory)
                    shutil.copyfile(folder/"config.json", view/"config.json")
                    for source in (folder/"pairs/r1").glob("*/*/*.json"):
                        dest = view / source.relative_to(folder)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, dest)
                    run([py, "-m", "bench.report", view, "--mode", MODE, "--vendor", vendor])
                    run([py, "-m", "bench.recount", view])
                    report = json.loads((view/"report-r1.json").read_text())
                    stem = "report-r1" if report["scored"] == report["eligible"] else "report-r1-shard-"+SHARD.replace("/", "-")
                    for ext in ["json", "md"]:
                        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
                            temp.write((view/("report-r1."+ext)).read_bytes())
                        os.replace(temp.name, folder/(stem+"."+ext))
                summary.update(scored=report["scored"], planned=report["total"], eligible=report["eligible"], isolation=report["isolation"],
                               runtime_hours_per_100=report["runtime_hours_per_100"],
                               passed={h: s["passed"] for h, s in report["harnesses"].items()},
                               crashes={h: s["crashes"] for h, s in report["harnesses"].items()},
                               timeouts={h: s["timeouts"] for h, s in report["harnesses"].items()},
                               limit_hits={h: s["limit_hits"] for h, s in report["harnesses"].items()},
                               interrupted={h: s["interrupted"] for h, s in report["harnesses"].items()},
                               scorer_failures={h: s["scorer_failures"] for h, s in report["harnesses"].items()},
                               proxy_502={h: s["proxy_502"] for h, s in report["harnesses"].items()},
                               slots=json.loads((folder/"config.json").read_text())["server"]["parallel"])
            if failure:
                summary["error"] = failure
        print("LOCAL_CODER_POLYGLOT " + json.dumps(summary, separators=(",", ":")))
    ''')
    notebook = dict(nbformat=4, nbformat_minor=4, metadata={"kernelspec": {"name": "python3",
        "display_name": "Python 3"}, "colab": {"name": "polyglot.ipynb"}, "accelerator": "GPU"}, cells=cells)
    target = ROOT/"notebooks/polyglot.ipynb"
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n")
    print(f"{target}: {len(blob):,} bytes of frozen source")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot")
    build(p.parse_args().snapshot)
