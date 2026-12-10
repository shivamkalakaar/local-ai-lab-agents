"""Check the notebook's handoff between assigned ports, the iframe and its report."""

import ast
import hashlib
import json
import os
from urllib.parse import urlsplit
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/local_coder.ipynb"


def test_launch_cell_uses_new_backend_log_and_model_url(tmp_path):
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
             if c["cell_type"] == "code"}
    for name, code in cells.items():
        compile(code, name, "exec")
    log = tmp_path / "backend.log"
    log.write_text("Local Coder ready at http://127.0.0.1:8000\n")
    seen = []

    def start(argv, *, stdout, **options):
        assert argv[argv.index("--base-url") + 1] == "http://127.0.0.1:42015/v1"
        assert argv[argv.index("--port") + 1] == "0"
        assert options["start_new_session"]
        stdout.write(b"Local Coder ready at http://127.0.0.1:49")
        return SimpleNamespace(poll=lambda: None)

    def finish_line(_):
        with log.open("ab") as stream:
            stream.write(b"123/?token=" + b"x" * 43 + b"\n")

    def get(url, **kwargs):
        assert kwargs["headers"] == {"X-Local-Coder-Token": "x" * 43}
        seen.append(url)
        assert url == "http://127.0.0.1:49123/api/health"
        return SimpleNamespace(ok=True)

    output = Mock()
    output.eval_js.return_value = "https://test.invalid/"
    register = Mock()
    scope = dict(os=os, urlsplit=urlsplit, work=tmp_path, workspace=tmp_path, github_url="", gpu="L4", quant="Q4",
                 sys=SimpleNamespace(executable="python"), stop_process=Mock(), report={"model":{"api":"http://127.0.0.1:42015"}},
                 subprocess=SimpleNamespace(Popen=start, STDOUT=-2), re=re, time=SimpleNamespace(sleep=finish_line),
                 local=SimpleNamespace(get=get, post=register), output=output, HTML=str, display=Mock(), escape=lambda s, **_: s)
    exec(cells["launch"], scope)
    assert len(seen) == 1
    token = "x" * 43
    output.serve_kernel_port_as_iframe.assert_called_once_with(49123, path=f"/?token={token}#access={token}", height=900)
    register.assert_called_once_with("http://127.0.0.1:49123/api/colab-host", headers={"X-Local-Coder-Token": token},
                                     json={"origin":"https://test.invalid"}, timeout=5)
    output.eval_js.assert_called_once_with("google.colab.kernel.proxyPort(49123)")

    class FailedProcess:
        def poll(self):
            return 1

    scope["subprocess"] = SimpleNamespace(Popen=lambda *_, **__: FailedProcess(), STDOUT=-2)
    with pytest.raises(RuntimeError, match="Backend exited"):
        exec(cells["launch"], scope)
    assert len(seen) == 1

def test_cuda_download_uses_verified_bytes_for_cache_and_new_files(tmp_path):
    build = next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "build")
    source = ast.parse("".join(build["source"]))
    nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) or
             isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CUDA_ARCHIVES"]
    requests = Mock()
    scope = {"requests":requests, "hashlib":hashlib}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "build", "exec"), scope)
    name = "llama-b12931-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert set(scope["CUDA_ARCHIVES"]) == {name, "cudart-" + name}
    data = b"offline archive fixture"
    digest = hashlib.sha256(data).hexdigest()
    response = MagicMock()
    requests.get.return_value = response
    response.__enter__.return_value.iter_content.return_value = [data]
    fetch = scope["fetch_asset"]
    path = fetch(tmp_path, name, digest)
    assert path.read_bytes() == data
    requests.get.assert_called_once_with(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12931/" + name, stream=True, timeout=(15, 120))
    fetch(tmp_path, name, digest)
    assert requests.get.call_count == 1
    path.write_bytes(b"corrupt cache")
    response.__enter__.return_value.iter_content.return_value = [b"incomplete transfer"]
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        fetch(tmp_path, name, digest)
    assert not path.with_suffix(".part").exists()
