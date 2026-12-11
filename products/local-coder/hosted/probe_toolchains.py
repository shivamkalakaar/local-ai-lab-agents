"""Run inside a demo Sandbox (smoke.py copies it there): build and test one small project per language through the
same jail and environment that the agent's commands receive, with one dependency fetched from each package registry.
Prints one JSON object."""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.update(LOCAL_CODER_SHARE_NET="1", LOCAL_CODER_CACHE_DIR="/cache")
from coder.guard import clean_env  # noqa: E402
from coder.sandbox import _jail_argv  # noqa: E402

PROJECTS = {
    "python": ({"requirements.txt": "six==1.16.0\n",
                "test_six.py": "import six\n\ndef test_six():\n    assert six.PY3\n"},
               "pip install -q -r requirements.txt && python -m pytest -q"),
    "node": ({"package.json": json.dumps({"name": "p", "version": "1.0.0", "scripts": {"test": "node --test"},
                                          "dependencies": {"left-pad": "1.3.0"}}),
              "pad.test.js": "const t=require('node:test'),a=require('node:assert');\n"
                             "t('pad',()=>a.strictEqual(require('left-pad')('7',3,'0'),'007'));\n"},
             "npm install --no-audit --no-fund --loglevel=error && npm test && npm install --no-audit --no-fund --loglevel=error"),
    "go": ({"go.mod": "module probe\n\ngo 1.22\n",
            "probe_test.go": "package probe\n\nimport (\n\t\"testing\"\n\n\t\"github.com/google/go-cmp/cmp\"\n)\n\n"
                             "func TestCmp(t *testing.T) {\n\tif d := cmp.Diff(1, 1); d != \"\" {\n\t\tt.Fatal(d)\n\t}\n}\n"},
           "go get github.com/google/go-cmp@v0.6.0 && go test ./..."),
    "rust": ({"Cargo.toml": "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nitoa = \"1\"\n",
              "src/lib.rs": "#[test]\nfn t() { assert_eq!(itoa::Buffer::new().format(42), \"42\"); }\n"},
             "cargo test -q"),
    "java": ({"pom.xml": """<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>
<groupId>p</groupId><artifactId>p</artifactId><version>1</version>
<properties><maven.compiler.release>17</maven.compiler.release><project.build.sourceEncoding>UTF-8</project.build.sourceEncoding></properties>
<dependencies><dependency><groupId>org.junit.jupiter</groupId><artifactId>junit-jupiter</artifactId><version>5.10.2</version><scope>test</scope></dependency></dependencies>
<build><plugins><plugin><groupId>org.apache.maven.plugins</groupId><artifactId>maven-surefire-plugin</artifactId><version>3.2.5</version></plugin></plugins></build></project>
""", "src/test/java/PTest.java": "import org.junit.jupiter.api.Test;\nimport static org.junit.jupiter.api.Assertions.*;\n"
                                  "class PTest { @Test void t() { assertEquals(4, 2 + 2); } }\n"},
             "mvn -q -B test"),
    "cpp": ({"CMakeLists.txt": "cmake_minimum_required(VERSION 3.16)\nproject(p CXX)\nenable_testing()\n"
                               "add_executable(t t.cpp)\nadd_test(NAME t COMMAND t)\n",
             "t.cpp": "#include <boost/algorithm/string.hpp>\n#include <string>\nint main(){std::string s=\"ab\";"
                      "boost::to_upper(s);return s==\"AB\"?0:1;}\n"},
            "cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug >/dev/null && cmake --build build -j4 >/dev/null && ctest --test-dir build --output-on-failure"),
}


def jailed(root: Path, command: str, timeout=420):
    start = time.time()
    try:
        r = subprocess.run([*_jail_argv(root), "/bin/sh", "-c", command], cwd=root, env=clean_env(root),
                           capture_output=True, text=True, timeout=timeout)
        return {"exit": r.returncode, "seconds": round(time.time() - start, 1), "tail": (r.stdout + r.stderr)[-400:]}
    except subprocess.TimeoutExpired:
        return {"exit": "timeout", "seconds": timeout}


report = {}
base = Path(tempfile.mkdtemp(dir="/work"))
for lang, (files, command) in PROJECTS.items():
    root = base / lang
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    report[lang] = jailed(root, command)
root = base / "python"
report["versions"] = jailed(root, "python --version; go version; node --version; npm --version; cargo --version; "
                                  "java -version 2>&1 | head -1; mvn -v 2>/dev/null | head -1; g++ --version | head -1; cmake --version | head -1")["tail"]
report["blocked_example_com"] = jailed(root, "curl -sS -m 8 -o /dev/null https://example.com && echo open || echo blocked")["tail"].strip()[-40:]
report["blocked_http"] = jailed(root, "curl -sS -m 8 -o /dev/null http://pypi.org && echo open || echo blocked")["tail"].strip()[-40:]
print(json.dumps(report))
