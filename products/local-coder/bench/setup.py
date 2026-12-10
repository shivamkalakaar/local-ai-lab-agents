"""Install and warm the six toolchains once per Colab runtime."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from .protocol import CONFIG, ROOT, VENDOR, atomic_json, catalog, digest


def run(argv, **kwargs):
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def output(argv):
    return subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT).strip()


def install_apt(cache):
    """Resolve exact versions only from one signed Ubuntu snapshot."""
    release = platform.freedesktop_os_release()
    suite = release["VERSION_CODENAME"]
    if release["ID"] != "ubuntu" or not suite.isalnum():
        raise RuntimeError("The Colab setup needs an Ubuntu runtime.")
    folder = cache / "apt"
    folder.mkdir(exist_ok=True)
    repo = f"https://snapshot.ubuntu.com/ubuntu/{CONFIG['apt_snapshot']}/"
    # snapshot.ubuntu.com is slow and intermittently returns 500/502/503 for pool files. The live archive is only a
    # download location: versions come from the snapshot (madison is filtered to it, and its pin is 1001), and apt
    # checks each file against the hash in its source's signed index, so a file from either mirror is the same
    # bytes. The archive is listed first so apt tries it first; a version it no longer has comes from the snapshot.
    mirror = "http://archive.ubuntu.com/ubuntu/"
    source = folder / "sources.list"
    source.write_text("".join(
        f"deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] {url} {suite}{pocket} main universe\n"
        for url in (mirror, repo) for pocket in ("", "-updates", "-security")))
    lists = folder / "lists"
    (lists/"partial").mkdir(parents=True, exist_ok=True)
    prefs = folder / "preferences"
    prefs.write_text('Package: *\nPin: origin "snapshot.ubuntu.com"\nPin-Priority: 1001\n')
    opts = ["-o", f"Dir::Etc::sourcelist={source}", "-o", "Dir::Etc::sourceparts=-",
            "-o", f"Dir::State::lists={lists}", "-o", f"Dir::Etc::preferences={prefs}",
            "-o", "Dir::Etc::preferencesparts=-", "-o", "Acquire::Check-Valid-Until=false",
            "-o", "Acquire::Retries=5"]
    run(["apt-get", *opts, "-qq", "update"])
    packages = ["bubblewrap", "gcc", "g++", "make", "cmake", "libboost-dev", "libboost-date-time1.83-dev", "openjdk-17-jdk-headless",
                "golang-go", "rustc", "cargo", "libseccomp-dev", "libsocket-wrapper", "git", "curl"]
    if not shutil.which("npm"):
        packages += ["nodejs", "npm"]
    pins = []
    for name in packages:
        matches = [line for line in output(["apt-cache", *opts, "madison", name]).splitlines()
                   if repo.rstrip("/") in line]  # versions the snapshot has, never newer ones from the fallback
        if not matches:
            raise RuntimeError(f"{name} is missing from Ubuntu snapshot {CONFIG['apt_snapshot']}")
        pins.append(name + "=" + matches[0].split("|")[1].strip())
    install = ["apt-get", *opts, "-qq", "install", "-y", "--no-remove", "--allow-downgrades", *pins]
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    for attempt in range(1, 6):  # finished downloads stay in apt's cache, so each attempt fetches only what failed
        if subprocess.run([*install, "--download-only"], env=env).returncode == 0:
            break
        if attempt == 5:
            raise RuntimeError("Ubuntu packages failed to download after 5 attempts.")
        time.sleep(30 * attempt)
    run(install, env=env)
    return {"suite": suite, "snapshot": CONFIG["apt_snapshot"], "download_mirror": mirror,
            "packages": [pin for pin in pins if pin.split("=")[0] not in {"npm", "nodejs"}]}


def npm_ci(cache, group):
    project = cache / group
    project.mkdir(exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        shutil.copyfile(ROOT/"bench"/group/name, project/name)
    run(["npm", "ci", "--no-fund", "--no-audit"], cwd=project)


def warm(cache, vendor, shared=None):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "bin").mkdir(exist_ok=True)
    apt = install_apt(cache)
    run(["cc", "-D_GNU_SOURCE", "-O2", ROOT/"bench/offline.c", "-lseccomp", "-o", cache/"offline"])
    wrapper = next(Path("/usr/lib").rglob("libsocket_wrapper.so"))
    link = cache / "libsocket_wrapper.so"
    if not link.exists():
        link.symlink_to(wrapper)
    # The system Node can be older than Pi requires. Keep its pinned runtime with the cache.
    npm_ci(cache, "node")
    def bind(name, source):
        link = cache / "bin" / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(source)
    for name in ("node", "npm"):
        bind(name, cache / "node/node_modules/.bin" / name)
    for name in ("cmake", "go", "gcc", "g++", "cc", "c++", "make", "git", "bwrap"):
        bind(name, Path("/usr/bin")/name)
    os.environ["PATH"] = str(cache/"bin") + os.pathsep + os.environ["PATH"]
    npm_ci(cache, "pi")
    npm_ci(cache, "js")
    bind("pi", cache/"pi/node_modules/.bin/pi")
    # Current releases of Rust's time dependency exceed Ubuntu's system rustc.
    rustenv = dict(os.environ, RUSTUP_HOME=str(cache/"rustup"), CARGO_HOME=str(cache/"rust-installer"))
    rustup = cache / "rustup-init"
    if not (cache/"rustup/toolchains/1.93.1-x86_64-unknown-linux-gnu/bin/rustc").exists():
        run(["curl", "-fLsS", "--retry", "3", "-o", rustup,
             "https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"])
        rustup.chmod(0o755)
        run([rustup, "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "1.93.1"], env=rustenv)
    for name in ("cargo", "rustc", "rustdoc"):
        bind(name, cache/"rustup/toolchains/1.93.1-x86_64-unknown-linux-gnu/bin"/name)
    java = next(Path("/usr/lib/jvm").glob("java-17-openjdk-*/bin/java"))
    for name in ("java", "javac"):
        bind(name, java.parent/name)
    run(["sh", ROOT/"bench/fetch.sh", vendor])
    exercises = catalog(vendor)
    env = dict(os.environ, GOCACHE=str(cache/"gocache"), GOMODCACHE=str(cache/"gomod"), CARGO_HOME=str(cache/"cargo"),
               CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS="fallback",
               GRADLE_USER_HOME=str(cache/"gradle"), JAVA_HOME=str(java.parents[1]))
    seen = set()
    with tempfile.TemporaryDirectory() as temp:
        parent = Path(temp)
        for e in exercises:
            if e.lang == "rust":
                for ref in (False, True):
                    work = parent / e.slug
                    e.prepare(work, reference=ref)
                    key = digest(work/"Cargo.toml")
                    if key not in seen:
                        saved = shared / key if shared else None
                        if saved and saved.is_file():
                            shutil.copyfile(saved, work / "Cargo.lock")
                        run(["cargo", "fetch", *(["--locked"] if (work / "Cargo.lock").exists() else [])], cwd=work, env=env)
                        lock = cache / "locks" / key
                        lock.parent.mkdir(exist_ok=True)
                        shutil.copyfile(work / "Cargo.lock", lock)
                        if saved and not saved.exists():
                            saved.parent.mkdir(parents=True, exist_ok=True)
                            with tempfile.NamedTemporaryFile(dir=saved.parent, delete=False) as temp:
                                temp.write(lock.read_bytes())
                            os.replace(temp.name, saved)
                        seen.add(key)
                    shutil.rmtree(work)
            elif e.lang == "go":
                work = parent / e.slug
                e.prepare(work)
                run(["go", "mod", "download"], cwd=work, env=env)
                if "go-cache" not in seen:
                    # Build standard test packages even if this particular stub does not compile.
                    run(["go", "test", "-run", "^$", "testing"], cwd=work, env=env)
                    seen.add("go-cache")
                shutil.rmtree(work)
            elif e.lang == "java":
                key = digest(e.source/"build.gradle")
                if key in seen:
                    continue
                work = parent / e.slug
                e.prepare(work)
                shutil.rmtree(work/"src")
                test = work / "src/test/java/WarmupTest.java"
                test.parent.mkdir(parents=True)
                test.write_text("import org.junit.jupiter.api.Test; class WarmupTest { @Test void ready() {} }")
                run(["./gradlew", "--no-daemon", "test"], cwd=work, env=env)
                shutil.rmtree(work)
                seen.add(key)
    packages = ["mini-swe-agent", "litellm", "pytest", "httpx", "jsonschema", "PyYAML"]
    stamp = {name: version(name) for name in packages}
    stamp.update(apt=apt, npm_locks={g: digest(cache/g/"package-lock.json") for g in ("node", "pi", "js")},
                 cargo_locks={p.name: digest(p) for p in sorted((cache/"locks").iterdir())},
                 python=platform.python_version(), pi=output(["pi", "--version"]), node=output(["node", "--version"]),
                 npm=output(["npm", "--version"]), rust=output(["rustc", "--version"]), go=output(["go", "version"]),
                 java=output(["java", "-version"]).splitlines()[0], cmake=output(["cmake", "--version"]).splitlines()[0],
                 cpp=output(["g++", "--version"]).splitlines()[0], gradle="8.7", js_lock=digest(cache/"js/package-lock.json"))
    if stamp["mini-swe-agent"] != CONFIG["mini"] or stamp["pi"] != CONFIG["pi"].rsplit("@", 1)[1]:
        raise RuntimeError(f"Harness version mismatch: {stamp}")
    atomic_json(cache / "toolchains.json", stamp)
    print(json.dumps(stamp))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--vendor", type=Path, default=VENDOR)
    p.add_argument("--cargo-locks", type=Path)
    a = p.parse_args()
    warm(a.cache.resolve(), a.vendor.resolve(), a.cargo_locks)
