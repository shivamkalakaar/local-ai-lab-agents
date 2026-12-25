"""Bench selection filters, the variant fingerprint and harness-config pass-through to our agent."""

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from bench.execution import isolation
from bench.protocol import COUNTS, Exercise, atomic_json, parse_exercises, select
from bench.run import CONFIG, chosen_harnesses, fingerprint, proxy_forced, trial, variant_settings
from coder.harness_config import HarnessConfig
from test_polyglot import Script, cache, toy  # noqa: F401  (pytest fixtures)

CATALOG = [Exercise(lang, Path(f"{lang}{j}")) for lang, n in COUNTS.items() for j in range(n)]


def test_exercise_filter_from_list_and_file(tmp_path):
    keys = ["go/go3", "python/python0", "rust/rust7"]
    assert parse_exercises(",".join(keys) + ", ") == keys
    listing = tmp_path / "split.txt"
    listing.write_text("# search split\ngo/go3\n\npython/python0  # flaky\nrust/rust7\n")
    assert parse_exercises(str(listing)) == keys
    assert parse_exercises(None) is None
    with pytest.raises(ValueError):
        parse_exercises(" , ")
    chosen = select(CATALOG, "full", "1/1", only=keys)
    assert [e.key for e in chosen] == ["go/go3", "python/python0", "rust/rust7"]  # catalog order
    assert select(CATALOG, "full", "2/2", only=keys) == chosen[1::2]
    assert [e.key for e in select(CATALOG, "smoke", "1/1", only=keys)] == keys
    with pytest.raises(ValueError, match="Unknown exercises: go/nope"):
        select(CATALOG, "full", "1/1", only=["go/nope"])
    assert select(CATALOG, "smoke", "1/1") == select(CATALOG, "smoke", "1/1", only=None)  # unchanged default


def test_harness_filter():
    assert chosen_harnesses(None) == ["local-coder", "mini-swe-agent", "pi"]
    assert chosen_harnesses("pi,local-coder") == ["local-coder", "pi"]
    for bad in ("claude", ""):
        with pytest.raises(ValueError):
            chosen_harnesses(bad)


def test_fingerprint_gains_the_variant_hash_and_profile(tmp_path):
    base = {"protocol": {"calls": 60}, "counting": "llama.cpp"}
    assert variant_settings() == {}  # default runs keep their earlier fingerprint and resume
    default_file = HarnessConfig().dump(tmp_path / "default.toml")
    (tmp_path / "v.toml").write_text('name = "short-reads"\n[tools.read_file.limits]\ndefault_lines = 60\n')
    with_default = dict(base, **variant_settings(default_file))
    with_variant = dict(base, **variant_settings(tmp_path / "v.toml"))
    custom = tmp_path / "p.json"
    custom.write_text(json.dumps({"name": "mine", "model": "m", "effort": "none", "context": "fixed:9000",
                                  "tokens": "approx"}))
    with_profile = dict(base, **variant_settings(profile=str(custom)))
    prints = {fingerprint(m) for m in (base, with_default, with_variant, with_profile)}
    assert len(prints) == 4
    entry = with_variant["harness_config"]
    assert entry["name"] == "short-reads" and entry["sha256"] == HarnessConfig.load(tmp_path / "v.toml").digest()
    assert HarnessConfig.from_dict(entry["config"]).digest() == entry["sha256"]  # survives the JSON trip
    assert with_profile["profile"]["name"] == "mine"
    assert variant_settings(profile="inkling-2-mini")["profile"] == "inkling-2-mini"


def test_proxy_forces_the_profile_settings():
    # Default and the Inkling profile keep config.json's proxy table exactly (same object, same bytes).
    assert proxy_forced() is CONFIG["proxy"]
    assert proxy_forced("inkling-2-mini") is CONFIG["proxy"]
    forced = proxy_forced({"name": "m", "model": "org/m", "sampling": {"temperature": 0.7, "top_p": 0.95},
                           "effort": "chat_template_kwargs:reasoning_effort", "context": "fixed:65536",
                           "tokens": "approx", "stop": ["<|end|>"], "max_output_tokens": 16384})
    assert forced == {"model": "org/m", "temperature": 0.7, "top_p": 0.95, "max_tokens": 16384,
                      "chat_template_kwargs": {"reasoning_effort": CONFIG["proxy"]["reasoning_effort"]},
                      "stop": ["<|end|>"]}
    none = proxy_forced({"name": "n", "model": "org/n", "effort": "none", "context": "fixed:8192", "tokens": "approx"})
    assert none == {"model": "org/n", "max_tokens": 8192}  # no Inkling sampling or effort leaks in


def test_stub_or_nameless_profiles_are_refused_before_a_run(tmp_path):
    stub = tmp_path / "unchecked.toml"
    stub.write_text('name = "unchecked"\nstub = true\neffort = "none"\ncontext = "fixed:8192"\ntokens = "approx"\n')
    with pytest.raises(ValueError, match="is a stub"):
        variant_settings(profile=str(stub))
    with pytest.raises(ValueError, match="names no served model"):
        variant_settings(profile="generic-openai")


def test_trial_passes_the_variant_to_our_agent(tmp_path, toy, cache):  # noqa: F811
    variant = tmp_path / "v.toml"
    variant.write_text('name = "quiet"\n[prompts]\nreminder = "Data only."\n')
    mode = isolation(cache)
    manifest = {"counting": "llama.cpp", "isolation": mode, "reference_tests": {toy.key: 1},
                **variant_settings(variant, "inkling-2-mini")}
    target = tmp_path / "results"
    atomic_json(target / "config.json", manifest)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Script)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        row = trial(toy, "local-coder", 1, cache, mode, target, f"http://127.0.0.1:{server.server_port}/v1", manifest)
    finally:
        server.shutdown()
        server.server_close()
    logs = target / row["logs"]
    assert row["complete"] and row["pass"], (logs / "harness.log").read_text()[-2000:]
    record = json.loads((logs / "harness.json").read_text())
    assert record["harness_config"] == {"name": "quiet", "sha256": manifest["harness_config"]["sha256"]}
    assert record["profile"] == "inkling-2-mini"
    spec = json.loads((logs / "spec.json").read_text())
    assert spec["harness_config"]["sha256"] == manifest["harness_config"]["sha256"]
    events = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()]
    assert any(e["type"] == "tool_result" for e in events)
    # The agent process writes harness.json only after it rebuilt the config and matched its sha256.
