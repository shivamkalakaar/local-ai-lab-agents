"""Presets: the legal preset is the frozen legal configuration; overrides are checked and recorded."""
import tomllib

import pytest

from local_rag import models, preset as presets
from local_rag.rag import Rag


def test_legal_preset_is_the_frozen_configuration():
    legal = presets.load("legal")
    q = legal.query
    assert (q["router"], q["route_min_score"], q["route_min_margin"], q["mode"], q["k"], q["rerank"],
            q["threshold"], q["answer_prompt"], q["computed_claims"]) == ("prefix", .58, 0.0, "pipeline", 20, True,
                                                                          0.0, "legal-v1", False)
    assert legal.index["summary_prompt"] == models.LEGAL_SUMMARY
    assert legal.index["summary_revision"] == models.SUMMARY_REVISION
    assert (legal.index["parser"], legal.index["max_unit_chars"], legal.index["chunk_size"]) == ("text", 0, 500)
    assert legal.provenance["status"] == "selected" and legal.provenance["placeholders"] == []


def test_general_and_finance_presets():
    general, finance = presets.load("general"), presets.load("finance")
    assert general.query["router"] == "none" and general.index["table_rows"] is True
    assert finance.query["router"] == "entity" and finance.provenance["status"] == "not yet selected"
    assert {"k", "threshold", "chunk_size"} <= set(finance.provenance["placeholders"])
    assert finance.index["section_patterns"] and general.query["computed_claims"] is True


def test_overrides_are_validated_and_recorded():
    legal = presets.load("legal")
    changed = legal.override(k=10, threshold=1, rerank=None)
    assert changed.query["k"] == 10 and changed.query["threshold"] == 1.0 and changed.query["rerank"] is True
    assert changed.overrides == {"k": 10, "threshold": 1.0} and legal.query["k"] == 20
    assert changed.config()["overrides"] == {"k": 10, "threshold": 1.0}
    assert legal.override(k=20).overrides == {}
    with pytest.raises(ValueError, match="not a query-time setting"):
        legal.override(chunk_size=100)
    with pytest.raises(ValueError, match="k"):
        legal.override(k=0)


def test_bad_preset_files_are_refused(tmp_path):
    data = tomllib.loads((presets.ROOT / "general.toml").read_text())

    def attempt(change):
        broken = {section: dict(values) if isinstance(values, dict) else values for section, values in data.items()}
        change(broken)
        return presets.Preset(broken, "broken")

    with pytest.raises(ValueError, match="summary_prompt changed"):
        attempt(lambda d: d["index"].update(summary_prompt="Something else."))
    with pytest.raises(ValueError, match="unknown"):
        attempt(lambda d: d["query"].update(temperature=0.2))
    with pytest.raises(ValueError, match="router"):
        attempt(lambda d: d["query"].update(router="embedding"))
    with pytest.raises(ValueError, match="placeholder"):
        attempt(lambda d: d["provenance"].update(placeholders=["colour"]))
    with pytest.raises(ValueError, match="Unknown preset"):
        presets.load("medical")
    path = tmp_path / "mine.toml"
    path.write_text((presets.ROOT / "general.toml").read_text().replace('name = "general"', 'name = "mine"'))
    assert presets.load(path).name == "mine"


def test_answer_settings_follow_the_preset():
    legal = Rag.from_preset(None, None, None, presets.load("legal"))
    general = Rag.from_preset(None, None, None, presets.load("general"))
    assert legal.tolerance is None and legal.k == 20 and "table row" not in legal.instruction
    assert general.tolerance == .005 and '"compute"' in general.instruction
