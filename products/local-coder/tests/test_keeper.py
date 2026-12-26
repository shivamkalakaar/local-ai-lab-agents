"""Offline tests for the daily keeper of the demonstrations' lasting Modal Dict entries (no Modal client needed)."""
import importlib.util
import json
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "hosted" / "keeper.py"
spec = importlib.util.spec_from_file_location("lc_keeper_under_test", PATH)
keeper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(keeper)

PREFIXES = keeper.LASTING["local-coder-demo-state"]


class Store:
    """Stands in for a modal.Dict and records reads and writes."""

    def __init__(self, data):
        self.data, self.reads, self.writes = dict(data), [], []

    def keys(self):
        return iter(list(self.data))

    def get(self, key):
        self.reads.append(key)
        return self.data.get(key)

    def put(self, key, value):
        self.writes.append(key)
        self.data[key] = value


def test_reads_every_lasting_entry_and_writes_nothing_when_all_present():
    store = Store({"code:ab": {"used": 1}, "image_id": "im-1", "ledger:2026-12": {"dollars": 3.0},
                   "sess:x": {}, "fail:1.2.3.4:9": 2, "live:ab": "x"})
    present, restored = keeper.keep(store, {}, PREFIXES)
    assert sorted(present) == ["code:ab", "image_id", "ledger:2026-12"]
    assert sorted(store.reads) == ["code:ab", "image_id", "ledger:2026-12"] and store.writes == [] and restored == []


def test_missing_entries_come_back_from_the_snapshot_but_present_ones_are_not_overwritten():
    store = Store({"code:ab": {"used": 2}, "ledger:2026-12": {"dollars": 9.0}})
    snapshot = {"code:ab": {"used": 1}, "code:cd": {"used": 0}, "image_id": "im-1",
                "ledger:2026-12": {"dollars": 3.0}, "sess:old": {}}
    present, restored = keeper.keep(store, snapshot, PREFIXES)
    assert restored == ["code:cd", "image_id"]
    assert store.data["code:ab"] == {"used": 2} and store.data["ledger:2026-12"] == {"dollars": 9.0}
    assert "sess:old" not in store.data and present["image_id"] == "im-1"


def test_legal_dict_keeps_codes_and_image_but_not_the_ledger():
    prefixes = keeper.LASTING["legal-rag-demo-state"]
    present, _ = keeper.keep(Store({"code:x": {}, "image_id": "im-2", "ledger:2026-12": {}}), {}, prefixes)
    assert sorted(present) == ["code:x", "image_id"]


def test_run_once_writes_snapshots_and_restores_after_an_expiry(tmp_path):
    stores = {"local-coder-demo-state": Store({"code:ab": {"used": 0}, "image_id": "im-1"}),
              "legal-rag-demo-state": Store({"image_id": "im-2"})}
    first = keeper.run_once(stores.__getitem__, tmp_path)
    assert first["local-coder-demo-state"] == {"kept": {"code": 1, "image_id": 1}, "restored": []}
    saved = json.loads((tmp_path / "local-coder-demo-state.json").read_text())
    assert saved["entries"] == {"code:ab": {"used": 0}, "image_id": "im-1"} and not list(tmp_path.glob("*.part"))
    stores["local-coder-demo-state"].data.clear()  # a quiet week: Modal expired every entry
    second = keeper.run_once(stores.__getitem__, tmp_path)
    assert second["local-coder-demo-state"]["restored"] == ["code:ab", "image_id"]
    assert stores["local-coder-demo-state"].data == {"code:ab": {"used": 0}, "image_id": "im-1"}
