"""Keep the hosted demonstrations' lasting state from expiring.

Modal Dict entries expire after 7 days without a read or a write (Modal 1.7 documentation). Both demonstrations keep
lasting entries in Dicts: invite codes (code:<sha256>), the Sandbox image id (image_id) and the monthly spending
ledger (ledger:YYYY-MM, shared by both demonstrations in Local Coder's Dict). A quiet week therefore deleted Local
Coder's image id and its invite codes in December 2026, and could also reset the month's spending total.

Using the demonstrations at least once a week keeps the entries they read alive. This tool is run by hand (no
schedule, by the user's choice): it reads every lasting entry, which renews it, and writes a snapshot of them to a
Volume, which does not expire. An entry that is missing from its Dict but present in the last snapshot is put back.
The keeper never rewrites an entry that exists, so it cannot overwrite a session count or a ledger update made by a
broker. The Dicts hold only SHA-256 hashes of invite codes, and so does the snapshot. To delete a lasting entry for
good, delete it from the Dict and from the snapshot file.

    modal run hosted/keeper.py         # renew, back up and restore once; prints what was kept and restored
"""
import json
import time
from pathlib import Path

LASTING = {  # Dict name -> key prefixes that must outlive a quiet week
    "local-coder-demo-state": ("code:", "image_id", "ledger:"),
    "legal-rag-demo-state": ("code:", "image_id"),
}
SNAPSHOTS = Path("/snapshots")


def lasting(key, prefixes):
    return any(str(key).startswith(p) for p in prefixes)


def keep(store, snapshot, prefixes):
    """Renew and back up the lasting entries of one Dict. `store` offers keys(), get() and put(); `snapshot` maps keys
    to values from the last run. Returns (entries now present, keys put back)."""
    present = {}
    for key in list(store.keys()):
        if lasting(key, prefixes):
            value = store.get(key)  # the read renews the entry
            if value is not None:
                present[str(key)] = value
    restored = []
    for key, value in sorted(snapshot.items()):
        if key not in present and lasting(key, prefixes):
            store.put(key, value)
            present[key] = value
            restored.append(key)
    return present, restored


def run_once(open_dict, folder):
    """One pass over every Dict in LASTING; snapshots are JSON files in `folder`."""
    report = {}
    for name, prefixes in LASTING.items():
        path = Path(folder) / f"{name}.json"
        before = json.loads(path.read_text())["entries"] if path.exists() else {}
        present, restored = keep(open_dict(name), before, prefixes)
        record = dict(dict=name, saved=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), entries=present)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(record, indent=1, sort_keys=True))
        part.replace(path)
        kinds = {}
        for key in present:
            kind = key.split(":")[0]
            kinds[kind] = kinds.get(kind, 0) + 1
        report[name] = dict(kept=kinds, restored=restored)
    return report


try:
    import modal
except ImportError:  # the tests import keep() and run_once() without the Modal client
    modal = None

if modal is not None:
    app = modal.App("demo-keeper")
    volume = modal.Volume.from_name("demo-keeper-snapshots", create_if_missing=True)

    @app.function(image=modal.Image.debian_slim(python_version="3.12"), volumes={str(SNAPSHOTS): volume}, timeout=300)
    def keep_once():
        volume.reload()
        report = run_once(lambda name: modal.Dict.from_name(name, create_if_missing=True), SNAPSHOTS)
        volume.commit()
        print(json.dumps(report, sort_keys=True))
        return report

    @app.local_entrypoint()
    def main():
        print(json.dumps(keep_once.remote(), indent=1, sort_keys=True))
