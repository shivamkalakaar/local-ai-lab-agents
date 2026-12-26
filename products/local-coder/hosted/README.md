# Hosted demonstration

Visitors enter an invite code on `docs/demo/` (the site page) and choose a workspace: a gallery challenge, a public
GitHub repository, a zip archive or the sample project. The broker starts a dedicated Modal Sandbox for that visitor,
with one L4 GPU, running llama-server with Inkling 2 Mini (`llama.sh`) and the Local Coder workspace in Auto mode
(`entrypoint.sh`). The workspace is prepared while the model loads (`prepare.py`). The Sandbox holds no credentials and
ends after 20 minutes, or after 5 minutes without traffic.

Outbound traffic is limited by the Sandbox's policy to package registries (PyPI, npm, crates.io, the Go module proxy,
Maven Central, Gradle) and GitHub (`PACKAGE_SITES` in `modal_app.py`); every other connection is blocked. Inside the
Sandbox, the agent's commands run in Local Coder's bubblewrap jail with `LOCAL_CODER_SHARE_NET=1` and
`LOCAL_CODER_CACHE_DIR=/cache`, so dependency installs reach the registries and their caches stay outside the
workspace. Toolchains (Python 3.12, Node.js 22, Go 1.27, Rust 1.93.1, Java with Maven, C++ with CMake) are installed
under `/usr/local` and pinned by SHA-256 where downloaded.

| File | Role |
|---|---|
| `modal_app.py` | Image (toolchains, llama.cpp b12931, Local Coder wheel), weights Volume, outbound policy, broker API, ledger sweep |
| `entrypoint.sh` | Runs in each Sandbox: model server and workspace preparation, then the workspace once the broker supplies the tunnel host |
| `llama.sh` | llama-server settings shared by the demonstration and the gallery measurement |
| `prepare.py` | Builds the workspace from the chosen source and infers a test command; checks archive and clone limits |
| `codes.py` | Creates, lists and revokes invite codes (only SHA-256 hashes are stored) |
| `keeper.py` | Run by hand: renews the lasting Dict entries of both demonstrations (invite codes, image id, spending ledger), which Modal expires after 7 idle days, backs them up to a Volume and restores missing ones |
| `smoke.py`, `probe_toolchains.py` | One Sandbox without the broker: timings, isolation checks, and one project per language built through the jail |
| `measure.py`, `measure_runner.py` | Gallery measurement: repeated headless runs per challenge, scored on the restored original tests |
| `measurements.json`, `measure-logs/` | Measured runs shown on the demo page, and the event log of each run |
| `challenge-solutions/` | Reference patches for the gallery (kept outside `gallery/` so that the agent cannot read them) |
| `verify_gallery.py` | Confirms that each challenge fails as supplied and passes with its reference patch |
| `build_web.py` | Builds `web/out` with Node.js 22 in a Modal CPU container, for machines without a recent Node.js |

## Setup

```bash
uv build --wheel -o hosted/build                         # from products/local-coder (after building web/out)
modal run hosted/modal_app.py::download_weights          # once; checks SHA-256 e6427665...
python hosted/smoke.py --probe                           # one Sandbox: timings, checks, one project per language
modal run hosted/modal_app.py::publish_image             # records the Sandbox image id for the broker
modal deploy hosted/modal_app.py                         # prints the broker URL
# set DEMO_BROKER in site/lab_home.py to that URL and rebuild the site
python hosted/codes.py add --label "Partner A" --limit 3
modal run hosted/keeper.py                               # after a quiet week: renew, back up, restore codes/image/ledger
python hosted/measure.py --runs 5 --sandboxes 6          # writes measurements.json for the demo page
```

## Limits

- **Uploads:** a zip archive of at most 10 MB, 5,000 entries and 50 MB unpacked, with no absolute, parent-relative or
  linked paths. The broker and `prepare.py` both check these limits. A refused archive ends the session and returns
  the invite code's use.
- **GitHub:** public `https://github.com/<owner>/<repository>` addresses only, cloned with `--depth 1`, at most 20,000
  files and 200 MB.
- **Spending:** the broker reserves 21 minutes of the estimated per-second cost when a session starts, and settles it
  to the time used when the session ends. It stops new sessions once the month's ledger would pass `DOLLAR_CAP` ($25).
  The gallery measurement adds its GPU time to the same ledger. Set the workspace budget in Modal (Usage and Billing)
  to $30 as a second, provider-side limit. At most two visitor Sandboxes run at once.
