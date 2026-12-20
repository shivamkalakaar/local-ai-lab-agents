# Hosted demonstration

This folder contains the code for a hosted Legal RAG demonstration on Modal, adapted from the hosted Local Coder
demonstration (`products/local-coder/hosted/`). None of it has been run: no image has been built, no Volume
filled, no Sandbox started and no money spent. The commands below are the ones to run, in order, after approval.

A visitor enters an invite code on the demonstration page. The broker starts a dedicated Modal Sandbox for that
visitor with one L40S GPU. Inside it, `supervisor.py` starts llama-server with Gemma 4 31B-it (Q8_0) and the Legal
RAG server over the prebuilt `demo-cc` index (1,115 CUAD and ContractNLI texts, CC BY 4.0). The Sandbox has no
outbound network access (`OutboundRoute.any().block()` is its only route); the visitor reaches the server through
Modal's encrypted tunnel. Models and the index load from a read-only Volume, so the Sandbox holds no credentials.
It ends after 20 minutes, or after 5 minutes without traffic.

| File | Role |
|---|---|
| `modal_app.py` | Images (llama.cpp b13146, the build used on FarmShare, the Legal RAG wheel with model dependencies), Volume, broker API, model download, asset check, image publication, settlement sweep |
| `supervisor.py` | Runs in each Sandbox: starts both servers and writes the stage file |
| `ledger.py` | Shared monthly ledger (reserve, settle, refund) and session accounting; no Modal dependency |
| `codes.py` | Creates, lists and revokes invite codes tagged `lr-demo` (only SHA-256 hashes are stored) |
| `smoke.py` | One Sandbox without the broker: stage timings, one search and one answer with span checks, isolation and ledger checks |

## Stage file

`supervisor.py` writes one of `loading-index`, `search-ready`, `model-ready` or `ready` to `/tmp/lr/state`, or
`failed: <reason>`. The Legal RAG server starts once the broker has written the tunnel host name, because the server
accepts only that host. `search-ready` means `/api/health` reports `search_ready`: search works, and the broker hands
out the session link at this stage. `model-ready` means llama-server has loaded the generator, and `ready` means
`/api/health` also reports `model_ready`, so answers work. When the broker's status check finds that a Sandbox
failed or stopped before `search-ready`, the session returns its use to the invite code.

## Volume layout (`legal-rag-demo-assets`)

| Path | Content |
|---|---|
| `/gguf/gemma-4-31B-it-Q8_0.gguf` | Generator, from `unsloth/gemma-4-31B-it-GGUF` at revision `c1ac76e9`, SHA-256 `d5808e58...` (checked) |
| `/hf/hub/` | Hugging Face cache with EmbeddingGemma, the Granite reranker and MiniCheck at the revisions in `MODELS.md` |
| `/index/demo-cc/` | LanceDB index of `demo-cc` built on FarmShare (`farmshare/index.sbatch` with `CORPUS=demo-cc`) |

## Spending

The broker books sessions in the ledger of the hosted Local Coder demonstration: the Modal Dict
`local-coder-demo-state`, key `ledger:YYYY-MM`. The two demonstrations therefore share one monthly cap of $25. A
session reserves 21 minutes at the estimated rate when it starts and is settled to the time it ran when it ends; a
session whose Sandbox cannot be created is refunded. New sessions are refused once a reservation would pass the cap.
Codes, sessions and the image id are kept in this demonstration's own Dict, `legal-rag-demo-state`, so that its keys
never collide with Local Coder's.

**Cost estimate (not measured).** From Modal's pricing page on 2026-12-11: L40S $0.000553 per second, Sandbox CPU
$0.00003942 per core-second and Sandbox memory $0.00000667 per GiB-second. With 4 cores and 16 GiB, this gives
$0.000817 per second, which `ledger.DOLLARS_PER_SECOND` rounds up to $0.00085. A full 20-minute session then costs
about $1.02 and reserves $1.07. The brief's figure of $0.75 per session is close to the GPU price alone ($0.66).
Memory used beyond the 16 GiB request is billed in addition, and the smoke run reports the peak. The smoke run
itself is one session of about 10 to 15 minutes (about $0.50 to $0.80 at this rate). Image builds, the model download
(about 33 GB for the generator) and Volume storage are billed separately and are not included in this estimate. After the first
sessions, replace the rate with the measured one from Modal's usage page.

**Known limitation.** The Local Coder broker updates the same ledger key with its own lock, and the two brokers run
in separate containers. Two reservations that arrive at the same moment could therefore overwrite each other's
update. The window is the time between one Dict read and the following write. The Local Coder README asks for a
$30 workspace budget in Modal as a second, provider-side limit. The settlement sweep and the broker can also settle the same session
concurrently, as in Local Coder.

## Commands (for the reviewer, after approval)

Run from `products/legal-rag`:

```bash
cd web && npm ci && npm run build && cd ..
uv build --wheel -o hosted/build
modal secret create huggingface HF_TOKEN=<token of an account that accepted the EmbeddingGemma terms>
modal run hosted/modal_app.py::download_models          # generator (SHA-256 checked) and the three pinned models
modal volume put legal-rag-demo-assets <local copy of the demo-cc index> /index/demo-cc
modal run hosted/modal_app.py::check_assets              # digest, model snapshots, index manifest
modal run hosted/modal_app.py::publish_image             # records the Sandbox image id; rebuild the wheel first after any code change
python hosted/smoke.py                                   # one session; prints a JSON report
LR_PAGES_ORIGINS=https://<site host> modal deploy hosted/modal_app.py   # prints the broker URL
python hosted/codes.py add --label "Partner A" --limit 3
python hosted/codes.py list                              # codes and this month's shared ledger
```

`smoke.py` and `codes.py` need the Modal client and `httpx` in the Python that runs them. Before deploying, set the
frozen dev configuration (support threshold, routing thresholds, reranker) in `CONFIG` in `modal_app.py`. Lower
`supervisor.CONTEXT` if llama-server cannot allocate its cache.

## Tests

`tests/test_hosted.py` runs offline with fakes: reservation, settlement, refund and cap arithmetic on the shared
ledger key, the return of an invite code's use, and the order, atomicity and failure cases of the stage protocol.
