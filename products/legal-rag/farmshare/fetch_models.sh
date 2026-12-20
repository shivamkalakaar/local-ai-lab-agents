#!/bin/bash
# Run on a FarmShare login node, which has network access (no GPU needed). Caches the pinned revisions of the
# embedder, reranker and verifier in the Hugging Face cache, because the jobs run with HF_HUB_OFFLINE=1.
# Arguments select models (embedder, reranker, verifier); without arguments all three are fetched.
# EmbeddingGemma is gated: accept its terms on Hugging Face and log in (hf auth login) before fetching it.
#   bash farmshare/fetch_models.sh [embedder] [reranker] [verifier] [--dry-run]
source "${LEGAL_RAG_ROOT:-$PWD}/farmshare/common.sh"
ROLES=()
for arg in "$@"; do [[ "$arg" == --dry-run ]] || ROLES+=("$arg"); done
run env HF_HUB_OFFLINE=0 "$PY" -m legal_rag.models ${ROLES[@]+"${ROLES[@]}"}
