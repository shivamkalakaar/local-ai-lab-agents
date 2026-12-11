#!/bin/bash
# Runs inside one visitor's Modal Sandbox (L4 GPU; outbound traffic limited to package registries and GitHub by the
# Sandbox's policy). Starts Inkling 2 Mini on llama-server with the notebook's L4 settings while prepare.py builds the
# workspace (sample project, gallery challenge, GitHub clone or uploaded zip), waits for the broker to write the
# tunnel's host name, then starts the Local Coder workspace in Auto mode.
# Progress goes to $RUN/state: loading -> model-ready -> starting-ui -> ready (or failed: <reason>).
set -uo pipefail
export RUN=/tmp/lc
mkdir -p "$RUN" /work /cache
# Package access for the agent's jailed commands, with caches and a pip venv (built into the image) under /cache.
export LOCAL_CODER_SHARE_NET=1 LOCAL_CODER_CACHE_DIR=/cache
stage() { echo "$1" >"$RUN/state.tmp" && mv "$RUN/state.tmp" "$RUN/state"; echo "$(date +%s) $1" >>"$RUN/stages"; }
fail() { stage "failed: $1"; tail -20 "$RUN/llama.log" "$RUN/backend.log" 2>/dev/null; sleep 30; exit 1; }
stage loading
python /opt/lc/prepare.py >"$RUN/prepare.log" 2>&1 &
PREPARE=$!

MODEL=/models/Inkling-2-Mini-UD-Q4_K_XL.gguf
[ -f "$MODEL" ] || fail "model file missing"
bash /opt/lc/llama.sh >"$RUN/llama.log" 2>&1 &
LLAMA=$!
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:8080/health | grep -q '"ok"' && break
  kill -0 "$LLAMA" 2>/dev/null || fail "llama-server stopped while loading"
  sleep 1
done
curl -sf http://127.0.0.1:8080/health | grep -q '"ok"' || fail "model not ready after 5 minutes"
stage model-ready

# The tunnel host is known only after the sandbox exists; the broker writes it here on its first status poll.
for _ in $(seq 1 600); do [ -s "$RUN/public-host" ] && break; sleep 0.5; done
[ -s "$RUN/public-host" ] || fail "no public host"
HOST=$(cat "$RUN/public-host")

stage preparing
wait "$PREPARE" || fail "$(cat "$RUN/prepare-error" 2>/dev/null || echo 'The workspace could not be prepared.')"
WORKSPACE=$(cat "$RUN/workspace")
TEST=$(cat "$RUN/test-command")
stage starting-ui
python -m coder.cli serve --host 0.0.0.0 --port 8000 --public-host "$HOST" --workspace "$WORKSPACE" --auto \
  --state-dir "$RUN/state-dir" --base-url http://127.0.0.1:8080/v1 --gpu "NVIDIA L4" --quant UD-Q4_K_XL \
  ${TEST:+--test-command "$TEST"} >"$RUN/backend.log" 2>&1 &
UI=$!
for _ in $(seq 1 120); do
  curl -sf -H "X-Local-Coder-Token: $LOCAL_CODER_TOKEN" http://127.0.0.1:8000/api/health >/dev/null && break
  kill -0 "$UI" 2>/dev/null || fail "workspace server stopped"
  sleep 0.5
done
curl -sf -H "X-Local-Coder-Token: $LOCAL_CODER_TOKEN" http://127.0.0.1:8000/api/health >/dev/null || fail "workspace not ready"
stage ready
wait -n "$LLAMA" "$UI"
fail "a server exited"
