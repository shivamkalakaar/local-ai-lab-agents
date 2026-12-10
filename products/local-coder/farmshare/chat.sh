#!/bin/bash
# Talk to the Local Coder agent in a running chat session (start one with chat-session.sbatch).
#   bash chat.sh [WORKSPACE] [--test-command "pytest -q"] [--auto]
# Runs on the login node. The agent itself runs inside the session's job, on the GPU node,
# next to the model. It asks before it runs any shell command; answer y or n.
# With --auto it runs commands without asking. Deny rules, protected paths and the workspace limit still apply.
# Any other arguments go to the agent (coder.cli chat). Leave out WORKSPACE to use this folder.
# Ctrl-D ends the conversation. The model keeps running until the session ends (scancel <job id>).
set -eo pipefail
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then WS=$(realpath -- "$1"); shift; else WS=$(realpath -- "$PWD"); fi
DIR=/scratch/users/$USER/local-coder-chat
PRODUCT=~/tinkering/local-ai-lab-agents/products/local-coder
JOB=$(squeue -a -h -u "$USER" -n inkling-chat -t RUNNING -o %i | head -1)  # -a: the interactive partition is hidden
if [ -z "$JOB" ]; then
  echo "No chat session is running."
  squeue -a -u "$USER" -n inkling-chat -o "%.9i %.12j %.8T %.20S" 2>/dev/null | sed 1d | sed 's/^/  waiting: /'
  echo "Start one with: sbatch $PRODUCT/farmshare/chat-session.sbatch"
  exit 1
fi
if [ ! -f "$DIR/ready-$JOB" ]; then
  echo "Session $JOB is running but the model is still loading. Try again in a minute."
  exit 1
fi
read -r _ NODE PORT <"$DIR/ready-$JOB"
echo "Connected to session $JOB on $NODE. Workspace: $WS"
echo "Type a request at 'You>'. The agent asks before each command (not with --auto). Ctrl-D to leave."
PTY=--pty
[ -t 0 ] || PTY=   # piped input (for tests) cannot use a terminal
# /usr/bin/env, not env: uv puts a non-executable ~/.local/bin/env first on login shells' PATH.
# The agent's own venv goes first on PATH, so its commands find python and pytest.
exec srun --jobid="$JOB" --overlap $PTY /usr/bin/env PYTHONPATH="$PRODUCT" PATH="$PRODUCT/pilot/.venv/bin:$PATH" \
  "$PRODUCT/pilot/.venv/bin/python" -m coder.cli chat --workspace "$WS" \
  --base-url "http://127.0.0.1:$PORT/v1" "$@"
