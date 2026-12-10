#!/bin/sh
set -eu
dest=${1:-pilot/vendor/polyglot-benchmark}
revision=7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f
if [ ! -d "$dest/.git" ]; then
  mkdir -p "$(dirname "$dest")"
  git init -q "$dest"
fi
if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$dest" fetch -q --depth 1 https://github.com/Aider-AI/polyglot-benchmark.git "$revision"
  git -C "$dest" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$dest" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$dest" status --porcelain --untracked-files=all)"
