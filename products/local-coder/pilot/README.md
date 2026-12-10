# Pilot comparison: Local Coder vs mini-swe-agent

A quick, fair side-by-side test of two harnesses on the same model before the full benchmark (plan M5).

```bash
cd products/local-coder/pilot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e vendor/mini-swe-agent "httpx>=0.27,<1" "jsonschema>=4.20" "PyYAML>=6" pytest
.venv/bin/python compare.py --runs 3          # 17 tasks × 2 harnesses × 3 runs
```
`vendor/` holds fresh clones of mini-swe-agent (tag v2.4.6, the version Thinking Machines used) and Aider's polyglot benchmark. Results go to `runs/<time>/`: `report.md`, `results.json`, `proxy.jsonl`, and each run's files.

## What is held equal

| | How |
|---|---|
| Model and provider | Every request goes through `proxy.py`. It forces `thinkingmachines/inkling-2-mini` on PrimeIntellect fp4, with no fallback to other providers. |
| Sampling | The proxy forces temperature 1.0, top_p 1.0, top_k 0, min_p 0, max_tokens 8192 and reasoning effort high on every request. It drops anything else a harness sends that could change the output. |
| API key | Only the proxy has it. Both harnesses get a dummy key. |
| Tasks | The same 17 Exercism Python exercises (every other one of the 34, in sorted order). The other 17 are kept unseen for the held-out benchmark. The same task text: instructions, file names, test command, "don't change the test file". |
| Limits | 60 model calls, 120 s per command, 15 min per task. |
| Sandbox | The same macOS `sandbox-exec` profile for both harness processes and everything they run. They can write only to their own run folder and can reach only the proxy over the network. They can't read the home folder, other runs or the reference solutions. |
| Scoring | The original test file is copied back, then pytest decides pass or fail. Editing the tests can't help, and an edited test file is counted. |

## What differs on purpose (that's what is being compared)

- **Prompts.** mini-swe-agent uses its stock `mini.yaml`. Local Coder uses its own system prompt.
- **Tools.** mini-swe-agent has one tool, `bash`. Local Coder has 13: read, list, glob, grep, fuzzy edit, write, run, run_tests, todo, ask_user, explore, remember, recall.
- **Context handling.** Local Coder works within its own 64K budget and masks old tool results. mini-swe-agent keeps the full history.
- **Recovery.** For example, when a reply is cut off at the output limit, mini says "be concise" and keeps going. Local Coder nudges once, and stops the second time.

## Setup notes
- The provider rejects `parallel_tool_calls` when it must honor every setting, so the proxy drops it. The model can still return several calls in one reply.
- Run folders live in `/private/tmp/lc-pilot/`. Pytest searches parent folders for a config file, and inside the repo it finds `products/local-coder/pyproject.toml`, which the sandbox can't read. That broke test runs for both harnesses until the folders were moved.
- `LITELLM_MODE=PRODUCTION` stops litellm from searching parent folders for a `.env` file. The sandbox would block the read, and litellm crashed on it.
