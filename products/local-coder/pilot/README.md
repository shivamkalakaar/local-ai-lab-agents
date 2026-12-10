# Pilot comparison of Local Coder and mini-swe-agent

This pilot compares two harnesses, Local Coder (ours) and mini-swe-agent v2.4.6, with the same model on 17 Exercism
Python exercises, as a side-by-side test before the full benchmark (milestone M5 of the plan). A metering proxy fixes
the model, the provider and the sampling settings, and both harnesses run under the same macOS sandbox profile. Each
harness attempts each task three times. The prompts, tools, context handling and recovery behavior differ by design,
since these are what the pilot compares (Section 3). The other 17 exercises are held out for the full benchmark. Each
run writes its results to `runs/<time>/report.md`; this document describes the protocol.

## 1 Usage

```bash
cd products/local-coder/pilot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e vendor/mini-swe-agent "httpx>=0.27,<1" "jsonschema>=4.20" "PyYAML>=6" pytest
.venv/bin/python compare.py --runs 3          # 17 tasks × 2 harnesses × 3 runs
```

`vendor/` holds fresh clones of mini-swe-agent (tag v2.4.6, the version Thinking Machines used) and Aider's polyglot
benchmark. Results are written to `runs/<time>/`: `report.md`, `results.json`, `proxy.jsonl`, and the files of each
run.

## 2 Controlled conditions

Table 1 lists the conditions held equal and the mechanism that enforces each one.

*Table 1. Conditions held equal across the two harnesses.*

| | How |
|---|---|
| Model and provider | Every request goes through `proxy.py`. It forces `thinkingmachines/inkling-2-mini` on PrimeIntellect fp4, with no fallback to other providers. |
| Sampling | The proxy forces temperature 1.0, top_p 1.0, top_k 0, min_p 0, max_tokens 8192 and reasoning effort high on every request. It drops any other field that a harness sends and that could change the output. |
| API key | Only the proxy holds it. Both harnesses receive a dummy key. |
| Tasks | The same 17 Exercism Python exercises (every other one of the 34, in sorted order). The other 17 are kept unseen for the held-out benchmark. The same task text: instructions, file names, test command, "don't change the test file". |
| Limits | 60 model calls, 120 s per command, 15 min per task. |
| Sandbox | The same macOS `sandbox-exec` profile for both harness processes and everything they run. They can write only to their own run folder and can reach only the proxy over the network. They cannot read the home folder, other runs or the reference solutions. |
| Scoring | The original test file is copied back, and pytest then determines pass or fail. Editing the tests cannot help, and an edited test file is counted. |

## 3 Differences by design

The two harnesses differ in four respects, which are the object of the comparison.

**Prompts.** mini-swe-agent uses its stock `mini.yaml`. Local Coder uses its own system prompt.

**Tools.** mini-swe-agent has one tool, `bash`. Local Coder has 13: read, list, glob, grep, fuzzy edit, write, run,
run_tests, todo, ask_user, explore, remember, recall.

**Context handling.** Local Coder works within its own 64K budget and masks old tool results. mini-swe-agent keeps
the full history.

**Recovery.** The harnesses also differ in how they recover from errors. For example, when a reply is cut off at the
output limit, mini says "be concise" and continues. Local Coder sends one reminder and stops the second time.

## 4 Implementation notes

- The provider rejects `parallel_tool_calls` when it must honor every setting, so the proxy drops it. The model can
  still return several calls in one reply.
- Run folders live in `/private/tmp/lc-pilot/`. Pytest searches parent folders for a configuration file, and inside
  the repository it finds `products/local-coder/pyproject.toml`, which the sandbox cannot read. This broke test runs
  for both harnesses until the folders were moved.
- `LITELLM_MODE=PRODUCTION` stops litellm from searching parent folders for a `.env` file. The sandbox would block
  that read, and litellm crashed on it.

## References

- SWE-agent team. mini-swe-agent. GitHub repository, MIT license. https://github.com/SWE-agent/mini-swe-agent
- Aider-AI. polyglot-benchmark: Coding problems used in aider's polyglot benchmark. GitHub repository.
  https://github.com/Aider-AI/polyglot-benchmark
