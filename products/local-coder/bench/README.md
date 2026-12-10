# Aider Polyglot evaluation

This folder contains the protocol and code for an evaluation of three coding-agent harnesses on the 225 exercises of
the Aider Polyglot benchmark (Aider, 2024), which span C++, Go, Java, JavaScript, Python and Rust. The harnesses are
Local Coder (ours), mini-swe-agent and Pi. All three use the same model (Inkling 2
Mini UD-Q4_K_XL served by llama.cpp), sampling settings, limits, executor and scorer, so that differences in pass rate
reflect the harnesses. The evaluation has three stages: a model-free self-check (**check**), one exercise per
language with each harness (**smoke**), and the full run (**full**), which starts only after review of the smoke run.
This document describes the protocol and reports no results. The protocol departs from Aider's own evaluation in two
respects: each exercise receives one agent session instead of two attempts, and `.docs/introduction.md` is omitted
(Section 5).

## 1 Usage

Open `notebooks/polyglot.ipynb` in Colab and choose **Run all**. The notebook includes the frozen source. **check**
runs on CPU and saves stub and reference evidence for all 225 exercises. **smoke** runs one exercise per language with
each of the three harnesses on an L4. Paste the final `LOCAL_CODER_POLYGLOT` line for review. Select **full** after
Claude and the benchmark owner review the smoke.

For simultaneous full sessions, use the same Drive folder and distinct one-based shards such as `1/3`, `2/3` and
`3/3`. Resume with the same settings. Each attempt starts in a fresh workspace. The first model reply is recorded on
Drive before the harness can act on it. A session that ends after a model reply is final. If infrastructure fails
before any reply, resume starts a fresh attempt. Resume skips completed pairs.

## 2 Protocol

### 2.1 Controlled conditions

Table 1 lists the settings that are identical for the three harnesses.

*Table 1. Settings held equal across Local Coder, mini-swe-agent and Pi.*

| Setting | Local Coder, mini-swe-agent and Pi |
|---|---|
| Model | Inkling 2 Mini UD-Q4_K_XL, q8_0 key–value (KV) cache, 65,536 tokens per slot, one verified server build. |
| Sampling | The proxy forces temperature 1, top_p 1, top_k 0, min_p 0, 8,192 output tokens and high reasoning effort for both streamed and buffered replies. |
| Exercises | All 225 exercises across C++, Go, Java, JavaScript, Python and Rust. Each harness receives the same instructions, optional appended instructions, file names, test command and request to preserve the tests. Aider also includes `.docs/introduction.md`; this evaluation omits it. |
| Limits | One agent session with visible tests, 60 metered calls, 120 seconds per command and 15 minutes per task. Aider's chat-model evaluation gives two attempts. |
| Workspace and isolation | Each command uses the same executor, deny rules and isolation mode. The setup removes reference solutions and exercise metadata from each workspace. |
| Scoring | The scorer copies solution changes into a clean tree, restores the enabled upstream tests, runs only the upstream test files and records edited test files. C++ enables the full Catch suite. Java and Rust enable their disabled tests. JavaScript enables `xtest`, `xit`, `xdescribe` and `.skip`, including the upstream optional tests in `palindrome-products` and `robot-name`. Preparation rejects remaining inactive Jest registrations. |

### 2.2 Harness configurations and isolation

Local Coder uses its auto session. mini-swe-agent uses the release's stock prompt and bash tool. Pi uses headless JSON
mode and its four standard tools. The jail (the command isolation described in the next paragraph) covers shell commands.
The harness processes retain access to their local model proxy. Local Coder and Pi confine their file tools with
`checked_path`.

Commands run under network-isolated Bubblewrap on supported Linux hosts or under a macOS sandbox profile. On Colab
hosts without namespaces, the fallback uses per-exercise directories, separate user IDs when running as root, a
socket filter and private local inter-process communication (IPC). The report states whether Landlock also
restricted file access. Toolchains are read-only under filesystem isolation. Dependencies that take locks receive
private writable copies.

### 2.3 Timeouts and scoring

Each shell command has 120 seconds. A timed-out command returns 124 to the agent, which may continue. The agent
session ends after 900 seconds. Independent scoring then receives its own 120 seconds.

After a model reply, all three harnesses receive the score earned by their final workspace. This includes sessions
that end at a call cap, a full context window, a session timeout or a harness error. The result records the harness
status, crash flag, timeout flag and limit reason. Reports count crashes, session timeouts and limit hits separately.

The scorer runs only the upstream test files. Pytest and Jest receive the listed test files. Cargo receives one
`--test` target per upstream `tests/*.rs` file, so unit tests and doc tests inside `src/` do not run. Go, Gradle and
CMake build only the upstream test files, because the scoring tree carries solution files only. Catch cases count only
when they come from the upstream test file. The self-check counts the reference solution with the same command.

A pass requires the clean suite to exit zero and to run at least as many tests as the reference solution. Extra
passing tests cannot fail a correct solution. Fewer tests, or a missing count, fail the score. The scorer records both
counts. It counts executed cases from Catch XML, Go test events, Gradle XML, Jest JSON, pytest XML and Rust test
summaries.

### 2.4 Scorer and infrastructure failures

Scorer exits 125, 126 and 127 come from the executor, not from the tests. They leave the row incomplete. Resume runs
the scorer again on its saved input and keeps the original model attempt. After three such tries the row is final: it
fails as a scorer failure, with the last exit and output line as its reason.

If the runtime disconnects after a reply but before the session ends and saves its workspace, the attempt is an
infrastructure failure. Resume reruns the session from a fresh workspace and records the interrupted attempt. A pair
receives at most three interrupted attempts. After the third, the runner records a failed interrupted session, so
that a session that repeatedly takes down its runtime cannot loop.

### 2.5 Self-check, exclusions and paired comparison

The run configuration freezes the model-free reference counts and the reason for each self-check exception. A failed
self-check runs once more, and only a failure that repeats becomes an exception. All three harnesses skip the same
excluded exercises. The smoke run uses the first eligible exercise in each language. The full run requires 18 scored
smoke sessions from the same freeze, and review. Reports show planned sessions, scored sessions and the excluded
exercises. Paired comparisons use the exercises scored for both harnesses.

## 3 Outputs

Drive holds `selfcheck/checks/<language>/<exercise>.json` and a coverage report. The `smoke/` and `full/` folders
contain the effective configuration, `pairs/r1/<language>/<exercise>/<harness>.json`, per-attempt logs, reports and
the recount. After the approved full run, copy these outputs to `bench/results/`. Runtime hours per 100 sessions
measure occupied notebook time across slots; setup, downloads and self-checks are excluded.

Each attempt has an ID and a metering log. The report includes attempt counts, interrupted attempts, crash counts and
rates, scorer failures and HTTP 502 counts per harness. The compact smoke report carries the 502 counts so that the
reviewer can check buffered and streamed requests. The paired bootstrap uses matched exercises, seed 174 and 3,000
draws.

## 4 Reproducibility

From the product directory, the same runner accepts another OpenAI-compatible endpoint. Use `--counting portable` if
that server lacks llama.cpp's tokenizer endpoints. Supply an optional upstream credential through `BENCH_API_KEY`.
The notebook uses its local server.

```sh
sh bench/fetch.sh
python -m bench.run --mode check --cache "$CACHE" --out "$RESULTS"
python -m bench.run --mode smoke --shard 1/1 --base-url "$BASE_URL" --cache "$CACHE" --out "$RESULTS"
python -m bench.report "$RESULTS/smoke" --mode smoke
python -m bench.recount "$RESULTS/smoke"
```

The setup cell installs its apt packages by exact version from a dated Ubuntu archive, then runs `npm ci` from the
bundled Node, Pi and Jest locks. It keeps Cargo locks on Drive and reuses them in fresh runtimes. The version record
includes the selected apt versions, npm and Cargo lock hashes, and compiler versions. The Python version is pinned in
`config.json` and the harness packages in `requirements.txt`.

Colab uses b12931 because b12949 has no published Linux CUDA archive. The setup verifies both b12931 CUDA 12.8
archives. If the runtime needs a source build, it builds the same revision and shares the executable through Drive.
Runs record the SHA-256 digests of the executable and the GGUF file. [llama.cpp release assets](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12931) · [GGUF file](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-Q4_K_XL.gguf) · [Pi's llama.cpp guide](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/llama-cpp.md)

## 5 Limitations

The protocol departs from Aider's chat-model evaluation in two respects. Each exercise receives one agent session
with visible tests, whereas Aider's evaluation gives two attempts, and the `.docs/introduction.md` file that Aider
includes is omitted. Pass rates are therefore not directly comparable with those on Aider's leaderboard.

## References

- Aider. 2024. o1 tops aider's new polyglot leaderboard. Blog post, December 21, 2024.
  https://aider.chat/2024/12/21/polyglot.html
- Aider-AI. polyglot-benchmark: Coding problems used in aider's polyglot benchmark. GitHub repository.
  https://github.com/Aider-AI/polyglot-benchmark
- earendil-works. pi: AI agent toolkit, including a coding agent CLI. GitHub repository, MIT license.
  https://github.com/earendil-works/pi
- SWE-agent team. mini-swe-agent. GitHub repository, MIT license. https://github.com/SWE-agent/mini-swe-agent
