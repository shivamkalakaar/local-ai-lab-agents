# Repository-level coding tasks (SWE-rebench)

This folder holds the task set and the runner for the harness search study for small coding models. The
pre-registration fixes the splits, the protocol and the comparisons before any search iteration runs.

## Task set
The tasks come from SWE-rebench V2.1 (`ibragim-bad/SWE-rebench-V2.1`, with its Harbor task files) and from the
SWE-rebench leaderboard (`nebius/SWE-rebench-leaderboard`). Both datasets are released under CC-BY-4.0, and each
repository keeps its own license, which `splits/manifest.jsonl` lists per task. This folder stores only task
identifiers, commits, image digests and checksums. Issue texts and tests are fetched from the public datasets.

| Split | Tasks | Task dates | Use |
|---|---|---|---|
| search | 80 | 2023-01 to 2025-04 | scored at every search iteration |
| gate | 60 | 2023-01 to 2025-04 | checked every five iterations, to detect overfitting to the search split |
| test | 160 | 2025-01 to 2025-07 | run once, after the search |
| fresh | 96 | 2026-03 to 2026-05 | run once, after the search; Python only, after every stated model cutoff |

The 396 tasks cover Python (196), Go, TypeScript, JavaScript and Rust (50 each). Search, gate and test share no
repository. Excluded: the 12 SWE-bench repositories, Exercism, repositories shared with SWE-bench Multilingual,
Multi-SWE-bench or SWE-PolyBench, and tasks whose failing tests are weak. A task is kept only when the empty patch
fails and the reference patch passes twice, with the network off. `splits/dropped.tsv` lists every candidate that
was not kept, with the reason. Check the files with `sha256sum -c SHA256SUMS` in `splits/`.

## Protocol
The agent receives the issue text only; no harness receives the task's test command. Commands run inside the task's
Apptainer image with no network, and the deny-rule guard checks every command. The patch is graded in a fresh
container. Limits: 60 model calls per task, 300 s per command and 45 minutes of wall clock per task; a timeout counts
as unresolved.

## Files
- `selection.py`, `build.py`, `validate.py`, `finalize.py`: fetch the datasets, build and validate the images, and
  freeze the splits.
- `taskenv.py`, `executor.py`, `run.py`: run Local Coder on one task and grade its patch.
- `batch.py`: run whole splits against one served model, with resume and a per-task time limit.
- `probe/`: the feasibility checks run before the splits were frozen.

Run one split against a llama.cpp server:

```
python -m bench.swe.batch --split search gate --out RUN --base-url http://127.0.0.1:8080/v1 --profile P
```
