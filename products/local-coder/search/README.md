# S11 harness search

This folder implements the search loop of Study S11. A strong open model proposes changes to the Local Coder
harness, and two small target models score each change on SWE-rebench tasks. The rules are fixed in the
pre-registration (`handoff/tasks/S11-preregistration.md`, frozen 2026-12-23). `rules.py` holds every threshold.

## What one iteration does

1. **Propose** (`propose.py`, `farmshare/lc3/search_propose.sbatch`). The proposer model is served with llama.cpp.
   Local Coder is its agent loop, in auto mode, guard and sandbox unchanged. On FarmShare its
   commands run in an offline Apptainer container (`container.py`). The workspace holds a read-only view of the
   archive (every variant, its scores and search-task traces), a writable copy of the current best harness, and
   the Local Coder source. The proposer writes one variant and a one-line predicted fix.
2. **Validate** (`validate.py`, CPU job). Every changed path must be on an allow-list of editable files: the
   `HarnessConfig` file, prompt files and tool modules. Any other change, for example to `coder/guard.py`, the
   sandbox, the benchmark or the tests, rejects the variant. The config must load, name only files inside the
   variant, and differ from every earlier variant. Tool modules pass static checks (`toolcheck.py`), and a small
   test subset must pass with the variant loaded.
3. **Stage 1.** The first 15 search tasks on both targets. The variant is dropped if its resolved count is at least
   3 below the current best on the same 30 runs.
4. **Stage 2.** All 80 search tasks on both targets. The variant becomes the current best if it resolves at least 2
   more of the 160 runs and neither target loses more than 1 task.
5. **Gate.** After every 5th iteration, if the current best changed, it runs on the 60 gate tasks. It becomes the
   confirmed harness if it resolves at least 1 more than the confirmed harness. Otherwise the search continues
   from the confirmed harness.

The search stops after 25 iterations or 100 evaluation GPU-hours. The final harness is the last confirmed one,
or the default if none passed a gate.

Each evaluation job serves one target on one GPU with the S4 server settings and runs `bench/swe/batch.py` with
`--harness-config`. Stage 2 reuses the Stage 1 run folder.

## The archive

One directory per variant under `variants/`: its files, parent, predicted fix, validation result, per-stage and
per-target results with links to the raw traces (`events.jsonl`), and GPU-hours. `state.json` holds the current
best, the confirmed harness, the iteration count and the current jobs. Writes are atomic, and every step can be
run again. `archive.py` documents the layout.

## Commands

On FarmShare, from `/scratch/users/$USER/lc3/swe/code` (a copy of this product folder):

```
python -m search.drive init --config my-search.toml --archive /scratch/users/$USER/lc3/search/s11
python -m search.drive next --archive /scratch/users/$USER/lc3/search/s11 --dry-run
python -m search.drive next --archive /scratch/users/$USER/lc3/search/s11
python -m search.analyze --spec final-runs.json --out s11_analysis.json --archive /scratch/users/$USER/lc3/search/s11
```

`example.toml` shows the settings: the proposer, the two targets chosen after Phase 1, and their Phase 1
baseline runs. `next` submits the next Slurm jobs, and each job calls `next` when it ends. `next` counts all of
the user's GPUs and never exceeds 4, excludes nodes barley-02 and oat-01, and never cancels or changes a job. A
job that ends without a result is submitted once more. Then the driver halts until `next --retry`.

`analyze.py` computes the pre-registered final comparison (primary and secondary endpoints) as one JSON file.

## Tests

`fake.py` provides a fake proposer, evaluator and Slurm queue, so the whole loop runs in pytest with no model
and no cluster: `uv run pytest tests/test_search*.py`.

## Data use

The proposer writes harness code only. Its outputs are never used as training data.
