"""The pre-registered S11 decision rules as pure functions.

Every number in the first block comes from handoff/tasks/S11-preregistration.md (frozen 2026-12-23). Changing
one of them is a deviation from the pre-registration and must be reported as one. The second block holds
operating limits of the loop that the pre-registration does not set.
"""

# ---- pre-registered (S11-preregistration.md, "Search procedure" and "Final comparison") -------------------
N_TARGETS = 2                 # "Search targets": two models
STAGE1_TASKS = 15             # Stage 1: "the first 15 of search.txt"
STAGE1_DROP_MARGIN = 3        # drop if the count over both targets is at least 3 below the current best (30 runs)
SEARCH_TASKS = 80             # Stage 2: "all 80 search tasks"
STAGE2_ACCEPT_MARGIN = 2      # accept if at least 2 higher than the current best (out of 160 runs) ...
STAGE2_MAX_TARGET_LOSS = 1    # ... and neither target loses more than 1 task
GATE_EVERY = 5                # gate "after every 5 iterations, if the current best changed"
GATE_TASKS = 60
GATE_CONFIRM_MARGIN = 1       # confirmed if the gate count over both targets is at least 1 higher
MAX_ITERATIONS = 25           # budget: at most 25 iterations ...
MAX_EVAL_GPU_HOURS = 100.0    # ... or 100 L40S-hours for evaluation, whichever comes first
TEST_TASKS = 160
FRESH_TASKS = 96
FRESH_CLEAN_TASKS = 93        # fresh tasks from repos not in search or gate
POLYGLOT_EXERCISES = 225
PRIMARY_RUNS = 3              # 3 runs per arm and search target
HELD_OUT_RUNS = 1             # 1 run per arm for each held-out model (and for Polyglot)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CI_LEVEL = 0.95
POLYGLOT_MIN_LOWER_POINTS = -2.0  # (d) non-regression if the lower bound of final - default is above -2 points

# ---- operating limits (not in the pre-registration) ------------------------------------------------------
MAX_GPUS_PER_USER = 4             # FarmShare per-user GPU limit
EXCLUDE_NODES = "barley-02,oat-01"
MAX_JOB_ATTEMPTS = 2              # submissions of one job before the driver halts for a person
MAX_PROPOSE_ATTEMPTS = 3          # proposer runs per iteration that may end without a variant
WAIT_MINUTES = 20                 # delay of the CPU job that calls `next` again when GPUs are busy


def total(counts):
    return sum(counts.values())


def _check(candidate, reference):
    if set(candidate) != set(reference) or len(candidate) != N_TARGETS:
        raise ValueError(f"Need counts for the same {N_TARGETS} targets, got {sorted(candidate)} and {sorted(reference)}.")


def stage1_drop(candidate, best):
    """Stage 1. candidate and best map target -> resolved count on the first 15 search tasks."""
    _check(candidate, best)
    drop = total(candidate) <= total(best) - STAGE1_DROP_MARGIN
    return drop, dict(candidate=dict(candidate), best=dict(best), candidate_total=total(candidate),
                      best_total=total(best), threshold=total(best) - STAGE1_DROP_MARGIN, drop=drop)


def stage2_accept(candidate, best):
    """Stage 2. Counts on all 80 search tasks per target."""
    _check(candidate, best)
    gain = total(candidate) - total(best)
    losses = {t: best[t] - candidate[t] for t in candidate}
    accept = gain >= STAGE2_ACCEPT_MARGIN and all(loss <= STAGE2_MAX_TARGET_LOSS for loss in losses.values())
    return accept, dict(candidate=dict(candidate), best=dict(best), gain=gain, losses=losses, accept=accept)


def gate_due(completed_iterations, best, confirmed):
    """The gate runs after every 5th completed iteration, if the current best is not the confirmed harness."""
    return completed_iterations > 0 and completed_iterations % GATE_EVERY == 0 and best != confirmed


def gate_confirm(candidate, confirmed):
    """Gate. Counts on the 60 gate tasks per target for the current best and the confirmed harness."""
    _check(candidate, confirmed)
    gain = total(candidate) - total(confirmed)
    ok = gain >= GATE_CONFIRM_MARGIN
    return ok, dict(candidate=dict(candidate), confirmed=dict(confirmed), gain=gain, confirm=ok)


def gpu_budget_spent(gpu_hours):
    return gpu_hours >= MAX_EVAL_GPU_HOURS


def budget_stop(completed_iterations, gpu_hours):
    """The reason to stop before a new iteration, or None."""
    if completed_iterations >= MAX_ITERATIONS:
        return "iterations"
    if gpu_budget_spent(gpu_hours):
        return "gpu_hours"
    return None


def final_harness(confirmed, default):
    """The last confirmed harness; the default if no variant passed a gate."""
    return confirmed or default


def preregistered():
    """The pre-registered constants, for the archive and the analysis output."""
    names = ("N_TARGETS", "STAGE1_TASKS", "STAGE1_DROP_MARGIN", "SEARCH_TASKS", "STAGE2_ACCEPT_MARGIN",
             "STAGE2_MAX_TARGET_LOSS", "GATE_EVERY", "GATE_TASKS", "GATE_CONFIRM_MARGIN", "MAX_ITERATIONS",
             "MAX_EVAL_GPU_HOURS", "TEST_TASKS", "FRESH_TASKS", "FRESH_CLEAN_TASKS", "POLYGLOT_EXERCISES",
             "PRIMARY_RUNS", "HELD_OUT_RUNS", "BOOTSTRAP_RESAMPLES", "BOOTSTRAP_SEED", "CI_LEVEL",
             "POLYGLOT_MIN_LOWER_POINTS")
    return {name: globals()[name] for name in names}
