# Source: harness_benchmark/legal_score.py, S3 cluster bootstrap.
import random


def bootstrap(diffs, seed=174, draws=3000):
    """diffs: {source: {contract: [per-question differences]}} -> 95% interval of the mean difference."""
    rng = random.Random(seed)
    strata = [[(sum(v), len(v)) for v in groups.values()] for groups in diffs.values() if groups]
    out = []
    for _ in range(draws):
        means = []
        for blocks in strata:
            sample = rng.choices(blocks, k=len(blocks))
            means.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
        out.append(sum(means) / len(means))
    out.sort()
    return [out[int(0.025 * draws)], out[int(0.975 * draws) - 1]]
