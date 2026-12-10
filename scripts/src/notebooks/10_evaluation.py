# %% [markdown]
# # 10 · Evaluation: constructing the test set before the agent
# **Local AI Lab** · CS329Z Lecture 10 (Terminal-Bench) and the evaluation readings · [Module 10](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m10)
#
# Objective: construct a code-based scorer, validate it with fake agents whose correct scores are known, and measure the consistency of a contract reviewer over repeated runs. An evaluation determines whether a change helped, whether an inexpensive local model is adequate, and what can be reported to a customer. Each task has four components: **request, environment, stopping rule, scorer**. We grade with code wherever possible, test the evaluation itself, and measure consistency with pass^k.

# %%
import json, time, re
from pydantic import BaseModel
# lal.llm = the OpenAI client pointed at the local Ollama server, http://localhost:11434/v1 (see notebook 00)
from lal.llm import structured, ask
from lal.data import contract, labels, playbook, ids
from lal.checks import prf, pass_at_k, pass_hat_k, bootstrap_ci, check

PB = playbook()
RULES = list(PB["rules"])

# %% [markdown]
# ## 1. The system under test
# The system under test is a single-call reviewer that returns the list of playbook rules a contract breaks.

# %%
class Review(BaseModel):
    broken_rules: list[str]

def reviewer(cid, temperature=0.0):
    r = structured(f"Playbook rules (name: rule):\n{json.dumps(PB['rules'], indent=1)}\n\nContract:\n{contract(cid)}\n\n"
                   "List the names of the rules this contract breaks. Empty list if none.", Review, temperature=temperature)
    return {x for x in r.broken_rules if x in RULES}

print(reviewer("msa_15"), "| truth:", {i["rule"] for i in labels()["msa_15"]["issues"]})

# %% [markdown]
# ## 2. The scorer: code-based precision and recall
# Recall alone rewards flagging every rule, and precision alone rewards flagging none. The scorer therefore reports both, together with exact match against the labels. Clean contracts in the set penalize false flags.

# %%
def score(pred, cid):
    gold = {i["rule"] for i in labels()[cid]["issues"]}
    s = prf(pred, gold)
    s["exact"] = pred == gold
    return s

# %% [markdown]
# ## 3. Validating the evaluation before use
# Procedure: score three fake agents whose expected scores are known in advance. A grader that violates any of these expectations is faulty.
# - **Oracle:** the true answers must score 100%.
# - **Do nothing:** returns an empty set and must score low on recall.
# - **Flag everything:** returns every rule and must score low on precision.

# %%
def run_eval(system, cids):
    rows = [score(system(c), c) for c in cids]
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "exact": sum(r["exact"] for r in rows) / len(rows)}

ALL = ids()
oracle = lambda c: {i["rule"] for i in labels()[c]["issues"]}
nothing = lambda c: set()
everything = lambda c: set(RULES)
for name, fn in [("oracle", oracle), ("do nothing", nothing), ("flag everything", everything)]:
    print(f"{name:16}", {k: f"{v:.0%}" for k, v in run_eval(fn, ALL).items()})

# %% [markdown]
# ## 4. Evaluating the reviewer: 3 runs per contract
# Procedure: run the reviewer several times on the same documents at the temperature intended for production. Report the average **and** pass^3 (correct on all 3 runs), each with a bootstrap confidence interval over documents.

# %%
N_RUNS, TEMP = 3, 0.3
SAMPLE = ALL[::2]          # 10 contracts to keep it quick; use ALL for the full set
t0 = time.time()
preds = {c: [reviewer(c, TEMP) for _ in range(N_RUNS)] for c in SAMPLE}
runs = {c: [score(p, c)["exact"] for p in ps] for c, ps in preds.items()}
print(f"{len(SAMPLE)} contracts x {N_RUNS} runs in {time.time()-t0:.0f}s")

per_doc_avg = [sum(r) / N_RUNS for r in runs.values()]
per_doc_hat = [pass_hat_k(N_RUNS, sum(r), N_RUNS) for r in runs.values()]
per_doc_at = [pass_at_k(N_RUNS, sum(r), N_RUNS) for r in runs.values()]
for name, xs in [("average exact", per_doc_avg), (f"pass@{N_RUNS}", per_doc_at), (f"pass^{N_RUNS}", per_doc_hat)]:
    lo, hi = bootstrap_ci(xs)
    print(f"{name:14} {sum(xs)/len(xs):.0%}  (95% CI {lo:.0%}-{hi:.0%})")
print("\nper contract:", {c: r for c, r in runs.items()})

# %% [markdown]
# **Interpretation:** pass@3 is "a person could pick a good one out of three". pass^3 is "it's right every time", the relevant measure for repeated legal work. The gap between them measures inconsistency.

# %% [markdown]
# ## 5. An LLM judge with bias controls
# A judge is used only for open-ended outputs (e.g., redline quality). It receives an expert reference answer, each comparison is run in both orders, and a verdict that changes with the order counts as a tie.

# %%
JUDGE = """Two rewrites of a liability clause. The firm's rule: cap must not exceed 12 months of fees.
Reference (expert): {ref}
A: {a}
B: {b}
Which rewrite better follows the rule and keeps the meaning? Longer is not better. Answer A, B, or TIE only."""

def pairwise(ref, x, y):
    f = re.sub(r"[^A-Z]", "", ask(JUDGE.format(ref=ref, a=x, b=y)).upper())[:1]
    s = re.sub(r"[^A-Z]", "", ask(JUDGE.format(ref=ref, a=y, b=x)).upper())[:1]
    if f == "A" and s == "B": return "x wins"
    if f == "B" and s == "A": return "y wins"
    if f == s and f in ("A", "B"):
        return "tie: the judge picked the same POSITION both times (position bias), so we can't trust either verdict"
    return "tie"

ref = "Each party's total liability shall not exceed the fees paid in the twelve (12) months preceding the claim."
good = "Total liability of each party is capped at fees paid during the 12 months before the claim."
bad = "Total liability of each party is capped at fees paid during the 24 months before the claim, which is a commercially reasonable and widely accepted market standard."
print(pairwise(ref, good, bad))

# %%
check("oracle scores 100% exact", run_eval(oracle, ALL)["exact"] == 1.0)
check("flag-everything has low precision (< 50%)", run_eval(everything, ALL)["precision"] < 0.5)
rec = run_eval(lambda c: preds[c][0], SAMPLE)["recall"]
check("reviewer beats do-nothing on recall", rec > run_eval(nothing, SAMPLE)["recall"])

# %% [markdown]
# ## Exercises
# 1. Write a "cheat" reviewer that games the scorer (for example, one that always flags the two most common rules) and test whether the evaluation detects it.
# 2. Run all 20 contracts with 5 runs and compare pass^5 between temperature 0 and 0.7.
#
# **Next module:** 11 · Optimization with GEPA

# %% [markdown]
# ## Reference solutions

# %%
# Solution 1: a "cheat" reviewer that always flags the two most common rules
from collections import Counter
common = [r for r, _ in Counter(i["rule"] for l in labels().values() for i in l["issues"]).most_common(2)]
cheat = lambda c: set(common)
print("cheat flags:", common)
print("cheat     ", {k: f"{v:.0%}" for k, v in run_eval(cheat, ALL).items()})
print("oracle    ", {k: f"{v:.0%}" for k, v in run_eval(oracle, ALL).items()})
# Recall looks fine, but precision and exact-match expose it, because clean contracts are in the set.
# This is why an eval needs clean cases and precision, not just recall.

# %%
# Solution 2: pass^5 at temperature 0 vs 0.7 (5 contracts x 5 runs x 2 settings = 50 calls)
SMALL = ALL[::4]
for temp in (0.0, 0.7):
    runs5 = {c: [score(reviewer(c, temp), c)["exact"] for _ in range(5)] for c in SMALL}
    ph = [pass_hat_k(5, sum(r), 5) for r in runs5.values()]
    avg = [sum(r) / 5 for r in runs5.values()]
    print(f"temperature {temp}: average {sum(avg)/len(avg):.0%}, pass^5 {sum(ph)/len(ph):.0%}")
# Higher temperature usually hurts pass^5 much more than the average: the system becomes inconsistent.
