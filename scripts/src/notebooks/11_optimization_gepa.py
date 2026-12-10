# %% [markdown]
# # 11 · Optimization: tuning the prompt of a small local model with GEPA
# **Local AI Lab** · CS329Z Lecture 9 · [Module 11](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m11)
#
# Objective: we optimize the prompt before the weights. In GEPA, a larger reflection model reads the small model's errors and rewrites its instructions. In the course demo, this raised Gemma 3 12B from 55% to 100% on a held-out set by changing only the instruction text.
#
# Setup: **Student**: Llama 3.2 3B (fast, less capable). **Reflection model**: Llama 3.1 8B. Both run locally. The budget is small, so the run completes in about 10–15 minutes on a T4.

# %%
# EXTRA: dspy
# MODELS: llama3.1:8b llama3.2:3b
import random, re
import dspy
from lal.data import contract, sections, labels, ids
from lal.checks import check

student = dspy.LM("openai/llama3.2:3b", api_base="http://localhost:11434/v1", api_key="local", temperature=0)
teacher = dspy.LM("openai/llama3.1:8b", api_base="http://localhost:11434/v1", api_key="local", temperature=1.0, max_tokens=2000)
dspy.configure(lm=student)

# %% [markdown]
# ## 1. Task: extracting three numbers from the renewal and liability clauses
# Each field is graded by exact match. The metric also returns **text feedback** ("expected X, got Y"), which is the signal GEPA learns from.

# %%
class RenewalTerms(dspy.Signature):
    """Extract terms from contract clauses."""
    clauses: str = dspy.InputField()
    renewal_years: int = dspy.OutputField()
    notice_days: int = dspy.OutputField()
    cap_months: int = dspy.OutputField(desc="0 if liability is unlimited")

def example(cid):
    secs = {s["title"]: s["text"] for s in sections(contract(cid))}
    text = "\n".join(f"{t}: {x}" for t, x in secs.items() if t in ("Renewal", "Limitation Of Liability"))
    t = labels()[cid]["terms"]
    return dspy.Example(clauses=text, renewal_years=t["renewal_years"], notice_days=t["notice_days"],
                        cap_months=t["liability_cap_months"] or 0).with_inputs("clauses")

data = [example(c) for c in ids()]
random.Random(0).shuffle(data)
train, val, test = data[:7], data[7:11], data[11:]      # GEPA learns on train, picks candidates on val; test stays hidden
print(len(train), "train /", len(val), "validation /", len(test), "held-out test")

def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    wrong = [f"{f}: expected {getattr(gold, f)}, got {getattr(pred, f, None)}"
             for f in ("renewal_years", "notice_days", "cap_months") if getattr(pred, f, None) != getattr(gold, f)]
    return dspy.Prediction(score=1.0 - len(wrong) / 3, feedback="All correct." if not wrong else "Wrong -> " + "; ".join(wrong))

def evaluate(program, ds):
    scores = []
    for ex in ds:
        try: scores.append(metric(ex, program(clauses=ex.clauses)).score)
        except Exception: scores.append(0.0)
    return sum(scores) / len(scores)

# %% [markdown]
# ## 2. Baseline: the student with an unoptimized prompt
# Procedure: evaluate the unoptimized program on the held-out test set. This score is the reference for the GEPA comparison below.

# %%
program = dspy.Predict(RenewalTerms)
before = evaluate(program, test)
print(f"baseline on held-out test: {before:.0%}")

# %% [markdown]
# ## 3. GEPA: instruction rewriting by the reflection model
# `max_metric_calls` sets the budget. Larger budgets usually yield higher scores. A budget of 60 keeps this demo short. GEPA's output is then scored on the same held-out test set as the baseline.

# %%
gepa = dspy.GEPA(metric=metric, max_metric_calls=60, reflection_lm=teacher, track_stats=True)
optimized = gepa.compile(program, trainset=train, valset=val)
after = evaluate(optimized, test)
print(f"held-out test: {before:.0%} -> {after:.0%}")

# %% [markdown]
# ## 4. Inspection: only the instructions change
# Relative to the baseline, the optimized program differs only in its instruction text. This cell prints that text and saves the program to `renewal_terms_gepa.json` for versioning.

# %%
for name, pred in optimized.named_predictors():
    print(f"--- {name} instructions ---\n{pred.signature.instructions}")
optimized.save("renewal_terms_gepa.json")    # freeze and version the winning prompt

# %% [markdown]
# ## 5. Next steps: the optimization ladder (from the lecture)
# 1. **Prompt optimization** (this notebook): low cost, and indicates whether training is needed at all.
# 2. **Fine-tuning (SFT)** on a teacher's outputs that pass the checker.
# 3. **On-policy distillation:** the student writes, the teacher scores every token. Requires an open-weight teacher.
# 4. **RL (GRPO)** only where answers can be checked automatically.
# 5. **Prompt re-tuning** on the new model.
#
# The core of GRPO in four lines: sample a group of answers to the same prompt, then increase the probability of those that score above the group average.

# %%
import numpy as np
rewards = np.array([1.0, 0.67, 0.67, 0.33, 1.0, 0.0])        # 6 answers to one contract, scored by our metric
advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
print(advantages.round(2), "<- raise the probability of the positive ones")

# %%
check("GEPA ran and produced a program", optimized is not None)
check("held-out score stayed within 5 points or improved (small test set, so some noise is normal)", after >= before - 0.05)

# %% [markdown]
# ## Exercises
# 1. Raise `max_metric_calls` to 150 and report whether the held-out score continues to rise.
# 2. Replace the specific feedback with vague feedback ("wrong"), rerun GEPA and compare the held-out scores.
#
# **Next module:** 12 · Data and flywheels

# %% [markdown]
# ## Reference solutions
# Both runs below are long and are disabled by default. Set the corresponding flag to True to run one.

# %%
# Solution 1: a bigger GEPA budget (about 30-40 minutes on a T4)
RUN_BIG_BUDGET = False
if RUN_BIG_BUDGET:
    big = dspy.GEPA(metric=metric, max_metric_calls=150, reflection_lm=teacher).compile(program, trainset=train, valset=val)
    print(f"held-out: baseline {before:.0%} | 60 calls {after:.0%} | 150 calls {evaluate(big, test):.0%}")
# Typically the score keeps rising for a while and then flattens. Stop when the held-out score stops moving.

# %%
# Solution 2: vague feedback. GEPA gets only a score and the word "wrong".
RUN_VAGUE = False
def vague_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    s = metric(gold, pred).score
    return dspy.Prediction(score=s, feedback="Correct." if s == 1 else "Wrong.")
if RUN_VAGUE:
    vague = dspy.GEPA(metric=vague_metric, max_metric_calls=60, reflection_lm=teacher).compile(program, trainset=train, valset=val)
    print(f"held-out: specific feedback {after:.0%} vs vague feedback {evaluate(vague, test):.0%}")
# With specific feedback ("notice_days: expected 15, got 30") the reflection model can see WHAT to fix.
# With "Wrong." it can only guess, so gains are usually smaller.
