# %% [markdown]
# # 12 · Data flywheels: synthetic cases, traces and corrections
# **Local AI Lab** · CS329Z Lecture 11 · [Module 12](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m12)
#
# Objective: treat every run, every correction and every failure as data. This notebook implements two techniques from the course:
# 1. **Synthetic cases with known answers** (SWE-smith): a known fault is injected programmatically into a clean document, so the grader knows the answer by construction.
# 2. **The data flywheel:** every run is logged, and each correction becomes a regression test immediately and training data later.

# %%
import json, random, re, time
from pathlib import Path
# lal.llm = the OpenAI client pointed at the local Ollama server, http://localhost:11434/v1 (see notebook 00)
from lal.llm import client
from lal.data import contract, labels, playbook
from lal.checks import check

# %% [markdown]
# ## 1. Inject faults into a clean contract
# Each case receives one or two faults sampled from the fault table. An assertion confirms that every fault altered the text, so each label is correct by construction.

# %%
FAULTS = {
    "liability_cap":      lambda t: re.sub(r"IN THE 12 MONTHS", "IN THE FORTY-EIGHT (48) MONTHS", t),
    "governing_law":      lambda t: re.sub(r"State of (California|Delaware)", "State of Nevada", t),
    "auto_renewal":       lambda t: t.replace("successive one (1) year", "successive four (4) year"),
    "termination_notice": lambda t: re.sub(r"at least [\w\s()]+? days'", "at least seven (7) days'", t),
}

def make_case(clean_id, rng):
    text = contract(clean_id)
    picked = rng.sample(list(FAULTS), rng.choice([1, 2]))
    for f in picked:
        new = FAULTS[f](text)
        assert new != text, f"fault {f} did not apply"
        text = new
    return {"text": text, "issues": sorted(picked), "source": clean_id}

rng = random.Random(7)
clean = [c for c, l in labels().items() if not l["issues"]]
synthetic = [make_case(rng.choice(clean), rng) for _ in range(30)]
print(len(synthetic), "new labeled cases from", len(clean), "clean contracts")
print(synthetic[0]["issues"], "\n", [l for l in synthetic[0]["text"].splitlines() if "Nevada" in l or "(4) year" in l or "(48)" in l or "(7) days" in l])

# %% [markdown]
# ## 2. Log every run as a trace
# Trace: the full record of one call (input hash, prompt, model, output, time). Traces are the audit trail and the future training data. The cell reviews the first synthetic cases and prints each planted label next to the model's prediction.

# %%
TRACES = Path("traces.jsonl"); TRACES.unlink(missing_ok=True)
import hashlib
def traced_call(task, prompt, **kw):
    t0 = time.time()
    r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, **kw)
    out = r.choices[0].message.content
    rec = {"task": task, "model": MODEL, "input_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
           "prompt": prompt, "output": out, "secs": round(time.time() - t0, 2), "tokens": r.usage.total_tokens}
    with open(TRACES, "a") as f: f.write(json.dumps(rec) + "\n")
    return out

PB = playbook()
def review(text):
    """Structured answer (a list of rule names), and the call is still traced."""
    from lal.llm import structured
    from pydantic import BaseModel
    class Review(BaseModel):
        broken_rules: list[str]
    prompt = (f"Rules (name: rule): {json.dumps(PB['rules'])}\n\nContract:\n{text}\n\n"
              "List the names of the rules this contract breaks. Empty list if none.")
    t0 = time.time()
    r = structured(prompt, Review)
    with open(TRACES, "a") as f:
        f.write(json.dumps({"task": "review", "model": MODEL, "input_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
                            "prompt": prompt, "output": r.model_dump(), "secs": round(time.time() - t0, 2)}) + "\n")
    return sorted(x for x in set(r.broken_rules) if x in PB["rules"])

results = [(c["issues"], review(c["text"])) for c in synthetic[:6]]
for gold, pred in results: print("truth", gold, "| model", pred)
print(sum(1 for _ in open(TRACES)), "traces logged")

# %% [markdown]
# ## 3. Corrections become tests immediately
# When a reviewer corrects a miss, we store the input, the incorrect output, the correct output and the reason. The record enters a regression set immediately and a training set later, never the held-out eval. Here, each mismatch between prediction and planted label is treated as a reviewer correction.

# %%
REGRESSION = Path("regression.jsonl"); REGRESSION.unlink(missing_ok=True)
misses = [(c, pred) for c, (gold, pred) in zip(synthetic[:6], results) if pred != gold]
for case, pred in misses:
    rec = {"text": case["text"], "model_said": pred, "correct": case["issues"], "reason": "planted fault missed or false flag"}
    with open(REGRESSION, "a") as f: f.write(json.dumps(rec) + "\n")
print(len(misses), "misses saved as regression tests")

# %% [markdown]
# ## 4. Build a fine-tuning set by rejection sampling
# Rejection sampling: retain only outputs that pass the checker (an exact match with the planted issues). The resulting JSONL file uses the standard chat format that TRL or Unsloth fine-tune on.

# %%
sft = []
for c in synthetic[6:16]:
    for _ in range(2):                                          # up to 2 tries per case
        pred = review(c["text"])
        if pred == c["issues"]:                                 # the checker: matches the known answer
            sft.append({"messages": [{"role": "user", "content": f"Review against the playbook:\n{c['text']}"},
                                     {"role": "assistant", "content": ", ".join(pred) or "none"}]})
            break
Path("sft_train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sft))
print(f"kept {len(sft)} of 10 cases for fine-tuning (only checker-approved outputs)")

# %%
check("30 synthetic cases built with known labels", len(synthetic) == 30)
check("at least 6 traces were logged", sum(1 for _ in open(TRACES)) >= 6)

# %% [markdown]
# ## Exercises
# 1. Add a new fault type (for example, cure period shorter than 10 days) and a playbook rule for it.
# 2. Mix 50% synthetic and 50% real cases into one eval, and explain why the course warns against synthetic-only data.
#
# **Next module:** 13 · Safety

# %% [markdown]
# ## Reference solutions

# %%
# Solution 1: a new fault type (short cure period) plus a playbook rule for it
FAULTS["cure_period"] = lambda t: re.sub(r"uncured \w+(?: \(\d+\))? days", "uncured five (5) days", t)
PB["rules"]["cure_period"] = "The cure period for material breach must be at least 10 days."
assert FAULTS["cure_period"](contract("msa_01")) != contract("msa_01")
cure_cases = [{"text": FAULTS["cure_period"](contract(c)), "issues": ["cure_period"]} for c in clean[:4]]
for c in cure_cases:
    print("truth", c["issues"], "| model", review(c["text"]))

# %%
# Solution 2: one eval that mixes real and synthetic cases, scored per group
real = [{"text": contract(c), "issues": sorted(i["rule"] for i in labels()[c]["issues"])} for c in list(labels())[::3][:6]]
mixed = [("real", c) for c in real] + [("synthetic", c) for c in synthetic[16:22]]
score_by = {"real": [], "synthetic": []}
for group, c in mixed:
    score_by[group].append(review(c["text"]) == c["issues"])
for g, xs in score_by.items():
    print(f"{g:9} exact {sum(xs)}/{len(xs)}")
# If a model only ever sees cases built from your own templates, it can look great on them and still fail on
# real documents. Keep real cases in every eval and in training data.
