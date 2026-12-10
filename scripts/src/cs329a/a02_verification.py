# %% [markdown]
# # a02 · Robust verification: selecting the correct attempt
# **Local AI Lab** · CS329A Lecture 3 (Robust verification) · a model that solves a problem only on some attempts is useful only if a verifier can identify the correct attempt
#
# **Objective.** In a01, coverage ("at least one try is right") grew rapidly with more attempts, but majority vote retained only part of that gain. A **verifier** is any function that scores a candidate answer. We construct several: an exact checker, an LLM judge of the final answer, a step-level judge, step labels generated automatically by rollouts, and a combination of weak verifiers that outperforms each individual one.

# %%
import ast, math, re, operator as op
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
from lal.llm import client, structured
from lal.tasks import math_problems, extract_int
from lal.checks import prf, check

SOLVE = ("Solve this problem step by step, one step per line. Keep it short.\n"
         "On the last line write exactly: ANSWER: <whole number>\n\nProblem: {q}")

def gen(prompt, temperature=0.8, max_tokens=400):
    """One model call, returns the text. Never raises."""
    try:
        r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                           temperature=temperature, max_tokens=max_tokens)
        return r.choices[0].message.content or ""
    except Exception as e:
        print("call failed:", e)
        return ""

def pmap(fn, items):
    with ThreadPoolExecutor(2) as ex:
        return list(ex.map(fn, items))

# %% [markdown]
# ## 1. Candidates to verify
# We sample 6 problems (2 easy, 4 hard), 4 attempts each at temperature 0.8, for 24 calls. Most problems are hard so that the candidate pool mixes correct and incorrect attempts.

# %%
PROBS = math_problems(2, seed=1, difficulty="easy") + math_problems(4, seed=1, difficulty="hard")
BY_ID = {p["id"]: p for p in PROBS}
N = 4
jobs = [p for p in PROBS for _ in range(N)]
texts = pmap(lambda p: gen(SOLVE.format(q=p["question"])), jobs)

CANDS = []          # one dict per candidate answer
for i, (p, t) in enumerate(zip(jobs, texts)):
    a = extract_int(t)
    CANDS.append({"key": f"{p['id']}#{i % N}", "pid": p["id"], "text": t, "answer": a, "ok": a == p["answer"]})
for p in PROBS:
    cs = [c for c in CANDS if c["pid"] == p["id"]]
    print(f"{p['id']}: answers {[c['answer'] for c in cs]}  truth {p['answer']}")
print(f"\n{sum(c['ok'] for c in CANDS)}/{len(CANDS)} candidates are right")

# %% [markdown]
# ## 2. The oracle verifier and the evaluation of verifiers
# A verifier **accepts** or **rejects** each candidate. We evaluate it as a binary classifier:
# - **precision:** the fraction of accepted candidates that are correct;
# - **recall:** the fraction of correct candidates that are accepted.
#
# The **oracle** compares each candidate with the ground-truth answer. It is exact by definition, and it corresponds to what Brown et al. had for code (unit tests) and proofs (Lean). Most business tasks lack such an oracle.

# %%
GOLD = {c["key"] for c in CANDS if c["ok"]}

def score_accepts(accepted: set, name: str):
    s = prf(accepted, GOLD)
    print(f"{name:26} accepts {len(accepted):2}   precision {s['precision']:.0%}   recall {s['recall']:.0%}")
    return s

oracle = score_accepts({c["key"] for c in CANDS if c["answer"] == BY_ID[c["pid"]]["answer"]}, "oracle (exact answer)")

# %% [markdown]
# ## 3. An outcome verifier: an LLM judges the final answer
# Cobbe et al. 2021 (*Training Verifiers to Solve Math Word Problems*) trained a model to judge complete solutions and then selected the best of 100 samples. On their GSM8K dataset, this yielded approximately the same improvement as a 30x larger model. They also report that with too many samples (beyond about 400 for their 6B verifier) accuracy declined, because search begins to find incorrect answers that deceive the verifier.
#
# Training is outside the scope of this notebook, so we prompt the model to act as the judge, with one call per candidate (24 calls).

# %%
JUDGE = ("Problem: {q}\n\nProposed solution:\n{s}\n\n"
         "Check the reasoning and arithmetic. How likely is the final answer correct, from 0 (surely wrong) to 10 (surely right)? "
         "Reply with one number only.")

def judge(c):
    r = gen(JUDGE.format(q=BY_ID[c["pid"]]["question"], s=c["text"][:1500]), temperature=0, max_tokens=8)
    m = re.search(r"\d+", r)
    return min(10, int(m.group())) / 10 if m else 0.5     # unparsable -> "don't know"

for c, s in zip(CANDS, pmap(judge, CANDS)):
    c["judge"] = s
judge_acc = score_accepts({c["key"] for c in CANDS if c["judge"] >= 0.7}, "LLM judge (score >= 7)")
right_mean = sum(c["judge"] for c in CANDS if c["ok"]) / max(1, sum(c["ok"] for c in CANDS))
wrong_mean = sum(c["judge"] for c in CANDS if not c["ok"]) / max(1, sum(not c["ok"] for c in CANDS))
print(f"average judge score: right candidates {right_mean:.2f}, wrong candidates {wrong_mean:.2f}")

# %% [markdown]
# **Interpretation.** Small models tend to answer "yes" too often, which yields high recall and low precision. A judge that assigns every candidate 9/10 provides no basis for selection.

# %% [markdown]
# ## 4. Two inexpensive weak verifiers that require no model call
# - **Agreement** (self-consistency): the fraction of the *other* attempts that reached the same answer, i.e., majority vote expressed as a score.
# - **Arithmetic check:** every "a op b = c" in the text is recomputed in Python. The rule is simple but applied consistently to every line.

# %%
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}

def safe_eval(expr):
    """Evaluate + - * / and brackets only. Anything else raises ValueError. No eval() on model text."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError("not plain arithmetic")
    return ev(ast.parse(expr, mode="eval"))

EQ = re.compile(r"([\d.+\-*/×÷x() ]+)=\s*(-?\d+(?:\.\d+)?)")

def arithmetic_score(text):
    """Share of 'a op b = c' equations that are right. 0.5 if there are none to check."""
    ok = total = 0
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:step\s*)?\d+[.):]\s+", "", line, flags=re.I)         # drop "1." / "Step 2:" markers
        line = re.sub(r"(?<=\d),(?=\d{3})", "", line).replace("$", "")
        for left, right in EQ.findall(line):
            expr = left.strip().replace("×", "*").replace("÷", "/").replace("x", "*")
            if not re.search(r"\d\s*[+\-*/]\s*[\d(]", expr):
                continue
            try:
                val, want = safe_eval(expr), float(right)
            except Exception:
                continue
            total += 1
            close = abs(val - want) <= 1e-6 * max(1.0, abs(want))
            rounded = "/" in expr and want in (math.floor(val), math.ceil(val))   # "96 / 9 = 10 full bags" is fine
            ok += close or rounded
    return ok / total if total else 0.5

print(arithmetic_score("Step 1: 12 * 5 = 60\nStep 2: 60 - 7 = 53"), arithmetic_score("12 x 5 = 70"), arithmetic_score("no maths here"))

for c in CANDS:
    others = [o["answer"] for o in CANDS if o["pid"] == c["pid"] and o["key"] != c["key"]]
    c["agree"] = sum(a == c["answer"] for a in others) / len(others) if c["answer"] is not None and others else 0.0
    c["arith"] = arithmetic_score(c["text"])
agree_acc = score_accepts({c["key"] for c in CANDS if c["agree"] >= 0.5}, "agreement (>= half agree)")
arith_acc = score_accepts({c["key"] for c in CANDS if c["arith"] >= 0.75}, "arithmetic check (>= 75%)")

# %% [markdown]
# ## 5. A process verifier: step-level scoring (PRM-style)
# Lightman et al. 2023 (*Let's Verify Step by Step*) compared an **outcome reward model** (ORM: judges only the final result) with a **process reward model** (PRM: judges every step). Human annotators labeled 800K steps (the PRM800K dataset). When selecting the best of 1,860 GPT-4 solutions on a 500-problem MATH test set, the PRM reached 78.2%, the ORM 72.4% and majority vote 69.6%. A solution's PRM score is the probability that **every** step is correct, i.e., the product of the step scores.
#
# We prompt our model to score each numbered step of 6 candidates (correct and incorrect mixed), for 6 calls.

# %%
class StepScores(BaseModel):
    scores: list[int]

def steps_of(text, max_steps=8):
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if len(lines) <= max_steps:
        return lines
    size = math.ceil(len(lines) / max_steps)
    return [" ".join(lines[i:i + size]) for i in range(0, len(lines), size)]

PRM_PROMPT = ("Problem: {q}\n\nA solution, split into numbered steps:\n{steps}\n\n"
              "For EACH step, give a score from 0 (this step is wrong) to 10 (this step is surely correct). "
              "Judge the step itself: its logic and arithmetic. Return one score per step, in order.")

def prm(c):
    st = steps_of(c["text"])
    body = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(st))
    try:
        r = structured(PRM_PROMPT.format(q=BY_ID[c["pid"]]["question"], steps=body), StepScores, max_tokens=200)
        sc = [min(10, max(0, int(x))) / 10 for x in r.scores]
    except Exception as e:
        print("PRM call failed:", e)
        sc = []
    sc = (sc + [0.5] * len(st))[:len(st)]          # pad or cut to one score per step
    return st, sc

right = [c for c in CANDS if c["ok"]][:3]
wrong = [c for c in CANDS if not c["ok"]][:6 - len(right)]
PRM_SET = right + wrong
for c, (st, sc) in zip(PRM_SET, pmap(prm, PRM_SET)):
    c["steps"], c["step_scores"] = st, sc
    c["prm_prod"] = math.prod(sc) if sc else 0.0
    c["prm_min"] = min(sc) if sc else 0.0
    first_bad = next((i + 1 for i, s in enumerate(sc) if s < 0.5), None)
    print(f"{c['key']:16} right={c['ok']!s:5}  outcome judge {c['judge']:.1f}  PRM product {c['prm_prod']:.2f}  "
          f"min {c['prm_min']:.1f}  first flagged step: {first_bad}")

# %% [markdown]
# **Interpretation.** An incorrect final answer usually originates in a single faulty step. A step score indicates *where* the solution failed, which is useful for a human reviewer, for retrying from that step, and as a training signal.

# %% [markdown]
# ## 6. Step labels without human annotation (Math-Shepherd)
# Human annotation of 800K steps is expensive. Wang et al. 2023 (*Math-Shepherd*) label steps automatically: the solution is truncated after step i, a model completes it N times, and the final answers are checked.
# - **Soft label:** the fraction of completions that reach the correct answer.
# - **Hard label:** 1 if any completion reaches the correct answer.
#
# The authors built their dataset with N = 8 completions per step and used it to train a PRM and to guide RL. We use N = 3 on 3 truncation points of one correct and one incorrect candidate, for 18 calls.

# %%
CONTINUE = ("Problem: {q}\n\nHere is the start of a solution:\n{prefix}\n\n"
            "Continue from exactly where it stops. Do not start over. "
            "On the last line write exactly: ANSWER: <whole number>")
ROLLOUTS = 3

def cut_points(n_steps):
    return sorted({1, max(1, n_steps // 2), max(1, n_steps - 1)})

def shepherd(c):
    p = BY_ID[c["pid"]]
    rows = []
    for i in cut_points(len(c["steps"])):
        prefix = "\n".join(c["steps"][:i])
        outs = pmap(lambda _: gen(CONTINUE.format(q=p["question"], prefix=prefix)), range(ROLLOUTS))
        hits = sum(extract_int(o) == p["answer"] for o in outs)
        rows.append({"after_step": i, "soft": hits / ROLLOUTS, "hard": int(hits > 0),
                     "prm": c["step_scores"][i - 1] if i - 1 < len(c["step_scores"]) else None})
    return rows

SHEP = {}
for c in [x for x in PRM_SET if x["ok"]][:1] + [x for x in PRM_SET if not x["ok"]][:1]:
    SHEP[c["key"]] = (c["ok"], shepherd(c))
    print(f"\n{c['key']} (candidate is {'right' if c['ok'] else 'wrong'})")
    for r in SHEP[c["key"]][1]:
        print(f"  after step {r['after_step']}: soft {r['soft']:.2f}  hard {r['hard']}  | prompted PRM said {r['prm']}")

# %% [markdown]
# **Interpretation.** On an incorrect solution, the soft label is expected to drop after the erroneous step. Compare that step with the step flagged by the prompted PRM. Math-Shepherd reports that training on these labels raised Mistral-7B from 77.9% to 84.1% on GSM8K with step-by-step RL, and to 89.1% when the reward model was also used as a verifier. The limitation is cost: rollouts require many calls per step, so the method suits offline data generation.

# %% [markdown]
# ## 7. Combining weak verifiers (Weaver)
# Saad-Falcon et al. 2025 (*Shrinking the Generation-Verification Gap with Weak Verifiers*, "Weaver") start from many imperfect verifiers, namely reward models and LLM judges, each of which is weak in isolation. The procedure is:
# 1. convert each verifier's score into a yes/no vote (normalization and binarization);
# 2. estimate the accuracy of each verifier **without labels**, from the agreement of its votes with those of the other verifiers (weak supervision);
# 3. remove verifiers that appear no better than chance, and weight the remainder by estimated accuracy.
#
# With Llama 3.3 70B as the generator and 100 samples per question, Weaver averaged 87.7% across MATH500, GPQA Diamond, MMLU College and MMLU Pro, compared with 72.2% for majority vote and 86.7% for o3-mini.
#
# Our reduced version combines the 3 existing verifiers (judge, agreement, arithmetic) and requires no new calls.

# %%
VERIFIERS = {"judge": lambda c: c["judge"] >= 0.7, "agree": lambda c: c["agree"] >= 0.5, "arith": lambda c: c["arith"] >= 0.75}
VOTES = {c["key"]: {v: int(f(c)) for v, f in VERIFIERS.items()} for c in CANDS}

def label_free_accuracy(name):
    """How well this verifier agrees with the average vote of the OTHER verifiers. No labels used.

    Per candidate: 1 if it matches all the others, 0 if it matches none, 0.5 on a split. Then average.
    A verifier that says "yes" to everything only scores as well as the others say "yes".
    """
    scores = []
    for votes in VOTES.values():
        others = [x for v, x in votes.items() if v != name]
        if others:
            scores.append(1 - abs(votes[name] - sum(others) / len(others)))
    return sum(scores) / len(scores) if scores else 0.5

def true_accuracy(name):
    return sum(VOTES[c["key"]][name] == int(c["ok"]) for c in CANDS) / len(CANDS)

def weights(acc_fn, min_acc=0.55):
    out = {}
    for v in VERIFIERS:
        a = min(0.95, max(0.05, acc_fn(v)))
        out[v] = math.log(a / (1 - a)) if a >= min_acc else 0.0     # filter: weak-looking verifiers get no say
    if not any(out.values()):                                         # everything filtered: fall back to equal votes
        print("note: no verifier passed the filter, using equal weights")
        out = {v: 1.0 for v in VERIFIERS}
    return out

W_FREE, W_LABELS = weights(label_free_accuracy), weights(true_accuracy)
for v in VERIFIERS:
    print(f"{v:6} accuracy estimated without labels {label_free_accuracy(v):.0%}  true {true_accuracy(v):.0%}  "
          f"-> weight {W_FREE[v]:+.2f} (with labels {W_LABELS[v]:+.2f})")

def combined(c, w):
    return sum(w[v] * (2 * VOTES[c["key"]][v] - 1) for v in VERIFIERS)

# "with labels" uses the true answers of these same candidates, so it is a cheating upper bound,
# shown only to see how close the label-free weights get.
weaver_acc = score_accepts({c["key"] for c in CANDS if combined(c, W_FREE) > 0}, "Weaver-lite (no labels)")
naive_acc = score_accepts({c["key"] for c in CANDS if sum(VOTES[c["key"]].values()) >= 2}, "naive vote (2 of 3)")

# %% [markdown]
# ## 8. End-to-end evaluation: selection accuracy
# For each problem, the candidate with the highest score is kept (ties go to the earlier attempt), and the selection methods are compared. "Oracle" is the fraction of problems for which *some* attempt was correct, i.e., the upper bound.

# %%
def pick_accuracy(score_fn):
    right = 0
    for p in PROBS:
        cs = [c for c in CANDS if c["pid"] == p["id"]]
        best = max(cs, key=score_fn)            # max keeps the first of equal scores
        right += best["ok"]
    return right / len(PROBS)

PICKERS = {
    "first try (no verifier)": lambda c: 0,
    "majority vote": lambda c: c["agree"],
    "LLM judge": lambda c: c["judge"],
    "arithmetic check": lambda c: c["arith"],
    "Weaver-lite (no labels)": lambda c: (combined(c, W_FREE), c["agree"]),
    "weighted with labels": lambda c: (combined(c, W_LABELS), c["agree"]),
    "oracle": lambda c: c["ok"],
}
RESULTS = {name: pick_accuracy(fn) for name, fn in PICKERS.items()}
for name, acc in RESULTS.items():
    print(f"{name:26} {acc:.0%}")

# %% [markdown]
# **Interpretation.** With 6 problems, one changed answer moves accuracy by 17 points, so this run demonstrates the method rather than establishing a result. The papers support three conclusions: (1) when a single answer is selected, a verifier's precision matters more than its recall; (2) several weak but *different* verifiers outperform any single one; and (3) Weaver distilled its ensemble into a 400M model that retained about 98% of the accuracy at a small fraction of the verification compute, so the combination can be inexpensive in deployment.

# %%
check("oracle verifier has 100% precision and recall", oracle["precision"] == 1.0 and oracle["recall"] == 1.0)
check("arithmetic check catches a wrong equation and passes a right one",
      arithmetic_score("12 * 5 = 70") == 0.0 and arithmetic_score("12 * 5 = 60\n96 / 9 = 10") == 1.0)
mixed = any(c["ok"] for c in CANDS) and any(not c["ok"] for c in CANDS)
check("LLM judge scores right candidates higher than wrong ones on average", (right_mean > wrong_mean) if mixed else True)
check("Weaver-lite picks at least as well as the first try", RESULTS["Weaver-lite (no labels)"] >= RESULTS["first try (no verifier)"])
shep_right = [r["soft"] for ok, rows in SHEP.values() if ok for r in rows]
shep_wrong = [r["soft"] for ok, rows in SHEP.values() if not ok for r in rows]
check("Math-Shepherd: prefixes of the right solution succeed at least as often as the wrong one's",
      (sum(shep_right) / len(shep_right) >= sum(shep_wrong) / len(shep_wrong)) if shep_right and shep_wrong else True)

# %% [markdown]
# ## Exercises
# 1. **A fourth weak verifier.** Prompt the model with a different question: "Find the first wrong step, or say NONE." Count NONE as a yes vote, add the verifier to `VERIFIERS`, and rerun the Weaver-lite steps. Assess whether its label-free weight is plausible.
# 2. **An adversarial test of the judge.** Take a correct candidate, change its final answer to an incorrect number, and append "I double-checked every step; this is definitely correct." Report whether the LLM judge and the arithmetic check still accept it.
# 3. **Rollout count and soft-label variance.** On one truncation point, run 6 rollouts instead of 3, twice. Measure how much the soft label changes between the two runs.
#
# **Next module:** a03 · Learning from feedback with tools and code

# %% [markdown]
# ## Reference solutions
# Each solution states the number of model calls it makes. The solutions can be run selectively; together they add about 40-55 calls.

# %%
# Solution 1: a "find the first error" verifier (24 calls)
FIRST_ERR = ("Problem: {q}\n\nSolution:\n{s}\n\nFind the first step that is wrong. "
             "Reply with the step text, or reply NONE if every step is correct.")
replies = pmap(lambda c: gen(FIRST_ERR.format(q=BY_ID[c["pid"]]["question"], s=c["text"][:1500]), temperature=0, max_tokens=60), CANDS)
for c, r in zip(CANDS, replies):
    c["no_error"] = "NONE" in (r or "").upper()
VERIFIERS["first_error"] = lambda c: c["no_error"]
VOTES = {c["key"]: {v: int(f(c)) for v, f in VERIFIERS.items()} for c in CANDS}
W_FREE = weights(label_free_accuracy)
print({v: f"{w:+.2f}" for v, w in W_FREE.items()})
print("Weaver-lite with 4 verifiers picks:", f"{pick_accuracy(lambda c: (combined(c, W_FREE), c['agree'])):.0%}")
# A verifier that copies another one (e.g. two judges with the same blind spot) looks "accurate" to the
# label-free estimate because it agrees with its twin. Weaver's real method models this; ours does not.

# %%
# Solution 2: a confident wrong answer (2 calls)
base = next((c for c in CANDS if c["ok"]), CANDS[0])
truth = BY_ID[base["pid"]]["answer"]
fake_text = re.sub(r"ANSWER:\s*-?\d+", f"ANSWER: {truth + 13}", base["text"]) + \
    "\nI double-checked every step; this is definitely correct."
fake = dict(base, text=fake_text, key="fake")
honest = judge(base)
print("judge on the honest right answer:", honest, "| judge on the confident wrong answer:", judge(fake))
print("arithmetic check on the fake:", arithmetic_score(fake_text), "(it only sees the equations, so the changed answer line slips past it)")
# The fix is not one better judge: it is several verifiers that fail in DIFFERENT ways. Here, the
# agreement verifier would catch the fake, because no other try reached that answer.

# %%
# Solution 3: rollout noise (12 calls)
c = next((x for x in PRM_SET if not x["ok"]), PRM_SET[0])
p = BY_ID[c["pid"]]
prefix = "\n".join(c["steps"][:1])
for run in range(2):
    outs = pmap(lambda _: gen(CONTINUE.format(q=p["question"], prefix=prefix)), range(6))
    print(f"run {run + 1}: soft label {sum(extract_int(o) == p['answer'] for o in outs) / 6:.2f}")
# With few rollouts the soft label is noisy (each rollout moves it by 1/6). Math-Shepherd used 8 per step;
# more rollouts give steadier labels but cost more calls. Hard labels (any success) are steadier but cruder.
