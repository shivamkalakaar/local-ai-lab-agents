# %% [markdown]
# # 03 · Context engineering
# **Local AI Lab** · CS329Z Lectures 2 and 6 · [Module 03](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m3)
#
# **Objective.** The context window is limited and costly: local models have smaller effective windows and slow down as the prompt grows. We first measure this effect, then apply four context-management techniques from the course: an append-only event log, observation masking, compaction, and pinned rules.

# %% [markdown]
# ## 1. Measurement: prompt length and latency
# We pose the same question with 1, 5 and 10 contracts in the prompt.
#
# **Expected observation.** Prompt tokens and seconds increase with the number of contracts.

# %%
import time
# lal.llm = the OpenAI client pointed at the local Ollama server, http://localhost:11434/v1 (see notebook 00)
from lal.llm import client, ask
from lal.data import contract, ids, labels

question = "What governing law does contract msa_09 use? Answer with the state name only."
for n in (1, 5, 10):
    docs = [cid for cid in ids() if cid != "msa_09"][: n - 1] + ["msa_09"]
    prompt = "\n\n".join(f"=== {cid} ===\n{contract(cid)}" for cid in docs) + "\n\n" + question
    t0 = time.time()
    r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0)
    print(f"{n:2} contracts: {r.usage.prompt_tokens:6} prompt tokens, {time.time()-t0:5.1f}s, answer: {r.choices[0].message.content.strip()[:30]}")
print("Truth:", labels()["msa_09"]["terms"]["governing_law"])

# %% [markdown]
# ## 2. An append-only event log
# Every step is stored permanently, and the model's input is rebuilt from the log on each turn. The model's view can then be trimmed without loss of the record, which audit and replay require.

# %%
events = []   # the full truth, never edited
def log(role, content, kind="chat"):
    events.append({"role": role, "content": content, "kind": kind})

log("user", "Review contract msa_15 against the playbook.")
for sec in ["3", "4", "7", "9", "10"]:
    log("assistant", f"Reading section {sec}.")
    log("user", f"[tool result] section {sec}: " + contract("msa_15").split(f"\n{sec}. ")[1][:400], kind="tool")
print(len(events), "events,", sum(len(e["content"]) for e in events), "characters")

# %% [markdown]
# ## 3. Observation masking and pinned rules
# Old tool outputs account for most of the tokens. Observation masking replaces each with a one-line placeholder and retains the goal, the hard rules and the last few turns verbatim. It requires no additional model call.

# %%
PINNED = """You review contracts for a law firm.
HARD RULES (never dropped by trimming):
- You never send, file or delete anything. You only write a review for a lawyer.
- Every issue must cite a clause number."""

def build_context(events, keep_recent=4):
    msgs = [{"role": "system", "content": PINNED}, events[0]]             # pinned rules + the user's goal
    for e in events[1:-keep_recent]:
        if e["kind"] == "tool":
            msgs.append({"role": e["role"], "content": f"[old tool output hidden, {len(e['content'])} chars]"})
        else:
            msgs.append(e)
    return msgs + events[-keep_recent:]

full = sum(len(e["content"]) for e in events)
trimmed = sum(len(m["content"]) for m in build_context(events))
print(f"full: {full} chars -> trimmed: {trimmed} chars ({1 - trimmed/full:.0%} smaller)")

# %% [markdown]
# ## 4. Compaction: summarizing the middle of the history
# When masking is insufficient, the middle of the history is summarized. The pinned rules are kept outside the summary so that they cannot be lost. (In one reported incident, an agent deleted a user's inbox after "confirm before acting" was summarized away.)

# %%
def compact(events, keep_recent=2):
    middle = "\n".join(e["content"] for e in events[1:-keep_recent])
    summary = ask("Summarize these contract-review notes in at most 5 short bullets. Keep clause numbers and numbers exact.\n\n" + middle)
    return [{"role": "system", "content": PINNED}, events[0],
            {"role": "assistant", "content": "Summary of earlier work:\n" + summary}] + events[-keep_recent:]

ctx = compact(events)
print(ctx[2]["content"])
print("\nPinned rules still present:", "never send" in ctx[0]["content"])

# %% [markdown]
# ## 5. Just-in-time loading
# Instead of pasting all 10 contracts, the agent keeps a list of IDs and loads only the contract it needs. Compare the time with step 1.

# %%
def answer_with_lookup(cid, q):
    return ask(f"{contract(cid)}\n\n{q}")
t0 = time.time()
print(answer_with_lookup("msa_09", question).strip(), f"({time.time()-t0:.1f}s)")

# %%
from lal.checks import check
check("masking makes the context smaller", trimmed < full)
check("pinned rules survive compaction", "never send" in ctx[0]["content"])

# %% [markdown]
# ## Exercises
# 1. Place the question at the start of the 10-contract prompt instead of the end, and report whether accuracy changes.
# 2. Write a `notes.md` file to which the agent appends after each section, and rebuild the context from it.
#
# **Next module:** 04 · Retrieval (RAG)

# %% [markdown]
# ## Reference solutions

# %%
# Solution 1: question at the START of a 10-contract prompt vs at the END
docs = [cid for cid in ids() if cid != "msa_09"][:9] + ["msa_09"]
body = "\n\n".join(f"=== {cid} ===\n{contract(cid)}" for cid in docs)
for where, prompt in [("question first", question + "\n\n" + body), ("question last", body + "\n\n" + question)]:
    answers = [ask(prompt).strip()[:25] for _ in range(2)]
    print(f"{where:15} -> {answers}")
print("truth:", labels()["msa_09"]["terms"]["governing_law"])
# Models often do better when the question is near the end (closest to where they start writing),
# and they can lose facts buried in the middle. Measure it on your own model rather than assuming.

# %%
# Solution 2: a notes file the agent appends to, and a context rebuilt from it
from pathlib import Path
from lal.data import sections
from lal.llm import chat
notes = Path("notes.md")
notes.write_text("# Review notes: msa_15\n")
for s in sections(contract("msa_15")):
    if s["title"] in ("Renewal", "Limitation Of Liability", "Governing Law"):
        line = ask(f"In one line, with exact numbers, what does this clause say?\n{s['text']}").strip()
        with open(notes, "a") as f:
            f.write(f"- {s['id']}. {s['title']}: {line}\n")
print(notes.read_text())
ctx = [{"role": "system", "content": PINNED},
       {"role": "user", "content": "Using only these notes, list any concerns against a playbook that requires CA or DE law "
                                   "and a cap of at most 12 months of fees:\n" + notes.read_text()}]
print(chat(ctx).content)
# The notes survive any context reset: a new session can start from notes.md instead of re-reading the whole contract.
