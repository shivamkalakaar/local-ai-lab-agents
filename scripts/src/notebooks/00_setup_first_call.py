# %% [markdown]
# # 00 · Setup and a first local model call
# **Local AI Lab · Building and running agents on local hardware**
#
# **Objective.** This notebook establishes the environment used throughout the course: every agent runs on a model hosted on the same machine. No API keys or cloud AI services are required, and no data leaves the machine.
#
# **Setup (Colab).** Select `Runtime → Change runtime type → T4 GPU`, then run the setup cell below. It installs [Ollama](https://ollama.com), starts it, and downloads Meta's Llama 3.1 8B (about 5 GB). The first run takes 2–3 minutes.
#
# Companion reading: [Agent Engineering School, Module 00](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m0)

# %% [markdown]
# ## 1. Calling the local model
# Ollama runs the model on this machine and serves it at `http://localhost:11434`. The server implements the OpenAI API, so the standard `openai` Python library is used with two changes:
# - `base_url` points at **localhost** rather than OpenAI's servers;
# - the API key is a placeholder value, because no request leaves this machine.
#
# **Expected observation.** The setup cell has already loaded the model into GPU memory (the first load takes about a minute), so this call should complete in one to two seconds.

# %%
import time
from openai import OpenAI

local = OpenAI(base_url="http://localhost:11434/v1", api_key="not-needed")   # the model server on THIS machine
t0 = time.time()
resp = local.chat.completions.create(
    model=MODEL,                                           # llama3.1:8b, downloaded by the setup cell
    messages=[{"role": "user", "content": "In one sentence: why would a law firm want AI that runs on its own computers?"}],
    temperature=0,
)
reply = resp.choices[0].message.content
print(reply)
print(f"\n{time.time() - t0:.1f} seconds, model = {MODEL}, server = {local.base_url}")

# %% [markdown]
# Every later notebook uses two short helpers from `lal/llm.py` to keep the code readable. Both wrap the call above and target the same local server:
# - `ask(prompt)`: prompt in, text out;
# - `structured(prompt, Schema)`: forced JSON that conforms to a Pydantic schema.

# %%
from lal.llm import ask, chat, client
print("lal.llm talks to:", client.base_url)            # the same localhost address
print(ask("Reply with exactly: ready"))

# %% [markdown]
# ## 2. Speed and token use
# Local hardware has no per-token bill, but generation speed remains a constraint. The next cell reports input tokens, output tokens and output speed in tokens per second.

# %%
t0 = time.time()
resp = local.chat.completions.create(model=MODEL, temperature=0,
    messages=[{"role": "user", "content": "List five common clauses in a services contract, one line each."}])
secs = time.time() - t0
u = resp.usage
print(resp.choices[0].message.content)
print(f"\nprompt tokens: {u.prompt_tokens}, output tokens: {u.completion_tokens}, "
      f"speed: {u.completion_tokens / secs:.0f} tokens/second")

# %% [markdown]
# ## 3. Temperature: one prompt, two settings
# **Expected observation.** Low temperature returns the same answer on every run, which suits extraction. Higher temperature returns varied answers, which suits brainstorming or sampling several candidates for checking.

# %%
for temp in (0, 1.0):
    answers = {ask("Name one risky clause in a vendor contract. Answer in 3 words or fewer.", temperature=temp).strip()
               for _ in range(3)}
    print(f"temperature {temp}: {answers}")

# %% [markdown]
# ## 4. Evaluation data
# The course uses 20 synthetic service agreements. Some contain deliberately planted violations: an uncapped or oversized liability cap, a non-approved governing law, a long auto-renewal term, or a short notice period. Because the violations are planted, the correct answers are known, and every agent can be graded against them (see `data/gen.py`).

# %%
from lal.data import contract, labels, playbook, ids
print(contract("msa_07")[:900], "...")
print("\nTrue answer for msa_07:", labels()["msa_07"])
print("\nPlaybook rules:")
for k, v in playbook()["rules"].items():
    print(f"  - {k}: {v}")

# %%
from lal.checks import check
check("model answers", len(reply) > 10)
check("20 practice contracts loaded", len(ids()) == 20)

# %% [markdown]
# ## Exercises
# 1. Ask the model to summarize `msa_07` in three bullet points, and record the time.
# 2. Vary `temperature` and compare the resulting summaries.
#
# **Next module:** 01 · Build an agent loop from scratch

# %% [markdown]
# ## Reference solutions
# Attempt the exercises before comparing with these solutions.

# %%
# Solution 1: summarize msa_07 in three bullets and time it
t0 = time.time()
summary = ask("Summarize this contract in exactly three short bullet points:\n\n" + contract("msa_07"))
print(summary)
print(f"\n{time.time() - t0:.1f} seconds")

# %%
# Solution 2: the same summary at three temperatures
for temp in (0, 0.7, 1.3):
    print(f"--- temperature {temp} ---")
    print(ask("Summarize this contract in exactly three short bullet points:\n\n" + contract("msa_07"), temperature=temp))
# What to notice: at 0 the summary is the same every run. At higher temperatures the wording changes,
# and at very high values facts can drift (for example, the cap period). Use 0 for anything you will check.
