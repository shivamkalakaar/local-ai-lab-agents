# %% [markdown]
# # 07 · Frameworks and harnesses: DSPy, LangGraph, and crash-safe steps
# **Local AI Lab** · CS329Z Lecture 5 · [Module 07](https://claude.ai/artifact/41sHaxGwFWf7SjJWDdtK5w#m7)
#
# Harness: all the code surrounding the model. For smaller models the harness can matter as much as the model itself: in the Terminal-Bench 2 comparison from the lecture, the same small model (Claude Haiku 4.5) scored between 31% and 48% depending only on the harness.
#
# **Objective.** We implement the same contract checks with the two frameworks the course teaches, DSPy and LangGraph, both connected to the local model, and then make the job crash-safe by recording each finished step.

# %%
# EXTRA: dspy langgraph langchain-openai
import json, os, sqlite3, hashlib, time
import dspy
from lal.data import contract, sections, labels, ids
from lal.checks import check

# %% [markdown]
# ## 1. DSPy: declared inputs and outputs instead of prompts
# - **Signature**: a typed specification of a model call's inputs and outputs.
# - **Module**: a callable that composes signatures with plain Python.
#
# The next cell extracts the liability cap of `msa_08` with `dspy.Predict` and prints the labeled value for comparison.

# %%
lm = dspy.LM(f"openai/{MODEL}", api_base="http://localhost:11434/v1", api_key="local", temperature=0)
dspy.configure(lm=lm)

class ExtractCap(dspy.Signature):
    """Read a limitation-of-liability clause and extract the cap."""
    clause: str = dspy.InputField()
    cap_months: int | None = dspy.OutputField(desc="months of fees the cap equals; None if liability is unlimited")
    favorable_to_customer: bool = dspy.OutputField()

extract = dspy.Predict(ExtractCap)
s = next(x for x in sections(contract("msa_08")) if "Liability" in x["title"])
p = extract(clause=s["text"])
print(p)
print("truth:", labels()["msa_08"]["terms"]["liability_cap_months"])

# %% [markdown]
# A module combines model calls with Python logic. In `CapReview`, the model extracts the cap and code decides whether it violates the playbook (more than 12 months, or no cap). The cell ends by printing the exact prompt DSPy sent, which should always be inspected.

# %%
class CapReview(dspy.Module):
    def __init__(self):
        self.extract = dspy.ChainOfThought(ExtractCap)
    def forward(self, cid):
        s = next(x for x in sections(contract(cid)) if "Liability" in x["title"])
        p = self.extract(clause=s["text"])
        issue = p.cap_months is None or p.cap_months > 12            # the rule lives in code
        return dspy.Prediction(cap_months=p.cap_months, issue=issue)

review = CapReview()
for cid in ["msa_02", "msa_20"]:
    print(cid, review(cid=cid))
print("\nThe exact prompt DSPy sent (always read it):")
lm.inspect_history(n=1)

# %% [markdown]
# ## 2. LangGraph: state, nodes and edges
# **Procedure.** We build a graph with a fixed path and one decision made by code: if the extracted governing law does not resemble a state name, the graph routes directly to "needs human".
#
# **Expected observation.** `msa_10` (Florida law) receives status ISSUE.

# %%
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model=MODEL, base_url="http://localhost:11434/v1", api_key="local", temperature=0)

class State(TypedDict, total=False):
    cid: str; clause: str; law: str; status: str

def get_law_clause(state):
    s = next(x for x in sections(contract(state["cid"])) if "Governing" in x["title"])
    return {"clause": s["text"]}

def read_law(state):
    out = llm.invoke(f"{state['clause']}\nWhich US state's law governs? Reply with the state name only.").content.strip()
    return {"law": out.rstrip(".")}

def decide(state):
    return "check" if state["law"] and len(state["law"]) < 20 else "human"

def check_law(state):
    return {"status": "OK" if state["law"] in ("California", "Delaware") else "ISSUE"}

def human(state):
    return {"status": "NEEDS HUMAN"}

g = StateGraph(State)
for name, fn in [("get", get_law_clause), ("read", read_law), ("check", check_law), ("human", human)]:
    g.add_node(name, fn)
g.set_entry_point("get")
g.add_edge("get", "read")
g.add_conditional_edges("read", decide, {"check": "check", "human": "human"})
g.add_edge("check", END); g.add_edge("human", END)
app = g.compile()

for cid in ["msa_04", "msa_10"]:
    print(cid, app.invoke({"cid": cid}))

# %% [markdown]
# ## 3. Crash-safe steps (the idea behind Temporal)
# Long jobs fail for reasons unrelated to the task: the GPU runs out of memory, or the runtime disconnects. The remedy is to record each finished step and, on restart, reuse the recorded results instead of calling the model again. The course demo used Temporal for this. The next cell implements the same idea in 20 lines with SQLite.
#
# **Expected observation.** The rerun returns the same results as the first run and takes less time, because no model calls are repeated.

# %%
from pathlib import Path
Path("steps.sqlite").unlink(missing_ok=True)          # start clean so the timing comparison is fair
db = sqlite3.connect("steps.sqlite", check_same_thread=False)
db.execute("create table if not exists steps (key text primary key, result text)")

def durable(step_name):
    def wrap(fn):
        def inner(*args):
            key = hashlib.sha256(json.dumps([step_name, args]).encode()).hexdigest()
            row = db.execute("select result from steps where key=?", (key,)).fetchone()
            if row:
                return json.loads(row[0])                            # already done: no repeat model call
            out = fn(*args)
            db.execute("insert into steps values (?,?)", (key, json.dumps(out))); db.commit()
            return out
        return inner
    return wrap

@durable("law")
def law_step(cid):
    return app.invoke({"cid": cid})["status"]

t0 = time.time(); first = [law_step(c) for c in ids()[:6]]; t1 = time.time() - t0
t0 = time.time(); again = [law_step(c) for c in ids()[:6]]; t2 = time.time() - t0
print(f"first run {t1:.1f}s, rerun after a 'crash' {t2:.2f}s, same results: {first == again}")

# %%
check("DSPy extraction returns an int or None", p.cap_months is None or isinstance(p.cap_months, int))
check("LangGraph flags Florida law in msa_10", app.invoke({"cid": "msa_10"})["status"] == "ISSUE")
check("rerun reused recorded steps", t2 < t1)

# %% [markdown]
# ## Exercises
# 1. Use `dspy.ReAct("question -> answer", tools=[...])` with `get_clause` from notebook 01 as a tool. One line yields an agent.
# 2. Add a LangGraph node that drafts a redline only when status is ISSUE.
#
# **Next module:** 08 · Memory

# %% [markdown]
# ## Reference solutions

# %%
# Solution 1: an agent in one line with dspy.ReAct
from lal.data import clauses
def get_clause(contract_id: str, clause: str) -> str:
    """Read one numbered clause of a contract, for example contract_id='msa_09', clause='10.1'."""
    return clauses(contract(contract_id)).get(clause, "NOT FOUND")

react = dspy.ReAct("question -> answer", tools=[get_clause], max_iters=5)
pred = react(question="Which state's law governs contract msa_09? The governing law is in clause 10.1.")
print(pred.answer, "| truth:", labels()["msa_09"]["terms"]["governing_law"])

# %%
# Solution 2: a redline node that runs only when the status is ISSUE
def redline(state):
    text = llm.invoke(f"Rewrite this clause so the governing law is Delaware. Keep everything else.\n{state['clause']}").content
    return {"redline": text}

class State2(State, total=False):
    redline: str

g2 = StateGraph(State2)
for name, fn in [("get", get_law_clause), ("read", read_law), ("check", check_law), ("human", human), ("redline", redline)]:
    g2.add_node(name, fn)
g2.set_entry_point("get")
g2.add_edge("get", "read")
g2.add_conditional_edges("read", decide, {"check": "check", "human": "human"})
g2.add_conditional_edges("check", lambda s: "redline" if s["status"] == "ISSUE" else "end", {"redline": "redline", "end": END})
g2.add_edge("redline", END); g2.add_edge("human", END)
app2 = g2.compile()
for cid in ["msa_04", "msa_10"]:
    out = app2.invoke({"cid": cid})
    print(cid, out["status"], "->", out.get("redline", "(no redline needed)"))
