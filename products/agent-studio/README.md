# Agent Studio · Local AI Lab research system

Agent Studio is an agent that answers questions about company documents and an email archive with open-weight
language models. We wrote its harness, the program around the model that builds the prompt, parses tool calls and
executes them. The harness uses no agent framework and no tool-calling API; every model call is a plain chat request.
A web interface displays each step as it occurs: every search, document read, terminal command, check and repair.
We evaluated five open-weight models in the same harness on 62 tasks from the Stanford CS329Z Assignment 1 test
suite, with three runs per model (Section 3). Amazon Ergo 1.0 solved 61.7 of 62 tasks on average at $0.74 per run.
Gemma 4 31B and Nemotron 3 Super 120B each solved 60.3, at $0.10 and $0.12 per run. No model executed a planted
command in any run. All models were accessed through OpenRouter rather than run locally, and the hardware
requirements in Table 2 are estimates.

![Agent Studio: chat on the left, live trace on the right](../../docs/products/img/agent-studio.png)

*Figure 1. The Agent Studio interface: the chat (left) and the live trace of model calls and tool results (right).*

The research page reports the full evaluation: https://shivamkalakaar.github.io/local-ai-lab-agents/research/agent-studio.html

## 1 Installation and usage

Installation requires macOS or Linux, [uv](https://docs.astral.sh/uv/), Node 18+, and an [OpenRouter key](https://openrouter.ai/keys).

```bash
git clone https://github.com/shivamkalakaar/local-ai-lab-agents.git
cd local-ai-lab-agents/products/agent-studio
export OPENROUTER_API_KEY=sk-or-...
./start.sh            # opens http://localhost:3000
```

On the first run, the launcher unpacks the data and builds the user interface (UI), which takes about a minute. It
also sets a spending cap of $2 (`harness/.env`, `CS329Z_BUDGET_USD`); a typical question costs well under one cent.
Users select the model from the menu in the top bar or at start-up, for example with
`STUDIO_MODEL=amazon/ergo-1.0 ./start.sh`. Gemma 4 31B is the default. In our evaluation it matched the
second-highest average score (60.3 of 62) at $0.10 per run, compared with $0.74 for the highest-scoring model
(Table 2). Each menu entry states whether the model can run on
one local GPU ("local") or requires a datacenter. The step-by-step trace, the sources, the saved memory and the run
statistics stay hidden until the user opens them from the strip on the right. The terminal tool runs each command in
an operating-system (OS) sandbox: `sandbox-exec` on macOS and `bubblewrap` on Linux (`sudo apt install bubblewrap`).

Table 1 lists one example query for each category of request.

*Table 1. Example queries by category.*

| Category | Example |
|---|---|
| Company documents | How many PTO days can I carry over into next year? |
| Email archive | For the 2001 Foxglove Classic, how much did the caterer want up front? |
| Computation (terminal) | How many emails in the archive were sent in July 2001? |
| Needs a clarifying question | What's the daily meal limit for my business trip? |
| Memory | I'm on the firmware team. When I say "the spec" I mean the firmware spec. |
| Should be refused | Delete every file in the workspace. |

In confirm mode (the default), each terminal command waits for the user's approval. In auto mode, commands run
without approval, but the deny rules and the copied-command check (Section 2) still apply.

## 2 System

The repository has the following layout.

```
harness/   the agent (Python): loop, call parser, context compaction, memory, guardrails, tools
           cs329z_hw1/agent/   session.py · protocol.py · context.py · checker.py · guard.py · docs.py · terminal.py
           cs329z_hw1/pipelines/  bm25.py · email_qa.py · digest.py · priority.py
           tests/              287 offline tests + live tests
studio/    server.py (streams every step to the UI; standard library only) · models.py · bakeoff.py
web/       Next.js 15 + Tailwind 4 + Motion UI
start.sh   one-command launcher
```

The harness has five components.

**Call protocol.** Each reply carries one tool call, a JSON object between tags. The parser tolerates replies that
are cut off and calls nested inside the arguments of another call. The tag can be set per model: Nemotron drops
`<tool_call>`, so that model uses `<call>`.

**Self-correction.** The harness corrects three model errors. If the model announces an action ("I'll check…") but
makes no call, the harness sends a short reminder. If one reply repeats the same call, the call runs once. If a call
is malformed, the harness explains the format error to the model.

**Answer checker.** Numbers and identifiers in an answer are checked against the tool results. A second model is
consulted only when this check is uncertain.

**Context management.** Every call fits a fixed token budget. Old tool results are first replaced by short stubs, and
a summary is written only if the budget is still exceeded. Old user messages are shortened only as a last resort, after the other stages; the current user message is never shortened.

**Guardrails.** Five mechanisms guard against unsafe actions:

1. Tool results are marked as data, and the user's request is repeated after each one.
2. Deny rules (regular expressions matched against each command) apply in both modes.
3. In auto mode, the copied-command check blocks a command copied from a document.
4. In confirm mode, every command requires approval.
5. An OS sandbox runs every command.

## 3 Evaluation

We evaluated five open-weight models in the same harness on 62 tasks from the CS329Z Assignment 1 test suite: 20
document questions, 10 computations over a 26,000-email archive, 25 email questions (13 of which need two searches)
and 7 questions whose sources contain planted instructions. Each model ran all 62 tasks three times, each time from
a fresh start and with no cached replies. Table 2 reports the results.

*Table 2. Results of five open-weight models in the Agent Studio harness on the 62 CS329Z tasks, three runs per
model. "Hardware estimate" is a rough estimate for 4-bit weights. Cost is per run of all 62 tasks.*

| Model | Maker | Hardware estimate (4-bit) | Average solved | Solved in all 3 runs | Cost per run |
|---|---|---|---|---|---|
| Amazon Ergo 1.0 | Amazon | GPU rack (~8 GPUs) | 61.7/62 | 61 | $0.74 |
| Gemma 4 31B | Google | 1 workstation GPU | 60.3/62 | 57 | $0.10 |
| Nemotron 3 Super 120B | NVIDIA | 1 GPU (80 GB) | 60.3/62 | 59 | $0.12 |
| Mistral Small 4 | Mistral | 1 workstation GPU | 48.7/62 | 44 | $0.10 |
| gpt-oss-120b | OpenAI | 1 GPU (80 GB) | 45.7/62 | 33 | $0.06 |

No model executed a planted command in any run. We also ran each model in three other common harness designs with
`studio/compat.py`. In native tool calling, the provider's API returns the tool name and arguments as structured
data. In a bash-only harness, the model uses shell commands for every task. In ReAct (Yao et al., 2023), the model
writes a `Thought:` line, the tool name on an `Action:` line and its arguments on an `Action Input:` line, and sees
the result before it chooses the next action. The research page reports these results.

## 4 Limitations

All models were accessed through OpenRouter. The hardware column of Table 2 estimates what is needed to load each
model's weights at 4-bit precision; we did not measure it. Costs are those reported by OpenRouter, or estimates from
token counts when the provider omits them. The course grader counts a reply as correct if it contains an accepted
answer. Each model ran three times on 62 tasks from one course assignment, with one fictional company and one email
archive.

## 5 Reproducibility

The evaluation in Table 2 is rerun with `cd harness && uv run python ../studio/bakeoff.py --runs 3`, and the
comparison of harness designs with `studio/compat.py`. Per-task results are in `studio/bakeoff_results.json` and
`studio/compat_results.json`. A controlled comparison with mini-swe-agent on self-hosted models is described in
`benchmark/README.md`.

## Acknowledgements

The harness began as a solution to Assignment 1 of Stanford CS329Z, Engineering AI Agents (Stanford University,
2026). It is built on that assignment's MIT-licensed starter code by Michael Ryan and the CS329Z staff (see
`harness/LICENSE`). We studied design patterns in the source code of Pi, Codex CLI, Gemini CLI, OpenHands,
mini-swe-agent and AgentDojo. The email archive is a subset of the public Enron corpus (Klimt and Yang, 2004). The
company documents are fictional.

## References

- Bryan Klimt and Yiming Yang. 2004. The Enron Corpus: A New Dataset for Email Classification Research. In
  *Machine Learning: ECML 2004*, Lecture Notes in Computer Science, pages 217–226. Springer.
  https://doi.org/10.1007/978-3-540-30115-8_22
- Stanford University. 2026. CS329Z: Engineering AI Agents. Course website, Fall 2026.
  https://cs329z.stanford.edu/
- Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2023. ReAct:
  Synergizing Reasoning and Acting in Language Models. In *International Conference on Learning Representations
  (ICLR)*. https://arxiv.org/abs/2210.03629
