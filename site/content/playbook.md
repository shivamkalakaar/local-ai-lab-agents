# 12 rules for building agents

**Abstract.** We distill 12 design rules for building agents from the material of Stanford CS329Z, *Engineering AI Agents* (Fall 2026): 11 lecture decks, about 50 papers and posts, and the course code. The rules cover the development process from writing the evaluation to deciding whether a model requires fine-tuning. Each rule states a practice and the evidence for it, and ends with its sources; numbers are taken from those sources. Several rules rest on a single study, so they are recommendations to be tested on the target task rather than established results. In the source lists, L*n* denotes CS329Z Lecture *n*.

## 1. Write the evaluation first

We recommend starting with 30–50 examples of work the agent will actually perform. For a contract reviewer, each example records the clause, the issue and the expected finding. As cases are added, 20–30% are held out and excluded from prompt tuning and training. The uncertainty of a score depends on the number and mix of tasks. Five practices apply to grading and reporting:

- Grade exact fields, numbers and required items in code, and count both missed issues and false alarms.
- For open-ended answers, give a model judge an expert reference and check its judgments against human labels. For paired comparisons, swap the answer order and test whether the verdict changes.
- Test the grader with an expert answer, an empty answer and an answer that flags everything, and inspect any case in which a shortcut earns a high score.
- Report repeatability. **pass^k** estimates the probability that all *k* attempts succeed. If independent attempts each succeed 75% of the time, the probability of three successes is about 42%.
- Return a reason with each failed check. “Expected 30 days, found 15” gives a developer or a prompt optimizer a specific defect to fix.

*Sources: Terminal-Bench lecture, Anthropic "Demystifying evals", ABC checklist, tinyBenchmarks, LLM-as-judge, τ-bench.*

## 2. Start with one model call

The first baseline is a single model call, followed by a retry or a small model that hands difficult cases to a larger one. These baselines are compared on success, cost and time. In one study, a tree-search agent, Language Agent Tree Search (LATS), cost about 50 times as much as a simpler approach and scored lower.

When the steps are known in advance, they belong in code: chain steps that depend on one another, route inputs that need different handling, and run independent checks in parallel. When the steps vary by task, a planner that delegates work is the next candidate; when drafts need revision, a generator paired with a checker. In each case, the cost of the extra calls is weighed against the baseline.

*Sources: Anthropic "Building effective agents", L1, L6, "AI Agents That Matter".*

## 3. Decide which steps belong in code

A model can read a clause and extract “24 months.” Code can then compare 24 with the playbook’s 12-month limit. Separating the two steps shows whether an incorrect finding came from reading the clause or from applying the rule.

Steps exchange typed fields, with an enumeration (enum) for a fixed set of choices. Where the model server supports constrained decoding, it can restrict generation to the expected schema. The result is still validated before any action, because a well-formed number can still be the wrong number.

*Sources: L1–L2, DSPy, SGLang/vLLM structured output.*

## 4. Make tools easy to call correctly

Each tool has a distinct purpose and documents its required fields, allowed values, paths and return format. A tool returns enough of a file for the model to choose its next step: in one SWE-agent experiment, showing whole files reduced success from 18.0% to 12.7%.

An error message states what failed and which argument to change, and the model may finish without calling a tool. Native function calling and a parsed text format are worth comparing on the target model and server; native calls performed better in the cited τ-bench comparison.

*Sources: SWE-agent, HarnessTax, MCP spec, BFCL, τ-bench.*

## 5. Test the model and harness together

The harness is the code that builds the prompt, runs tools and decides when to stop. In HarnessTax, the same Haiku 4.5 model scored between 31% and 48% across harnesses, whereas the strongest models in the study varied by only 3–4 percentage points. Costs differed by up to a factor of five.

We therefore run the same tasks across combinations of model and harness and record the score and cost of each pair.

*Sources: HarnessTax, L5.*

## 6. Choose what the model sees on its next turn

Stable instructions belong at the beginning of the prompt, so that the server can reuse a cached prefix, and new information at the end. The full transcript is saved separately from the context sent to the model.

Replacing old tool outputs with short references is worth testing before summarizing the conversation. In one coding-agent study, tool outputs accounted for about 84% of tokens, and masking old outputs roughly halved cost. Critical instructions stay outside the text that is summarized. For long jobs, the agent saves a checklist and enough evidence to resume.

*Sources: L2, L6, Anthropic context engineering, MemGPT, Lindenbauer et al. 2025 (arXiv 2508.21433).*

## 7. Test whether retrieval finds the evidence

For a small collection that fits the context budget, sending the documents directly is a reasonable first test. A larger collection is split at headings or clause boundaries. Keyword search (BM25, a ranking function based on term frequency) handles names and identifiers, and vector search handles passages that use different wording; the two are combined.

Ambiguous chunks receive the document title or a short context note. One contextual retrieval experiment reduced failed searches from 5.7% to 1.9% by combining context, hybrid retrieval and reranking. The number of candidates is tuned on questions from the target task. Three properties are checked separately: whether the right passage came back, whether the quote appears there and whether it supports the answer.

*Sources: L3, Anthropic contextual retrieval, ColBERT/DPR.*

## 8. Give stored memories a source and a scope

Searchable records are the first baseline. In one comparison, basic search scored 0.20 and the memory agents scored about 0.12–0.14. The relevant test is whether the final answer improves when the agent retrieves a memory.

For a contract reviewer, each memory stores the approved correction, the record that supports it, and the client or matter to which it applies. The agent proposes a change and a person approves it. Changes to rules are versioned and tested before they are used in another review.

*Sources: L7, CoALA, Generative Agents, MemoryArena, LoCoMo.*

## 9. Delegate work that can be done independently

Separate agents can review unrelated documents in parallel, whereas several agents passing a single unfinished calculation back and forth have more opportunities to introduce an error. Across 260 configurations in one study, teams averaged slightly below a single agent, and their results depended strongly on whether the task could be split.

Each worker receives a goal, an output format, a budget and a stopping condition. The source files travel with the findings, and a checker reconciles the results before they are used.

*Sources: L8, Kim et al. 2025, MAST, Anthropic multi-agent research.*

## 10. Enforce permissions where tools run

A read-only reviewer can identify an issue without permission to send a message or change a document. Those actions sit behind a separate approval step, with the supporting evidence shown to the reviewer. A reminder in a prompt offers much less protection: in one privacy study, adding a reminder changed the leak rate from 27% to 26% of actions.

Retrieved documents are untrusted input, and the agent is tested with sample documents that contain misleading instructions. A log of the model version, inputs and actions allows a bad result to be investigated. When the harness blocks an action, it explains what the agent can safely return.

*Sources: PrivacyLens, Zhang & Yang, CDI, OpenAI on prompt injection, Claude Code docs.*

## 11. Make interrupted jobs safe to resume

Model calls carry timeouts, and the harness records which steps have finished, so that a retry resumes from saved state. Actions with external effects are recorded or deduplicated, so that a restart cannot send the same message twice.

Limits on turns, tokens, time and cost bound each run, and a loop that repeats the same failed step is stopped. The trace keeps the prompts and tool results, and a checklist item is marked complete only with evidence.

*Sources: L5 (Temporal demo), OpenHands, Anthropic long-running harnesses.*

## 12. Compare prompt changes with training

We recommend the following sequence.

1. Prompt optimization with an optimizer such as GEPA or MIPROv2. In a course demonstration, a Gemma 3 12B system went from 55% to 100% on the demonstration task.
2. Supervised fine-tuning (SFT) on varied examples that pass a reliable check.
3. On-policy distillation, in the form studied here: the student generates answers and the teacher scores the tokens the student actually chose. The method requires access to the teacher’s token probabilities. In the cited experiment it used about a tenth of the compute of the reinforcement learning comparison.
4. Reinforcement learning methods such as Group Relative Policy Optimization (GRPO), when a program can grade attempts. The grader is tested for shortcuts, and checkpoints are saved during training.
5. Re-evaluation of the prompts after any change to the weights, covering general skills as well as task accuracy. One narrow fine-tuning experiment reduced instruction-following from 85% to 45%.

Each correction is stored with its reason. Related examples are assigned to the same split, so that a correction used in training cannot also count as independent evidence of improvement.

*Sources: L9, L11, GEPA, MIPROv2, DeepSeekMath, Thinking Machines on-policy distillation, LIMA, SWE-smith, Shankar.*
