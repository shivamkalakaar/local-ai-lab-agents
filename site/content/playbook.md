# 12 rules for building agents

These notes draw on 11 lecture decks, about 50 papers and posts, and the code from Stanford CS329Z, *Engineering AI Agents* (Fall 2026). Each section names its sources.

## 1. Write the evaluation first

Start with 30–50 examples of work the agent will actually do. For a contract reviewer, record the clause, the issue and the expected finding. As you add cases, hold out 20–30% and leave them out of prompt tuning and training. The uncertainty in a score depends on the number and mix of tasks.

- Grade exact fields, numbers and required items in code. Count both missed issues and false alarms.
- For open-ended answers, give a model judge an expert reference. Check its judgments against human labels. For paired comparisons, swap the answer order and see whether the verdict changes.
- Test the grader with an expert answer, an empty answer and an answer that flags everything. Inspect any case where a shortcut earns a high score.
- Report repeatability. **pass^k** estimates how often all *k* attempts succeed. If independent attempts each succeed 75% of the time, the chance of three successes is about 42%.
- Return a reason with each failed check. “Expected 30 days, found 15” gives a developer or prompt optimizer something to fix.

*Sources: Terminal-Bench lecture, Anthropic "Demystifying evals", ABC checklist, tinyBenchmarks, LLM-as-judge, τ-bench.*

## 2. Start with one model call

Try a single call, then a retry or a small model that can hand a difficult case to a larger one. Compare them on success, cost and time. In one study, a tree-search agent (LATS) cost about 50 times as much as a simpler approach and scored lower.

When the steps are known, write them in code. Chain steps that depend on one another, route inputs that need different handling, and run independent checks in parallel. If the steps vary by task, try a planner that delegates work. If drafts need revision, pair a generator with a checker. Compare the extra calls with the baseline.

*Sources: Anthropic "Building effective agents", L1, L6, "AI Agents That Matter".*

## 3. Decide which steps belong in code

A model can read a clause and extract “24 months.” Code can compare 24 with the playbook’s 12-month limit. Keeping those steps separate lets you see whether a bad finding came from reading the clause or applying the rule.

Use typed fields between steps and an enum for a fixed set of choices. Where the model server supports constrained decoding, it can restrict generation to the expected schema. Validate the result before acting. A valid number can still be the wrong number.

*Sources: L1–L2, DSPy, SGLang/vLLM structured output.*

## 4. Make tools easy to call correctly

Give each tool a distinct job. Document the required fields, allowed values, paths and return format. Return enough of a file for the model to choose its next step. In one SWE-agent experiment, showing whole files reduced success from 18.0% to 12.7%.

An error should tell the model what failed and which argument to change. Allow it to finish without calling a tool. Compare native function calling with a parsed text format on your model and server. Native calls performed better in the cited τ-bench comparison.

*Sources: SWE-agent, HarnessTax, MCP spec, BFCL, τ-bench.*

## 5. Test the model and harness together

The harness is the code that builds the prompt, runs tools and decides when to stop. In HarnessTax, the same Haiku 4.5 model scored between 31% and 48% across harnesses. The strongest models in the study varied by only 3–4 percentage points. Costs differed by up to a factor of five.

Run the same tasks across model and harness combinations. Record the score and cost for each pair.

*Sources: HarnessTax, L5.*

## 6. Choose what the model sees on its next turn

Keep stable instructions at the beginning of the prompt so the server can reuse a cached prefix. Put new information at the end. Save the full transcript separately from the context you send to the model.

Try replacing old tool outputs with short references before summarizing the conversation. In one coding-agent study, tool outputs accounted for about 84% of tokens, and masking old outputs roughly halved cost. Keep critical instructions outside the text that gets summarized. For long jobs, save a checklist and enough evidence to resume.

*Sources: L2, L6, Anthropic context engineering, MemGPT.*

## 7. Test whether retrieval finds the evidence

For a small collection that fits the context budget, try sending the documents directly. For a larger collection, split documents at headings or clause boundaries. Combine keyword search (BM25) for names and identifiers with vector search for passages that use different wording.

Add the document title or a short context note to ambiguous chunks. One contextual retrieval experiment reduced failed searches from 5.7% to 1.9% by combining context, hybrid retrieval and reranking. Tune the number of candidates on your own questions. Check separately whether the right passage came back, whether the quote appears there and whether it supports the answer.

*Sources: L3, Anthropic contextual retrieval, ColBERT/DPR.*

## 8. Give stored memories a source and a scope

Start with searchable records. In one comparison, basic search scored 0.20 and the memory agents scored about 0.12–0.14. Test whether the final answer improves when the agent retrieves a memory.

For a contract reviewer, store the approved correction, the record that supports it, and the client or matter it applies to. Let the agent propose a change and a person approve it. Version changes to rules and test them before using them on another review.

*Sources: L7, CoALA, Generative Agents, MemoryArena, LoCoMo.*

## 9. Delegate work that can be done independently

Separate agents can review unrelated documents in parallel. Several agents passing a single unfinished calculation back and forth have more chances to introduce an error. Across 260 configurations in one study, teams averaged slightly below a single agent. Their results depended heavily on whether the task could be split.

Give each worker a goal, an output format, a budget and a stopping condition. Pass the source files along with the findings. Have a checker reconcile the results before using them.

*Sources: L8, Kim et al. 2025, MAST, Anthropic multi-agent research.*

## 10. Enforce permissions where tools run

A read-only reviewer can identify an issue without having permission to send a message or change a document. Keep those actions behind a separate approval step and show the reviewer the supporting evidence. A reminder in a prompt offers much less protection. In one privacy study, adding a reminder changed the leak rate from 27% to 26% of actions.

Treat retrieved documents as untrusted input. Test with sample documents containing misleading instructions. Log the model version, inputs and actions so you can investigate a bad result. When blocking an action, explain what the agent can safely return.

*Sources: PrivacyLens, Zhang & Yang, CDI, OpenAI on prompt injection, Claude Code docs.*

## 11. Make interrupted jobs safe to resume

Set timeouts on model calls and record which steps have finished. A retry should resume from saved state. For actions with external effects, record or deduplicate the action so a restart cannot send the same message twice.

Set limits on turns, tokens, time and cost. Stop a loop that repeats the same failed step. Keep the prompts and tool results in the trace, and require evidence before marking a checklist item complete.

*Sources: L5 (Temporal demo), OpenHands, Anthropic long-running harnesses.*

## 12. Compare prompt changes with training

1. Try a prompt optimizer such as GEPA or MIPROv2. In a course demo, a Gemma 3 12B system went from 55% to 100% on the demo task.
2. For supervised fine-tuning (SFT), train on varied examples that pass a reliable check.
3. For the on-policy distillation method studied here, the student generates answers and the teacher scores the tokens the student actually chose. This requires access to the teacher’s token probabilities. In the cited experiment it used about a tenth of the compute of the reinforcement learning comparison.
4. Consider reinforcement learning methods such as GRPO when a program can grade attempts. Test the grader for shortcuts and save checkpoints during training.
5. Test the prompts again after changing the weights. Check general skills as well as task accuracy. One narrow fine-tuning experiment reduced instruction-following from 85% to 45%.

Keep a correction with its reason. Assign related examples to the same split so a correction used in training cannot also count as independent evidence of improvement.

*Sources: L9, L11, GEPA, MIPROv2, DeepSeekMath, Thinking Machines on-policy distillation, LIMA, SWE-smith, Shankar.*
