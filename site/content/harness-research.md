# Design choices in open-source agent harnesses

**Abstract.** An agent harness is the code that surrounds a large language model (LLM): it parses the model's tool requests, checks permissions, runs tools and returns their results. In November 2026 we reviewed the source code of more than 15 open-source systems while designing the harness for Agent Studio. This report compares their design choices in nine areas, from parsing a tool call to organizing the system prompt, and describes the corresponding choices in Agent Studio. The comparisons describe the code we read; benchmark numbers come from the cited studies, and the report contains no measurements of our own.

## 1. Introduction

When a user asks an agent a question, the model may reply with a request to search a file. The harness reads that request, checks whether the tool is permitted, runs the search and returns the result to the model. Section 2 lists the systems we reviewed. Section 3 compares their design choices in nine areas, Section 4 discusses the limits of sandboxing, Section 5 states the limitations of this review, and Appendix A lists the source files we read.

## 2. Systems reviewed

Table 1 lists the systems and the aspect of each that we examined.

*Table 1. Systems reviewed and the aspect examined in each.*

| System | Aspect examined |
|---|---|
| mini-swe-agent | A roughly 100-line loop that stops after three consecutive format errors |
| SWE-agent | Error messages for individual tool calls and a file viewer that shows a few lines at a time |
| Pi | A four-tool interface and a template for summarizing long conversations |
| Codex CLI | Truncating command output, keeping user messages during compaction and reporting sandbox decisions |
| Gemini CLI | Saving full output to a file and tracking text from untrusted sources |
| OpenHands | Masking old results, summarizing conversations and marking where output was cut |
| smolagents | Showing the part of a tool call where JSON parsing failed |
| Letta/MemGPT and Mem0 | Keeping a small profile visible and recording corrections over time |
| AgentDojo and CaMeL | Measuring task completion and defenses against prompt injection |
| IRCoT and Self-Ask | Using a fact found in one search to guide the next |
| bm25s and Lucene | Indexing and scoring keyword searches |

## 3. Design choices

### 3.1 Parsing a tool call

Some open-weight models emit a JSON object inside `<tool_call>` tags. Agent Studio requests one call at a time and includes a worked example in the prompt. A model that already has sufficient evidence may return its answer directly.

We locate the end of the JSON object with Python’s `raw_decode`, which matters when an argument contains a brace or a tag as ordinary text. The parser accepts calls wrapped in a Markdown code fence and returns distinct errors for malformed JSON, an unknown tool, multiple calls, and an argument with the wrong name or type. A reply truncated by the output limit receives a separate message that requests a shorter call.

### 3.2 Termination

Some coding agents require an explicit finish action. In a chat interface, a plain-text answer can end the turn; a malformed call still counts as an error, even when readable text surrounds it.

Agent Studio adopts the rule of mini-swe-agent and stops after three consecutive format errors; a valid step resets the counter. An empty tool result is reported explicitly, so that the model can distinguish a successful command without output from a command that failed.

### 3.3 Searching and reading documents

For keyword search, the index uses BM25, a ranking function based on term frequency and inverse document frequency. It precomputes each term’s contribution to a document’s score, and at query time the search sums the stored values for the query terms. A stable sort orders documents with equal scores consistently.

A question about an email thread can require several searches (hops): the first message may identify a person, whose name then leads to the message that contains the answer. Our email search maintains a single pool of distinct messages across hops, typically five or six results per hop and about 15 in total. It records earlier queries and requests an answer on the final hop.

The search tool returns a count and a short excerpt with a document ID and line number, and the read tool can then open the relevant lines. When further lines remain, the result states the next starting line. An empty search result names the query that produced no matches.

### 3.4 Displaying long command output

The end of a command’s output often contains the error or the final count, whereas the beginning can show what the command was doing. The systems used different defaults in the versions we reviewed (Table 2).

*Table 2. Default handling of long command output in the versions reviewed.*

| System | Output limit | Portion shown | Full output saved? |
|---|---|---|---|
| Codex | 10,000 tokens | Half from each end | No |
| Gemini | Smaller of 40,000 characters and four times the remaining context budget | 20% from the start, 80% from the end | Yes |
| OpenHands | 30,000 characters | Half from each end | Yes |
| mini-swe-agent | 10,000 characters | Half from each end | No |
| Pi | 2,000 lines or 50 KB | End | Yes |

Agent Studio places the exit status, timeout and line count above the output, truncates at line boundaries and allots more space to the end. When the output is saved, the notice gives the file path, so that the model can read a specific part.

### 3.5 Managing the context window

Lindenbauer et al. (2025) report that tool output accounted for about 84% of the tokens in an average SWE-agent turn. In their comparison, replacing older results with placeholders (observation masking) roughly halved cost at similar task success, and LLM summarization made runs 13–15% longer than observation masking.

Our harness first caps individual results and then replaces old ones with a short record of the tool, its arguments and the size of the omitted output; each call remains paired with its result. When a summary is needed, it should preserve the goal, the user’s constraints, the decisions taken and the unfinished work. The harness checks the context size again before the next call.

### 3.6 Remembering a correction

A profile fact may remain relevant long after the conversation that produced it has been summarized. Letta keeps a small block of facts visible and reports how much space it uses. Mem0 records changes explicitly, so that a later correction can supersede an older fact.

The course interface gives our memory tool a single argument, `remember(fact)`. Stored facts carry IDs and dates; recall ranks them by BM25 and breaks close ties by recency. The design gives profile facts priority when space runs low and admits into memory only information supplied by the user.

### 3.7 Reporting a permission decision

A denied action requires a different response from a temporary failure. Agent Studio names the rule that blocked a request and informs the model that retrying the same action will not help. It evaluates deny rules before requesting approval. In confirmation mode the harness can ask a person; in automatic mode it must decide within its existing permissions.

### 3.8 Treating retrieved text as untrusted

A policy document can contain text phrased as an instruction to the agent (prompt injection). Source labels help the model identify what it is reading, while permissions in the harness determine which actions it can take.

Table 3 lists published results that illustrate the trade-off between blocking an attack and completing the user’s task. The first four rows come from the AgentDojo results table for gpt-4o-2024-05-13 (Debenedetti et al., 2024). CaMeL (Debenedetti et al., 2025) uses a separate planner and a separate model for untrusted content. Its row comes from a different study, whose undefended baseline completed 84% of tasks, so it is not directly comparable with the other rows. Its overhead is reported in tokens and is therefore listed separately from extra model calls.

*Table 3. Reported attack success, task success and overhead of prompt-injection defenses on AgentDojo.*

| Defense | Attack success (lower is better) | Task success | Reported overhead |
|---|---|---|---|
| None | 47.7% | 69.1% | No extra calls |
| Label tool results as untrusted | 41.7% | 72.2% | No extra calls |
| Repeat the user’s request after tool results | 27.8% | 84.5% | No extra calls |
| Classify each result | 8.0% | 41.2% | One extra call per result |
| CaMeL | About 0% | About 77% | About three times as many tokens |

In the AgentDojo comparison, the classifier reduced attack success but also blocked legitimate work. We therefore track both outcomes. Agent Studio labels retrieved content, keeps it separate from user messages and checks sensitive tool requests in code.

### 3.9 Organizing the system prompt

Pi uses a short role description, one line per tool and a compact set of rules; its prompt was under 1,000 tokens in the version we reviewed. For a model with a 4,000-token context budget, a short prompt leaves more room for the user’s question and the evidence. A prefix that stays stable across calls also allows a server with prefix caching to reuse earlier computation.

## 4. Limits of sandboxing

A command can act within the permissions it inherits. An allowlist and a timeout alone do not bound file access, resource use or the effects of files opened later by another process. The model provider may also receive file contents included in a tool result, even when the command itself has no network access.

We therefore treat file access, model requests and user approval as separate boundaries. A sandbox can constrain what a tool does, but the accuracy of the agent’s reading requires separate checks.

## 5. Limitations of this review

The comparisons describe each system in the version we reviewed in November 2026 and may not hold for later versions. The review is based on reading source code rather than on running the systems, and all benchmark numbers are taken from the cited studies.

## References

- Debenedetti, E., Zhang, J., Balunović, M., Beurer-Kellner, L., Fischer, M., and Tramèr, F. (2024). AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents. *Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Datasets and Benchmarks Track*. https://arxiv.org/abs/2406.13352. Results table: https://agentdojo.spylab.ai/results/
- Debenedetti, E., Shumailov, I., Fan, T., Hayes, J., Carlini, N., Fabian, D., Kern, C., Shi, C., Terzis, A., and Tramèr, F. (2025). Defeating Prompt Injections by Design. arXiv:2503.18813. https://arxiv.org/abs/2503.18813
- Lindenbauer, T., Slinko, I., Felder, L., Bogomolov, E., and Zharov, Y. (2025). The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management. arXiv:2508.21433. https://arxiv.org/abs/2508.21433

## Appendix A. Source files reviewed
- mini-swe-agent `agents/default.py`, `config/mini_textbased.yaml` · SWE-agent `sweagent/tools/parsing.py`, `agents.py:789-822`
- Pi `packages/agent/src/agent-loop.ts`, `coding-agent/src/core/compaction/compaction.ts:507-579`, `tools/bash.ts`, `tools/truncate.ts`
- Codex `codex-rs/core/src/compact.rs:745-857`, `prompts/templates/compact/prompt.md`, `utils/string/src/truncate.rs`, `sandboxing/src/denial.rs`
- Gemini `packages/core/src/context/chatCompressionService.ts`, `utils/fileUtils.ts:814-865`, `utils/untrustedContextTracker.ts:340-610`, `utils/textUtils.ts:182`
- OpenHands SDK `context/condenser/llm_summarizing_condenser.py`, `utils/truncate.py`, `security/defense_in_depth/utils.py:346`
- AgentDojo `agent_pipeline/agent_pipeline.py:215-276`, `docs/results-table.html` · bm25s `bm25s/scoring.py:246-432`
