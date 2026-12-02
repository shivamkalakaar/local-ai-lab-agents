# Inside an agent harness

When you ask an agent a question, the model may reply with a request to search a file. The harness reads that request, checks whether the tool is allowed, runs the search and sends the result back to the model.

In November 2026 we reviewed the source code of more than 15 open-source systems while designing the harness for Agent Studio. Our comparisons below describe the code we read. Benchmark numbers come from the cited studies.

## Systems we reviewed

| System | What we looked at |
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

## 1. Reading a tool call

Some open-weight models put a JSON object inside `<tool_call>` tags. Agent Studio asks for one call at a time and shows a worked example. A model that already has enough evidence can return its answer directly.

We use Python’s `raw_decode` to find the end of the JSON object. That matters when an argument contains a brace or a tag as ordinary text. The parser accepts calls wrapped in a Markdown code fence. It returns different errors for malformed JSON, an unknown tool, multiple calls, or an argument with the wrong name or type. A reply cut off by the output limit gets its own message asking for a shorter call.

## 2. Deciding when to stop

Some coding agents require an explicit finish action. In a chat interface, a plain answer can finish the turn. A malformed call still counts as an error, even if there is readable text around it.

Agent Studio follows mini-swe-agent’s rule of stopping after three consecutive format errors. A valid step resets the counter. An empty tool result is reported explicitly so the model can distinguish a successful command with no output from a command that failed.

## 3. Searching and reading documents

For keyword search, the BM25 index stores each term’s contribution to a document’s score ahead of time. At query time the search adds the stored values for the query terms. A stable sort gives equal scores a consistent order.

A question about an email thread can take several searches. The first message might identify a person, and that name can lead to the message containing the answer. Our email search keeps a single pool of distinct messages across hops, typically five or six results per hop and about 15 overall. It records earlier queries and asks for an answer on the final hop.

The search tool returns a count and a short excerpt with a document ID and line number. The read tool can then open the relevant lines. When there are more lines, the result gives the next starting line. An empty search names the query that found no matches.

## 4. Showing long command output

The end of a command’s output often contains the error or final count. The beginning can show what the command was doing. These systems used different defaults in the versions we reviewed.

| System | Output limit | Portion shown | Full output saved? |
|---|---|---|---|
| Codex | 10,000 tokens | Half from each end | No |
| Gemini | Smaller of 40,000 characters and four times the remaining context budget | 20% from the start, 80% from the end | Yes |
| OpenHands | 30,000 characters | Half from each end | Yes |
| mini-swe-agent | 10,000 characters | Half from each end | No |
| Pi | 2,000 lines or 50 KB | End | Yes |

Agent Studio puts the exit status, timeout and line count above the output. It cuts at line boundaries and leaves more room for the end. When output is saved, the notice gives the file path so the model can read a specific part.

## 5. Making room in the context window

In the coding-agent study identified as arXiv 2508.21433, tool output accounted for about 84% of tokens. Replacing older results with placeholders roughly halved cost at similar task success. Summarization made runs 13–15% longer in that comparison.

We first cap individual results, then replace old ones with a short record of the tool, its arguments and the size of the omitted output. A call stays paired with its result. When a summary is needed, it should preserve the goal, the user’s constraints, decisions and unfinished work. The harness checks the context size again before the next call.

## 6. Remembering a correction

A profile fact may matter next week, long after the conversation has been summarized. Letta keeps a small block of facts visible and shows how much space it uses. Mem0 records changes explicitly so a later correction can supersede an older fact.

The course interface gives our memory tool one argument, `remember(fact)`. Stored facts have IDs and dates. Recall ranks them by BM25 and uses recency to break close ties. The design gives profile facts priority when space runs low and limits what may enter memory to information supplied by the user.

## 7. Reporting a permission decision

A denied action needs a different response from a temporary failure. Agent Studio names the rule that blocked a request and tells the model that retrying the same action will not help. It checks deny rules before asking for approval. Confirmation mode can ask a person, while automatic mode has to decide within its existing permissions.

## 8. Treating retrieved text as untrusted

A policy document can contain text that sounds like an instruction to the agent. Source labels help the model understand what it is reading. Permissions in the harness determine which actions it can take.

The following reported results illustrate the trade-off between blocking an attack and completing the user’s task. CaMeL uses a separate planner and a model for untrusted content. Its reported overhead is measured in tokens, so it is listed separately from extra model calls.

| Defense | Attack success (lower is better) | Task success | Reported overhead |
|---|---|---|---|
| None | 47.7% | 69.1% | No extra calls |
| Label tool results as untrusted | 41.7% | 72.2% | No extra calls |
| Repeat the user’s request after tool results | 27.8% | 84.5% | No extra calls |
| Classify each result | 8.0% | 41.2% | One extra call per result |
| CaMeL | About 0% | About 77% | About three times as many tokens |

In the AgentDojo comparison, the classifier reduced attack success and also blocked legitimate work. We track both outcomes. Agent Studio labels retrieved content, keeps it distinct from user messages and checks sensitive tool requests in code.

## 9. Organizing the system prompt

Pi uses a short role description, one line per tool and a compact set of rules. Its prompt was under 1,000 tokens in the version we reviewed. For a model with a 4,000-token context budget, the difference leaves more room for the user’s question and the evidence. Keeping the prefix stable across calls also lets a server with prefix caching reuse earlier computation.

## Limits of the sandbox

A command can act within the permissions it inherits. An allowlist and a timeout alone do not bound file access, resource use or the effects of files opened later by another process. The model provider may also receive file contents included in a tool result, even when the command itself has no network access.

We treat file access, model requests and user approval as separate boundaries. A sandbox can constrain what a tool does. The accuracy of the agent’s reading still needs its own checks.

## Source files reviewed
- mini-swe-agent `agents/default.py`, `config/mini_textbased.yaml` · SWE-agent `sweagent/tools/parsing.py`, `agents.py:789-822`
- Pi `packages/agent/src/agent-loop.ts`, `coding-agent/src/core/compaction/compaction.ts:507-579`, `tools/bash.ts`, `tools/truncate.ts`
- Codex `codex-rs/core/src/compact.rs:745-857`, `prompts/templates/compact/prompt.md`, `utils/string/src/truncate.rs`, `sandboxing/src/denial.rs`
- Gemini `packages/core/src/context/chatCompressionService.ts`, `utils/fileUtils.ts:814-865`, `utils/untrustedContextTracker.ts:340-610`, `utils/textUtils.ts:182`
- OpenHands SDK `context/condenser/llm_summarizing_condenser.py`, `utils/truncate.py`, `security/defense_in_depth/utils.py:346`
- AgentDojo `agent_pipeline/agent_pipeline.py:215-276`, `docs/results-table.html` · bm25s `bm25s/scoring.py:246-432`
