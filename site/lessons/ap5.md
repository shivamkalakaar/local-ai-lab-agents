---
summary: This project adds Planner, Expander and web-search components to Archon and ablates each on Humanity's Last Exam and AlpacaEval.
minutes: 13
source: CS329A past project · ARCHON Augmented
slides: https://cs329a.stanford.edu/winter2025projects/archon.pdf
---

## Learning objective
- Trace a question through planning, search, drafting, critique and verification, then ablate one component at a time and compare the results.

# The problem and why it matters

## The project at a glance
- ARCHON Augmented: Planning and Web-Enhanced Components.
- Team: Megan Mou, Sherry Xie, Emily Zhang, Andrew Park (CS329A, Winter 2025).
- Poster title: "Multi-Component ARCHON".
- Sources: the 11-page report and the poster.
- Code: github.com/49emily/cs329a-archon.

## What Archon is
- Archon: a framework that composes inference-time techniques into a pipeline of model calls.
- Inference-time technique: a method that spends additional compute at answer time (sampling, critique, fusion) instead of training.
- Premise: a combination of several LLMs and techniques can outperform any single one.
- Archon selects a configuration for each benchmark by search.

## Four gaps identified
- Only seven building blocks; room for additional components.
- No web search or tool use.
- The query category is fixed in advance; no per-query adaptation.
- Strong results relied on models of about 70B parameters; small open models were untested.

## Research question
- Whether additional inference-time components improve Archon for both closed-source and open-source models.
- Summary of the findings:
  - The value of the Expander depends on the benchmark.
  - The new components let open models rival closed ones.
  - Web search improves instruction following.
  - Reasoning remains difficult.

# Background they build on

## Archon (Saad-Falcon et al., 2024)
| Block | Function |
|---|---|
| Generator | Produces candidate answers |
| Fuser | Merges candidates into one answer |
| Critic | Lists each candidate's strengths and flaws |
| Ranker | Orders candidates, best first |
| Verifier | Checks that the answer is supported |
| Unit Test Generator | Writes tests for a coding answer |
| Unit Test Evaluator | Runs answers against those tests |

- Blocks are stacked in layers.
- ITAS (inference-time architecture search): search over stacks and their hyperparameters.
- Archon's own limitations section describes adding new techniques as "a promising avenue".

## Archon's instruction-following stack (poster Figure 1)
```
Prompt → Generator (n=10 samples) → Critic → Ranker → Fuser → Output
```
- In the all-source version from the Archon paper, every block uses Claude 3.5 Sonnet.

## Related work
| Work | Idea | Role in this project |
|---|---|---|
| Mixture-of-Agents, LLM-Blender | Combine many LLMs at answer time | Precursors of Archon; narrower scope |
| ReAct (Yao et al., 2023) | Interleave reasoning and actions | Motivated a dedicated planning layer |
| Toolformer (Schick et al., 2023) | Models learn to call tools | Motivated the web search block |
| "LLMs still can't plan" (Valmeekam et al., 2024) | Planning is hard even for o1 | Reason to expect the planner to matter most |

## The two benchmarks
| Benchmark | What it tests | Scoring |
|---|---|---|
| Humanity's Last Exam (HLE) | Frontier academic knowledge and reasoning; 2,700 questions, 100+ subjects | Accuracy |
| AlpacaEval | Following real-world instructions | Win rate vs. a strong reference model, judged automatically |

- The project used 500 HLE questions because of compute limits. Frontier models remain far from solving HLE.
- LC (length-controlled) win rate: corrects for the judge's bias toward longer answers.

# The method, step by step

## Three new blocks (Figure 1)
| Block | Position | Function |
|---|---|---|
| Planner | First | Rephrases the request and writes a step-by-step plan; the plan is prepended to later inputs |
| Web Search Tool Call | After the Planner, before the Generator | Writes q queries from the plan; the top 10 Google results per query become context |
| Expander | After each Generator | Adds context, detail or clarification so that Critics and Rankers can judge |

- The web search block was inspired by the course's Homework 2.

## The full pipeline (poster Figure 2, ablation 3)
```
Planner → Web Search Tool Call (queries=5) → Generator (n=10) → Expander → Critic → Ranker → Fuser
```
- The poster specifies 5 queries; the report states only q.

## The Planner prompt (A.1.1)
- System: "You are an expert at planning and reasoning given a user query."
- Step 1: "Summarize what the user is asking in a clearer way."
- Step 2: "Provide a step-by-step reasoning process on what you need to do in order to fully answer the user query."
- Authors' hypothesis: the planner would matter most, since reasoning is crucial yet difficult.

## The Expander prompt (A.1.2)
- "Only add information that is directly relevant to the original response."
- "Maintain factual accuracy and consistency with the original."
- "Focus on adding valuable context that enhances understanding."
- "Keep additions clear and well-structured."
- "Do not contradict or modify the original content."

## The search prompts (A.2)
- Query generation: given the query and the step-by-step analysis, "output {num_searches} search queries", comma-separated, with no other text.
- Answer generation: "Use these search results to improve your answer to the user's query".

## Components considered and rejected
- Rewriter, summarizer, debugger.
- Rejected as too similar to existing blocks (especially the verifier), or too costly for a small gain.

## The ablations
- 1. Planner + base Archon.
- 2. Planner + Expander + base Archon.
- 3. Planner + Tool Call + Expander + base Archon.
- Each is compared with base Archon.
- Two questions: which components contribute most, and how they change open vs. closed models.

# Setup

## Two model configurations (Section 4.3)
| Config | Generation | Critic | Ranker | Fuser |
|---|---|---|---|---|
| Closed-source | GPT-4o | Qwen2-72B-Instruct | GPT-4o | Qwen2-72B-Instruct |
| Open-source | Ensemble (below) | Qwen2-72B-Instruct | Qwen2-72B-Instruct | Qwen2-72B-Instruct |

- Open ensemble (as listed in the text): Qwen2-72B-Instruct, DeepSeek R1 Distill, WizardLM-2 8x22B, QwQ-32B, LLaMA-3 70B Chat, Mixtral 8x22B.
- The appendix diagram lists 7 generator models (Qwen2 appears twice).

## What the appendix diagrams show (A.3)
| Setup | Diagram |
|---|---|
| archon-closed | generator gpt-4o, critic Qwen2, ranker gpt-4o, fuser Qwen2 |
| planner-archon-closed | every block gpt-4o |
| planner-expander-archon-mixed | planner Qwen2.5, 7-model generator, rest Qwen2 |
| planner-toolcall-expander-archon-mixed | planner Qwen2.5; tools, generator, expander, ranker gpt-4o; critic and fuser Qwen2 |

- Consequently, the "mixed" setup with search consists mostly of GPT-4o, not open models.
- A query-adaptive design (Figure 10) is diagrammed, but no results are reported.

# Results

## HLE results (Figure 2 table)
| Architecture | Closed source | Open source |
|---|---|---|
| ARCHON | 3.3% (15/453) | 3.3% (15/453) |
| Planner + ARCHON | 3.3% (15/453) | 2.6% (12/453) |
| Planner + Expander + ARCHON | 4.2% (19/453) | 3.8% (17/453) |
| Planner + Tool Call + Expander + ARCHON | 3.3% (15/453) | 2.9% (13/453) |

- Zero-shot GPT-4o: 3.1% (red line in Figure 4).
- 453 of the 500 questions were scored; the report does not state why.

## Interpretation of the HLE table
- Best: Planner + Expander, closed, 4.2%: 4 more correct answers than base Archon.
- Open version of the same configuration: 3.8%.
- Adding search lowered both: to 3.3% (closed) and 2.9% (open).
- Reported cause: retrieved pages were often off-topic or contained unrelated text, which confused the models.
- All differences amount to a few questions out of 453 and are likely within noise.

## AlpacaEval LC results (Figure 3 table)
| Architecture | Closed source | Mixed source |
|---|---|---|
| ARCHON | 67.73% | 57.01% |
| Planner + ARCHON | 69.62% | 67.06% |
| Planner + Expander + ARCHON | 66.01% | 68.30% |
| Planner + Tool Call + Expander + ARCHON | 73.40% | 73.92% |

- GPT-4o reference line on the poster chart: 57.5%.
- The poster chart labels the second column "Open Source Models".

## Interpretation of the AlpacaEval table
- Planner: +10.05 points for mixed (57.01 → 67.06), +1.89 for closed.
- Mixed began more than 10 points below closed; with all components it finishes slightly above (73.92% vs. 73.40%).
- Expander: reduced the closed score (69.62 → 66.01), improved the mixed score (67.06 → 68.30).
- Full configuration with search: highest in both columns, above 70%.

## Caveat: fairness of the "open rivals closed" claim
- The best "mixed" row (73.92%) uses GPT-4o for tools, generation, expansion and ranking (appendix Figure 9).
- It is therefore not an open-model result.
- Stronger evidence: Planner + ARCHON raised the mixed setup from 57.01% to 67.06%.
  - Its diagram adds only a Qwen2.5 planner to the open ensemble, so this comparison is controlled.
- Closed "Planner + ARCHON" also switches the critic and fuser to gpt-4o, so it changes two factors at once.

# Analysis and discussion

## Authors' conclusions (Section 6)
- Planner: consistently improves the structure of answers.
- Expander: limited effect on AlpacaEval because length control rewards short answers; helped on HLE through longer reasoning.
- Tool Call: raised AlpacaEval above 70%, beyond every original Archon setup.
- Planner and Tool Call enabled open models to match closed ones on instruction following and retrieval.
- Component value depends on the benchmark; the stack should be tailored to the task.

## Divergent effect of search on the two benchmarks
| AlpacaEval | HLE |
|---|---|
| Real-world requests; external facts help | Deep reasoning rather than lookup |
| Search grounded answers and increased their relevance | Pages off-topic or cluttered |
| Score increased | Score decreased |

- Nonetheless, OpenAI's Deep Research reached 26.6% on HLE, which suggests that iterative plan-and-search loops may help.

## Reasoning remains the bottleneck
- Expander gains on HLE were too small to overcome reasoning limitations.
- Adding search did not improve HLE scores.
- Proposed next steps: hierarchical planning, multi-step verification, process reward models.

# Limitations and future work

## Limitations
- Stated by the authors: reasoning remains difficult; search noise on HLE.
- Our observations:
  - One run per setup; HLE differences are 2–4 questions.
  - Configurations change more than one block at a time (see appendix diagrams).
  - The "mixed" setup with search is mostly GPT-4o.
  - No cost or call counts are reported.

## Stated future work
- Query-adaptive planner: construct an entire Archon stack per prompt.
- Additional tool calls: external APIs and specialized databases.
- Early stopping: fewer calls at equal quality.
- Model size: whether these components compensate for smaller models (e.g., 7B).
- Stronger reasoning methods, such as process reward models.

# Our smaller Colab rebuild

## What we change
| Paper | Our rebuild |
|---|---|
| Google search over the real web | BM25 over 16 local pages |
| HLE and AlpacaEval | 6 questions about fictional towns (search is required) |
| ~70B models and GPT-4o | Generators: llama3.1:8b, llama3.1:8b, llama3.2:3b |
| Planner, Expander, Search | Planner and Search; Expander omitted to reduce calls |
| Closed vs. open configs | One local configuration; four setups with known call counts |

- BM25: a keyword-based ranking function; rare words receive more weight, long pages less.

## Our small web
- 8 fictional towns, each with founding year, population, river, bridge and bridge year.
- 3 decoy pages: "New ..." towns with different numbers.
- 5 clutter pages: travel blogs with filler text.
- 6 questions; most require two pages, some require arithmetic.
- No model can know these facts in advance, so the contribution of search is isolated.

## BM25 scoring, in one line
- `score = Σ_words IDF(w) · tf·(k1+1) / (tf + k1·(1 − b + b·len/avglen))`.
- IDF: inverse document frequency; rare words receive more weight.
- tf: term frequency, the number of occurrences of the word on the page.
- k1 = 1.5: limits the contribution of repeated terms.
- b = 0.75: length normalization; penalizes long pages.

## The pipeline
```
question → Planner (plan + search queries) → Web search (BM25) → 3 Generators (8B, 8B, 3B)
         → Critic + Ranker → Fuser → Verifier → answer          (7 model calls)
```
- Planner: up to 3 queries, one per required fact.
- BM25: top 3 pages per query.
- A single call critiques and ranks all three candidates.
- Fuser: produces one answer from the top two.
- If the Verifier returns "not supported", the system falls back to the top-ranked candidate.

## Four setups, compared
| Setup | Calls per question |
|---|---|
| Single call, no search | 1 |
| Single call + search (RAG) | 1 |
| Planner + search + 1 generator | 2 |
| Full pipeline | 7 |

- RAG: retrieval-augmented generation; retrieve pages, then answer.
- If the 2-call setup matches the 7-call setup, the 2-call setup is preferred.

## Reference solutions: three low-cost ablations
- Stop after the ranker: if accuracy matches the full pipeline, the fuser and verifier add cost without value.
- Score each generator alone and the best-of-3 oracle, to test whether the ensemble outperforms its best member.
- Noisier web: add "Old ..." and "Upper ..." decoys and test whether search begins to hurt, as on HLE.

# How this applies to us

## Search over the firm's own files
- Contract review requires external facts: past deals, precedent memos, the playbook.
- Search runs over the firm's own documents, on the firm's machine.
- No pages leave the building, and no web noise enters.

## How irrelevant search results affect an answer
| Search returns the correct page | Search returns a look-alike |
|---|---|
| "Acme Holdings MSA: liability cap 12 months of fees" | "Acme Holdings UK MSA: cap 24 months" |
| Correct check against the playbook | Incorrect flag, stated with confidence |

- Test search with look-alike names before relying on it.

## Begin with low-cost components
- A planner costs one call and helped weaker models most.
- Add generators, critics and fusers only if an ablation shows a net benefit.
- Report calls per question alongside accuracy.

## Common mistakes
- Assuming search always helps → inspect what it returns; on HLE it reduced accuracy.
- Adding components without testing → the Expander helped in one setup and hurt in another; ablate.
- Ranking systems on a difference of four questions out of 453 → estimate the uncertainty first.
- Changing two factors at once → swap one block or one model per ablation.
- Ignoring cost → 7 calls per question; compare with the 2-call setup.

## Check your understanding
**Q: Why did web search hurt on Humanity's Last Exam?**
A: The search returned off-topic pages, which added text to the prompt without supplying the evidence the question required.

**Q: What does the Planner add to the pipeline?**
A: It rephrases the question and writes a plan and search queries. Every later block receives that plan.

**Q: How much did the Planner alone improve the mixed setup on AlpacaEval?**
A: From 57.01% to 67.06%, about 10 points (Figure 3 table).

**Q: Why is "open models rival closed" weaker than it appears?**
A: The best "mixed" setup uses GPT-4o for tools, generation, expansion and ranking, according to the appendix diagram.

**Q: Why did the Expander help on HLE but not on AlpacaEval?**
A: AlpacaEval's length control rewards short answers; on HLE the additional detail improved reasoning slightly.

**Q: Why does the notebook use questions about fictional towns?**
A: No model can know the answers, so search is required and its contribution is directly measurable.

## Try it in Colab
- Compare the four setups: accuracy alongside calls per question.
- Inspect the retrieved page lists for "New ..." decoys.
- In the reference solutions, compare "rank only" with the full pipeline, then test a noisier web.
