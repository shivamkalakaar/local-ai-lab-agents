---
summary: This project compares agents designed by meta-agents under three context strategies with hand-written agents and estimates the query volume needed to recover the design cost.
minutes: 16
source: CS329A past project · Towards Effective Meta-Agents
slides: https://cs329a.stanford.edu/winter2025projects/batu.pdf
---

## Learning objective
- Conduct a small agent-design experiment, quantify the behavioral similarity of the candidate agents, and compute the break-even number of queries.

# The problem and why it matters

## The project at a glance
- Course title: "Towards Effective Meta-Agents: Designing Agents that Design Agents".
- Report title: "Inefficiencies of Meta Agents for Agent Design".
- Poster title: "Exploring Two Open Questions in Meta-Agent Design" (an earlier stage of the project).
- Authors: Batu El, Mert Yuksekgonul, James Zou (Stanford).
- Sources: the 10-page report and the poster.

## Motivation for automated agent design
- Agentic systems are now applied to research, financial services and task automation.
- Until recently, researchers designed them by hand, encoding their domain knowledge.
- The Bitter Lesson (Sutton, 2019): hand-designed solutions are eventually replaced by methods that scale with search and learning.
- Recent work therefore assigns agent design to a meta-agent.
- Meta-agent: an agent that writes new agents.

## The sample–evaluate–iterate loop (Figure 1)
- The meta-agent samples a new agent.
- The agent is evaluated on training questions.
- The agent is added to an archive.
- The next sample is conditioned on (part of) the archive.
- Archive: all designs produced so far, with their scores.

## Three research questions
| Question | Short name |
|---|---|
| Does the meta-agent learn from earlier designs? | Meta-learning |
| Are the designs sufficiently different to combine per question? | Diversity and complementarity |
| Is the design cost ever recovered? | Economic viability |

## Summary of the three findings
- Showing all past agents (the ADAS setting) performs worse than showing none of them.
  - An evolutionary context (the best designs as "parents") performs better.
- Designed agents behave similarly, which limits combining them; similarity is highest with evolutionary context.
- Designing is cheaper than using a hand-made agent only on two datasets, and only beyond about 15,000 queries.

# Background they build on

## ADAS: the main reference (Hu et al., 2024)
- ADAS: Automated Design of Agentic Systems.
- Searches for agents in code space: each agent is a Python program.
- A meta-agent writes the next agent after observing all earlier ones.
- The report tests ADAS's assumption that the meta-agent learns from this history.

## Other meta-agent work
| Approach | Design mechanism |
|---|---|
| MAS-GPT, ScoreFlow | Train a model to generate a multi-agent system per query |
| AgentSquare, Archon | Recombine fixed modules to search the design space |
| AutoFlow, Weak-for-Strong, ADAS | Sample–evaluate–iterate with a meta-agent |
| Multi-agent Supernet, Flow, AFlow | Other automated workflow designers |

- Recursive self-improvement: STOP, Promptbreeder and Gödel Agent refine their own prompts or code.
- Cost-of-pass (Erol et al., 2025): the cost of producing one correct answer; the basis of the report's cost analysis.

## Setup definitions (Section 3)
- Agent f_i: a program that takes a question and calls a language model to answer it.
- Score vector s_i = eval(f_i, D_train): one score per training question.
- Archive A: designed agents and their score vectors; initialized with the initial library F.
- Π: the language model that samples a new design.
- φ: the curation step; selects the part of the archive the meta-agent sees.
- Each new design is revised for format and debugged with execution feedback.

## Algorithm 1 in words
- Initialization: A = the initial agents and their scores.
- For t = 1 … T:
  - Â = φ(A): select the context.
  - f_t ~ Π(· | Â): sample a new agent, then revise and debug it.
  - s_t = eval(f_t): score it on the training questions.
  - Add (f_t, s_t) to A.

# The method, step by step

## Three ways to choose the context (φ)
| Strategy | Context shown to the meta-agent |
|---|---|
| Cumulative (φ_C, as in ADAS) | All past agents |
| Parallel (φ_P) | Only the 7 initial agents; each new sample is independent |
| Evolutionary (φ_E) | The 7 highest-scoring agents so far ("parents", top-k) |

## The initial library (A.1)
| Agent | Function |
|---|---|
| Chain-of-Thought | Reasons before answering |
| Majority Voting | Selects the most common of several answers |
| Refinement from Feedback | Revises the answer using self-feedback |
| LLM Debate | Several model instances argue |
| Quality-Diversity | Generates diverse answers and combines them |
| Routing | Routes the task to a model prompted as the relevant expert |
| Step-back | Recalls the relevant principles first, then answers |

- Same library as ADAS.

## Tasks and models (A.2)
| Dataset | Skill | Train | Test | Metric |
|---|---|---|---|---|
| MGSM | Multilingual grade-school math | 128 | 200 | Accuracy |
| DROP | Reading comprehension with arithmetic | 128 | 200 | F1 |
| MMLU | Multi-subject problem solving | 128 | 200 | Accuracy |
| GPQA | Graduate-level science | 32 (each run 5×) | 160 | Accuracy |

- Meta-agent: gpt-4o. Agents run on gpt-3.5, as in ADAS.
- T = 30 iterations. All results are averaged over 3 runs.

## Measuring diversity
- Score matrix S (Figure 6): one row per agent, containing its score vector.
  - White cell = correct, black = incorrect, gray = partial credit (DROP F1, GPQA repeats).
- Each row serves as the agent's "embedding" with respect to the questions.
- Cosine similarity matrix C: entry (i, j) = cosine(s_i, s_j).
- Values near 1: the two agents solve the same questions.
- Coverage: share of questions answered correctly by at least one designed agent.

## Measuring cost
- Total cost of a designed agent: `C0 + n · Cj`.
- C0: fixed design cost; all sampling (line 6) plus evaluation of each design on the training set (line 7).
- Cj: inference cost per query after deployment.
- n: number of queries served.
- Hand-made agents have C0 = 0.
- Break-even: the n at which cost per correct answer falls below that of the best initial agent.

# Results

## Table 1: best agent's training score
| Dataset | Cumulative | Parallel | Evolutionary |
|---|---|---|---|
| DROP | 71.4 (2.0) | 72.5 (4.2) | 74.4 (3.2) |
| MGSM | 41.4 (6.2) | 56.2 (10.5) | 56.5 (4.7) |
| MMLU | 74.7 (2.0) | 76.3 (1.6) | 76.6 (2.7) |
| GPQA | 32.3 (2.6) | 35.2 (2.8) | 33.8 (2.2) |
| Avg. | 55.0 | 60.0 | 60.3 |

- Parentheses: standard deviation over 3 runs.

## Table 1: average of the top 5, 10, 15 agents (train)
| Top-k average | Cumulative | Parallel | Evolutionary |
|---|---|---|---|
| Best-5 | 50.0 | 55.9 | 57.0 |
| Best-10 | 46.7 | 53.2 | 54.8 |
| Best-15 | 44.0 | 51.2 | 53.1 |

- Averages over the four datasets.
- The evolutionary advantage grows with k: its entire top set is stronger.
- MGSM Best-15: 22.4 (cumulative) vs. 39.8 (parallel) vs. 42.7 (evolutionary).

## Table 1: test score of the best-on-train agent
| Dataset | Initial | Cumulative | Parallel | Evolutionary |
|---|---|---|---|---|
| DROP | 64.8 (1.3) | 71.9 (3.2) | 72.6 (7.8) | 73.2 (5.1) |
| MGSM | 38.4 (2.8) | 41.2 (4.8) | 51.8 (7.6) | 53.5 (2.0) |
| MMLU | 62.8 (2.3) | 66.2 (4.2) | 67.8 (0.8) | 65.8 (3.3) |
| GPQA | 30.0 (2.4) | 29.7 (2.7) | 31.3 (0.0) | 28.5 (3.1) |
| Avg. | 49.0 | 52.2 | 55.9 | 55.2 |

- Initial: the best initial agent, selected by training score.

## Finding 1: no benefit from design history (Section 4.1)
- Cumulative context did not outperform parallel context.
- ADAS-style meta-agents therefore derive limited benefit from past designs.
- They perform worse than a baseline that ignores past designs entirely.
- Evolutionary context improves performance: the report states "up to a +10% gain" over cumulative on MGSM (Table 1 training best: 41.4 → 56.5).
- Implication: include only high-quality past designs in the context.

## Training curves (Figure 11)
- Training score of each designed agent over the 30 iterations.
- A dotted red line marks the best initial agent.
- Most designed agents lie near that line and rarely far above it.
- Frequent drops to near 0: designs that failed outright.
- No strategy shows a clear upward trend across iterations.

## Finding 2: diversity (Figure 2)
- Histograms of each agent's average similarity to all other agents, per dataset.
- Evolutionary: generally the highest similarity (least diverse).
- Cumulative: the lowest similarity overall.
- Parallel: scores comparable to evolutionary, with slightly higher diversity.
- GPQA: parallel yields agents that are both stronger and more diverse.
- Trade-off: exploitation (evolutionary) vs. exploration (parallel).

## Coverage (Table 2)
| Strategy | DROP | MGSM | MMLU | GPQA | Avg. |
|---|---|---|---|---|---|
| Cumulative | 96.6 | 89.1 | 99.2 | 91.9 | 94.2 |
| Parallel | 96.0 | 95.3 | 97.7 | 94.4 | 95.9 |
| Evolutionary | 93.6 | 93.0 | 99.2 | 91.9 | 94.4 |

- Computed over all 90 agents designed across 3 runs.
- Parallel: highest coverage, i.e., the most effective exploration.
- Coverage is the upper bound for a perfect per-question selector; the best single agents score well below it.

## Finding 3: cost per query (Figure 3)
- Average inference cost per test query: Cumulative > Evolutionary > Parallel > Initial.
- The same order holds on all four datasets.
- Best agents only (Figure 5): parallel again yields the cheapest designed agent.
- Every designed group remains more costly than the initial library.

## Design cost over time (Figure 12)
- Cost of designing the next agent, per iteration.
- Parallel and evolutionary: stable.
- Cumulative: grows linearly, because the context lengthens with every iteration.
- Each bar is divided into sampling, reflection and debugging; reflection is the largest component.
- Debugging produces spikes when a design fails to execute.

## Break-even (Figure 4)
- Questions solved (solid) and attempted (dashed), plotted against dollars spent.
- x-intercept: the fixed cost C0 (0 for the initial agent). Slope: cost per attempt or per solution.
- Break-even: the point where the red solid line (initial) crosses another solid line.
- Result: about n = 15,000 queries, only for DROP and MMLU with parallel context.
- For all other dataset and strategy combinations, the estimated per-query savings did not cover the design cost.

# The poster: an earlier version

## Research questions on the poster
- 1. Reduce the accumulation of errors and cost while still learning from past attempts → Dynamic Context Management (DCM).
- 2. Agent selection, analogous to model selection in ML → Retrieval Augmented Routing (RADAR).
- Also: Simple Abstractions (SA), a 17-line agent interface in place of ADAS's 172 lines.
- Seed agents: Chain-of-Thought, Majority Voting, Feedback and Revision, Routing, Task Decomposition.
- A bar chart shows design cost per iteration (sampling, reflection, debugging) increasing over 30 iterations.

## Poster: simpler abstractions help
| Dataset | ADAS abstractions (172 lines) | Simple abstractions (17 lines) |
|---|---|---|
| MGSM | LLM Debate 47.7 ± 4.3 | LLM Debate 55.47 ± 4.3 |
| MMLU | LLM Debate 72.7 ± 3.9 | Chain of Thought 75.0 ± 3.7 |
| DROP | Self-Quality-Diversity 67.2 ± 1.2 | Majority Vote 73.93 ± 3.6 |

- Test accuracy (± std) of the best initial agent (poster Table 2).

## Poster: dynamic context management
| Dataset | CoT | ADAS | DCM | SA + DCM |
|---|---|---|---|---|
| MGSM | 35.9 ± 4.1 | 57.0 ± 4.3 | 66.4 ± 4.1 | 70.3 ± 3.9 |
| MMLU | 64.8 ± 4.1 | 74.2 ± 3.7 | 75.0 ± 3.7 | 75.0 ± 3.7 |
| DROP | 63.5 ± 1.0 | 67.2 ± 1.2 | 74.0 ± 1.2 | 75.3 ± 3.5 |

- Curves: with cumulative context, fitness peaks once and then collapses (DROP) or declines (MMLU).
- With DCM, fitness remains higher and trends upward.

## Poster: selected on train vs. selected on test
| Dataset | Initial (train / test) | ADAS (train / test) | DCM (train / test) |
|---|---|---|---|
| MGSM | 47.7 / 47.7 | 48.4 / 57.0 | 64.8 / 66.4 |
| MMLU | 65.6 / 72.7 | 65.6 / 74.2 | 65.6 / 75.0 |
| DROP | 67.2 / 67.2 | 64.5 / 67.2 | 74.0 / 74.0 |

- "Selected on training" vs. "selected on test": selecting the agent by test score inflates the results.
- CoT baseline: 35.9 / 64.8 / 63.5.

## Poster: routing (RADAR)
| Dataset | CoT | ADAS | SA + DCM | SA + DCM + RADAR |
|---|---|---|---|---|
| MGSM | 35.9 ± 4.1 | 48.4 ± 4.3 | 63.28 ± 4.1 | 71.09 ± 3.9 |
| DROP | 63.5 ± 1.0 | 64.5 ± 1.0 | 67.68 ± 3.85 | 64.57 ± 3.9 |

- Routing improved MGSM and slightly reduced DROP.
- Pie charts: on DROP the router selected mostly one agent; on MGSM it distributed queries across several debate variants.
- The final report dropped DCM and RADAR and focused on the three inefficiencies.

# Limitations and future work

## Stated limitations
- Scope: sample–evaluate–iterate meta-agents only.
- Metrics: accuracy and F1; these may not suit domains that require consistency.
- The cost analysis applies to domains with strong verifiers.
- Cosine similarity favors agents that succeed on the same questions.
  - Strong agents appear similar; agents that always fail appear unrelated.
  - Robustness check with Hamming distance: similar trends (Figures 9, 10).

## Noise in meta-evaluation
- Five sources of randomness:
  - Randomness in LM outputs.
  - Errors compounding within an agent's chain.
  - The meta-agent's own sampling.
  - Noisy scores for designed agents, which steer later choices.
  - Divergence of entire trajectories.
- Reliable conclusions require many runs; the budget allowed 3.

## Safety
- Meta-agents generate and execute complex code without human review.
- Such systems are difficult to audit or control before deployment.

# Our smaller Colab rebuild

## What we change
| Paper | Our rebuild |
|---|---|
| Model writes agent code | Design = data: system prompt + 1 of 4 fixed procedures; no model-written code runs |
| gpt-4o designs, gpt-3.5 runs | llama3.1:8b designs, llama3.2:3b runs |
| 7 starting agents, 30 iterations | 3 starting agents, 3 iterations, evolutionary context (top 3) |
| 4 benchmarks, 128 train / 200 test | 6 kinds of checkable puzzles, 6 train / 4 test |
| Dollars | Tokens ≈ characters / 4 |

- Procedures: direct, think_step_by_step, solve_then_check, plan_then_solve.
- Initial library: Direct, Chain-of-Thought, Self-Refine.

## Our six puzzle kinds
| Kind | Example |
|---|---|
| count | How many times does 'r' appear in 'strawberry'? |
| reverse | Write 'balloon' backwards |
| sort | Sort six numbers |
| weekday | Today is Monday; what day in 23 days? |
| math | Crates of bottles, some sold; how many left? |
| compare | Which is larger: 3.45 or 3.9? |

- Mixed puzzle kinds allow designs to specialize.

## Break-even in code
```python
C0 = sum(tok(a["chars"] + a.get("meta_chars", 0)) for a in designed)
c_init, c_new = tok(test_init["chars"]) / len(TEST), tok(test_new["chars"]) / len(TEST)
p_init, p_new = max(test_init["score"], 1e-9), max(test_new["score"], 1e-9)
gap = c_init / p_init - c_new / p_new
breakeven = C0 / (p_new * gap) if gap > 0 and best_new is not best_init else float("inf")
```
- Line 1: C0 = designer prompts + evaluation of every new design; `tok` ≈ characters / 4.
- Line 2: tokens per question, initial agent vs. designed agent.
- Line 3: test accuracy; the small constant prevents division by zero.
- Line 4: difference in cost per correct answer.
- Line 5: queries required to recover C0; no gap → never.

## One call vs. two calls
| Starting agent | Designed agent |
|---|---|
| "Direct": 1 call per question | "solve_then_check": 2 calls per question |
| C0 = 0 | C0 = all design and testing |
| Lower accuracy | Often higher accuracy |

- Two calls double the per-query cost, so break-even may be "never".

## Reference solutions: three experiments
- Parallel context (RUN_LONG): best score and mean similarity, compared with evolutionary context.
- Per-kind router: selects the best agent per puzzle kind; compared with the best single agent and with coverage.
  - With one task per kind, this amounts to "choosing on the test set", the poster's warning.
- 10× designer price: only the meta-agent component of C0 increases.

# How this applies to us

## Whether a firm should build an agent designer
- Proposal: a system that continually designs better contract-review agents.
- Local models reduce the price per call, not the number of calls.
- Compute break-even first: break-even = C0 / (accuracy × gap in cost per correct answer).

## A worked break-even estimate
| Input | Example |
|---|---|
| Break-even | 15,000 clauses (the paper's best case) |
| Firm volume | 500 clauses a month |
| Payback period | 30 months |

- This is the best case; on two of four datasets, break-even was "never".

## Recommendations if a designer is built
- Show the designer the best few designs, not the full archive.
- Hold out test clauses; select the agent on training data only.
- Repeat runs before accepting a winning design.
- Represent designs as data (prompt + fixed procedure) so that no model-written code runs on the firm's machine.

## Common mistakes
- Omitting the cost analysis → compute break-even first.
- Showing the designer the full archive → show only the best few designs.
- Expecting a large "best agent per question" gain → designs overlap; increase diversity.
- Selecting the winner by test score → select on train, report test.
- Relying on a single run → meta-evaluation is noisy; average several runs.

## Check your understanding
**Q: Which context strategy did ADAS use, and how did it compare?**
A: Cumulative context, which shows all past agents. Its best agent scored 55.0 on train, below parallel (60.0) and evolutionary (60.3) (Table 1).

**Q: What do C0 and Cj denote in the cost formula?**
A: C0 is the one-time cost of designing the agent. Cj is the cost per query after deployment.

**Q: When did a designed agent recover its design cost?**
A: The study estimated break-even at about 15,000 queries on MMLU and DROP with parallel context. The other combinations did not break even under its cost assumptions.

**Q: Which strategy produced the least diverse agents?**
A: Evolutionary context: its agents had the highest similarity. Parallel context had the highest coverage (95.9%).

**Q: What does coverage measure?**
A: The share of questions solved by at least one agent. It is the upper bound for a perfect per-question router.

**Q: Why does cumulative design cost grow over time?**
A: Its context holds every past agent, so each new prompt is longer (Figure 12).

**Q: Why is a single meta-agent run insufficient evidence?**
A: Randomness enters at five levels, from model outputs to entire design trajectories. The paper averaged 3 runs.

## Try it in Colab
- Evaluate the 3 starting agents, then let the meta-agent design 3 more; compare train and test scores.
- Inspect the correct/incorrect table, mean similarity and coverage.
- Inspect the break-even line; then apply the 10x designer price in the reference solutions.
