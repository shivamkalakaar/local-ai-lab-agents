---
summary: PRIME applies Monte Carlo tree search to select a reasoning technique per subgoal; we compare it with a retry baseline under an equal call budget.
minutes: 15
source: CS329A past project · PRIME
slides: https://cs329a.stanford.edu/winter2025projects/prime.pdf
---

## Learning objective
- Trace how tree search selects its next move, and compare the outcome with a simpler solver given the same number of calls.

# The problem and why it matters

## The project at a glance
- PRIME: Planning with Reflective, Iterative, Multi-agentic Exploration.
- Report authors: Chelsea Zou, Samuel Liu, Jui Khankari.
- Poster authors: Chelsea Zou, Jui Khankari, Miriam Cheng.
- CS329A, Winter 2025. Sources: the 7-page report and the poster.

## Top-down planning is unsolved
- A goal admits many paths, so the number of candidate plans grows combinatorially.
- Most research instead searches step by step, bottom-up.
- Techniques that aid multi-step reasoning: reflexion, debate, voting, self-feedback.
- Applied in isolation, they are used "ad hoc":
  - No principled criterion for matching a technique to a problem.
  - Weak signals about whether a step advances toward the goal.

## One technique everywhere vs. one technique per step
| Fixed strategy | PRIME |
|---|---|
| Reflect on every step | Easy step: solve once |
| Equal effort on easy and hard steps | Hard step: reflect, debate, or drill down |
| No learning across tasks | Records which technique succeeded |

## Core idea
- Each reasoning technique is treated as an "option", and MCTS searches over the options.
- Option: a reusable sub-policy from reinforcement learning (RL); here, one reasoning technique.
- Hypothesis: per-subtask selection of techniques outperforms unguided mixing, particularly for small models with small budgets.
- Main claim: a structured, learnable method for combining techniques in place of trial and error.

# Background they build on

## Option discovery (Wan and Sutton, 2022)
- A new RL objective that accelerates planning.
- At each step, the agent selects from a reduced, higher-quality subset of actions ("options") rather than from every primitive action.
- Reported improvement in planning speed in four-room grid worlds.
- PRIME adopts the idea: search for the best reflective tool at each subgoal.

## Chain-of-thought and ReAct
| Method | Mechanism | Gap |
|---|---|---|
| Chain-of-Thought (Wei et al., 2022) | Writes intermediate steps before the answer | No acting, no search |
| ReAct (Yao et al., 2023) | Interleaves reasoning with actions in an environment | No structured search |

- CoT improved math, commonsense and symbolic reasoning.
- ReAct outperformed CoT on question answering and web navigation.

## LATS: tree search for agents (Zhou et al., 2024)
- LATS: Language Agent Tree Search.
- Combines MCTS, self-reflection and external feedback.
- Explores several reasoning paths, backtracks and refines.
- PRIME's critique:
  - LATS selects reasoning strategies by fixed heuristics.
  - It does not decompose problems into reusable subtasks.
- PRIME extends LATS: the reflective strategy is chosen per state rather than once for all states.

## MCTS in four moves
- MCTS (Monte Carlo Tree Search): grows a tree of choices and allocates more trials to branches with higher observed reward.
- Select: descend by a score that combines "worked before" (past reward) and "rarely tried" (few visits).
- Expand: add child nodes (here, subgoals).
- Evaluate: score the new node (with a checker or a model's judgment).
- Backpropagate: propagate the result upward to update the parents' values.

## The three benchmarks
| Benchmark | Agent's task | Type |
|---|---|---|
| PlanBench (Valmeekam et al., 2022) | Write a plan in a block-style world with given action rules | Sequential decisions |
| WebShop (Yao et al., 2022) | Search and click in a store to buy an item that fits a request | Real-world decisions |
| Game of 24 (Yao et al., 2023) | Combine 4 numbers with + − × ÷ to make 24 | Pure reasoning |

- WebShop: 1.18 million real products, 12,000 human-written instructions.
- WebShop success: fraction of tasks in which the chosen item meets every criterion.

# The method, step by step

## Planning framework (Figure 1)
- Root: "Problem". Three subgoal children: 1, 2, 3.
- Node 1 → "Backtrack"; its child 4 is crossed out.
- Node 2 → "Drill down" → node 5 "Solve", score 7.
- Node 3 → "Drill down" → 6 → 7 (drill down) → 8 "Solve", score 10.
- "Best path is 3 → 6 → 7 → 8!"
- At each node, a self-reflective agent uses "the best tool to determine the next action".

## Step 1: planning decomposition
- A language model generates N plausible, actionable subgoals.
- Jointly, the subgoals should reach the final goal.
- They become the child nodes of a new tree.
- At each node, the planner inspects its state, selects a reflection tool and selects one of three actions.
- Tools: self-reflection, self-refinement, debate.

## Step 2: three actions at each node
| Action | Condition | Effect |
|---|---|---|
| Drill down | Subgoal too broad or vague | Split into finer subgoals, until atomic |
| Solve | Node is a base case (a leaf) | Ask the best-suited tool to solve it |
| Backtrack | Subgoal irrelevant or unhelpful | Drop it, explore other subgoals |

- Tool-selection prompt: "What is the best tool from the following set to accomplish this subgoal?"
- A leaf is resolved by ground truth, or by the value function for subjective plans.

## Step 3: backpropagation
- Formula: `N(s_i) = N(s_(i−1)) + 1` and `V(s_i) = (V(s_(i−1)) · N(s_(i−1)) + r) / N(s_i)`.
- N: visit count of the node.
- V: value of the node.
- r: reward for reaching the end state.
- Interpretation: the new value is the running mean of all rewards observed so far.
- Effect: successful strategies gain value; unsuccessful ones lose it.

## Step 4: pick the next node with UCT
- Formula: `UCT(s) = w_i / n_i + C · sqrt( ln N(s) / n_i )`.
- w_i / n_i: mean reward of child i (exploitation).
- sqrt(ln N / n_i): large when child i has few visits (exploration).
- N(s): visit count of the parent. C: exploration constant, which sets the weight of exploration.
- The loop repeats until the best plan is found.

## Step 5: the value function
- Leaves: a model judges how well-defined the subgoal is with respect to the goal ("self-judgement").
- Non-leaf nodes: `V(s) = λ · LM(s) + (1 − λ) · SC(s)`.
- LM(s): the language model's score for the state.
- SC(s): self-consistency score; the agreement among repeated samples.
- λ: weight between the two terms. The report gives no value for λ.

# Setup

## Methods compared
- PRIME with GPT-4o-mini.
- LATS with GPT-4o-mini.
- GPT-4o-mini alone (called "brute force" in the text).
- GPT-o1, one shot.
- Reverse ablation: PRIME with only the planner upgraded, or only the executor.

## Data and run times
- 60 randomly sampled questions per benchmark ("60 runs" of Game of 24), due to limited compute.
- PlanBench: about 3 hours.
- WebShop: about 30 minutes.
- Game of 24: about 5 minutes.
- WebShop actions: search and click; observations: browser feedback and the agent's own reflections.

## Two extra evaluations
- Counterfactual evaluation: deliberate changes to early plan steps, to test whether the change propagates to the output.
  - Tests whether plans steer reasoning rather than rationalize it after the fact.
- Reverse ablation: one component upgraded at a time, the rest kept on 4o-mini.
  - Identifies which component benefits most from a stronger model.

# Results

## Table 1: success rates
| Method | PlanBench | WebShop | Game of 24 |
|---|---|---|---|
| PRIME | 36.2% | 40% | 75% |
| LATS | 2.2% | 38% | 44% |
| GPT-4o-mini | 0% | 0% | 0% |
| GPT-o1 | 100% | 100% | 100% |
| PRIME upgraded planner (4o) | 95% | 94% | 100% |
| PRIME upgraded execution (4o) | 96% | 92% | 100% |

- The poster reports the same table.

## What the text says (Section 4.4)
- PlanBench: PRIME 36.2%, "a 2.2% improvement over LATS"; 4o-mini 0%; o1 37.3% (cited from Valmeekam et al.).
- WebShop: PRIME 40%; o1 80%; LATS 38% (cited from the LATS paper).
- Game of 24: PRIME 75%; LATS 44% (cited); o1 100%.
- "Sometimes matching" o1 despite "approximately 10x less parameter count" for 4o-mini.
- More API calls than o1, but an estimated 4x lower cost (OpenAI prices, December 2024).
  - Footnote: the exact gap depends on tokens and steps per question.

## Caveat: internal inconsistencies
| Cell | Table 1 | Text |
|---|---|---|
| LATS, PlanBench | 2.2% | PRIME is "2.2% improvement over LATS" → LATS ≈ 34% |
| o1, PlanBench | 100% | 37.3% |
| o1, WebShop | 100% | 80% |
| Upgrade model | "(4o)" | "GPT-o1" |

- The report does not resolve these discrepancies; every cell should be treated as uncertain.

## Caveat: provenance of the LATS rows
- The text states that LATS was run with 4o-mini, but cites the LATS paper for its numbers.
- The LATS paper reports exactly 38.0% WebShop success and 0.44 on Game of 24, both with GPT-3.5.
- The LATS rows may therefore be copied from a different model rather than rerun.
- The "10x fewer parameters" claim is also unsupported; OpenAI does not publish model sizes.

## Reading the reverse ablation
- Planner upgraded only: 95% / 94% / 100%.
- Executor upgraded only: 96% / 92% / 100%.
- Both far exceed PRIME's 36.2% / 40% / 75%.
- Interpretation: both components are bottlenecks; neither alone accounts for the gap.
- Poster: the ablation was run "to identify performance bottlenecks".

# Analysis

## PlanBench: what helped
- Planning helped slightly on reasoning questions.
- Larger gains came from search: more samples, more paths explored.
- More nodes n → consistently higher accuracy at higher cost (for both LATS and PRIME).
- PRIME outperformed LATS by combining top-down subgoals with tree search.

## PlanBench: clear vs. unclear actions
| Unclear action outcomes ("obfuscated", Figure 2) | Clear outcomes ("non-obfuscated", Figure 3) |
|---|---|
| Actions like "paltry", "sip", "clip" with only fact rules | Same kind of world, action effects easy to follow |
| Output: "No plan found for subgoal: 1. Understand the given initial conditions." | Output: a full [PLAN] of clip / wretched / tightfisted / sip steps |
| Search moves from tree to tree and stalls in local minima | Plan found despite many steps |

- Authors' hypothesis: the tree cannot be "unrolled" when the effect of an action is unclear.

## WebShop: no real gain
- With k = 60 trajectories, PRIME and LATS scored about the same.
- Subgoals help less in complex, multi-input settings such as shopping.
- Reflections were often generic and provided no useful feedback.
- The agent stalled in local minima.
- (The report calls the method "PRISM" in this paragraph, likely an earlier name.)

## Game of 24 results
- PRIME selects tools per puzzle; LATS applies one approach to all puzzles.
- Drill down: decomposes difficult number combinations into smaller steps.
- Solve: computes simple expressions directly.
- The method is effective here because every step's result is exact and checkable.

## Counterfactual analysis
- Changes to early plan steps changed both the subgoals and the final outputs.
- Sub-agents therefore follow the planner.
- Open question: whether the plan's wording carries the same meaning for the model as for a human reader.

# Limitations and future work

## Limitations
- Stated: the search wanders when action value is unclear; reflections on WebShop are generic.
- Stated: more nodes cost more compute.
- Our notes:
  - Only 60 questions per benchmark, one run, no error bars.
  - Table and text disagree; LATS rows may come from another paper and model.
  - No equal-budget comparison: PRIME uses more calls than single-shot baselines.
  - λ, C and N not reported.

## Future work they list
- Problem clustering: label training-problem types, learn the best tool set per cluster, reuse it at test time.
- Improved self-reflection: more tools, "meta-cognitive" reasoning.
- Adaptive value function: revise how subgoals are judged as more problems are observed.

# Our smaller Colab rebuild

## What we change
| PRIME | PRIME-lite |
|---|---|
| 3 benchmarks, 60 questions each | Game of 24 only, 6 solvable puzzles |
| Full tree of subgoals | Planner proposes up to 4 first steps, with a confidence |
| Tools: reflection, refinement, debate | Tools: solve, reflect, drill down |
| LM score + self-consistency | Exact checker: reward 1 or 0 |
| GPT-4o-mini, o1 | Local llama models; 3B for the reverse ablation |

- Game of 24: use each of four numbers once, with + − × ÷, to make 24.
- Code discards impossible steps at no model cost (backtrack).
- Tool statistics carry over from puzzle to puzzle.

## The exact checker
- Parses the answer with Python's `ast` module, never `eval`.
- Verifies that the numbers used match the puzzle exactly.
- Computes with exact fractions, so 8 / 3 remains exact.
- Returns a message to the reflecting agent: "it equals 23, not 24".

## Our three tools
| Tool | Calls | Procedure |
|---|---|---|
| solve | 1 | Follow the plan step, write one expression |
| reflect | up to 2 | Solve; if the checker rejects, revise once |
| drill | 2 | Propose the next step (code checks it), then solve with both steps |

## Starting value of an arm
- `prior = 0.5 * confidence / 10 + 0.5 * successes / tries`.
- Our instance of `V = λ·LM + (1−λ)·SC` with λ = 0.5.
- LM term: the planner's own confidence (1–10).
- Second term: the tool's success rate on earlier puzzles (in place of self-consistency).

## The selection loop in code
```python
uct = lambda a: a["V"] + C * math.sqrt(math.log(total) / a["N"])
arm = max(arms, key=uct)
ok, used = run_tool(arm["tool"], nums, steps, arm["left"], budget - calls)
calls += used
r = 1.0 if ok else 0.0
arm["V"] = (arm["V"] * arm["N"] + r) / (arm["N"] + 1); arm["N"] += 1; total += 1
```
- Arm: one (first step, tool) pair, e.g. "8 - 2 = 6, then reflect".
- Line 1: UCT score; `V` = past success, square-root term = exploration bonus, `C` = exploration weight.
- Line 2: selects the highest-scoring arm.
- Line 3: runs the tool; returns success and calls used.
- Line 4: counts calls against the budget of 5.
- Lines 5–6: the checker returns 1 or 0; the running mean is updated as in the paper.

## Fair comparison: same budget
| Method | Calls per puzzle |
|---|---|
| Single shot | 1 |
| Retry with feedback (checker message, try again) | up to 5 |
| PRIME-lite | up to 5 |

- If PRIME-lite outperforms one attempt but ties an equal-budget retry baseline, the result does not establish a benefit from tree search.
- PRIME-lite outperforms retry → the strategy choice accounts for the gain.

## Reference solutions: three experiments
- Reverse ablation: executor tools on llama3.2:3b, planner kept at 8B; 2 puzzles.
- Learning disabled: tool statistics reset for each puzzle (provided as code only; 6 puzzles are too few for a reliable estimate).
- Exploration: `C=0.2` concentrates on the planner's preferred step; `C=2.0` distributes calls across arms.

# How this applies to us

## Easy and hard steps in a contract review
| Easy step | Hard step |
|---|---|
| "Find the governing-law clause" | "Does this indemnity break our 12-month liability cap rule?" |
| Solve once | Reflect, or drill into cap amount, carve-outs, time window |

- On the firm's own machine, calls are inexpensive but not free; the budget should go to the hard steps.

## Use search where a checker exists
- Tree search was effective on Game of 24 (exact check), not on WebShop (imprecise signal).
- Contract work has checkable parts: "is the cap ≤ 12 months of fees?" is a numeric check.
- Search belongs on those parts; open-ended summaries need only a single pass.

## Find which model deserves the upgrade
- Reverse ablation: run the planner on a larger local model and the executor on a small one, then swap.
- Pay for the larger model only where accuracy increases substantially.

## Common mistakes
- Comparison at unequal budgets → add a retry baseline with the same call count.
- Tree search without a clear reward → apply it where a checker exists.
- Upgrading every component at once → upgrade one component at a time.
- Reliance on a single table → this paper's numbers disagree in places; rerun what matters.
- Reporting a baseline from another paper as one's own run → rerun it with the same model.

## Check your understanding
**Q: What does the exploration bonus in UCT do?**
A: The exploration term raises the priority of moves tried less often, which gives the search a chance to discover a better move.

**Q: How does PRIME update a node's value after a trial?**
A: As a running mean: new value = (old value × visits + reward) / (visits + 1).

**Q: Why does the notebook include a "retry with feedback" baseline?**
A: It uses the same 5-call budget as PRIME-lite. If the two tie, the gain came from additional attempts, not from strategy choice.

**Q: Where did PRIME perform poorly?**
A: On WebShop it nearly tied with LATS, and its reflections were generic. It also wandered when a step's value was unclear.

**Q: Name two ways PRIME's Table 1 disagrees with its text.**
A: Table 1 puts o1 at 100% on PlanBench and WebShop; the text says 37.3% and 80%. The text also calls 36.2% "a 2.2% improvement" over LATS, which the table lists at 2.2%.

**Q: What did the reverse ablation show?**
A: Upgrading only the planner or only the executor raised scores to 92–100% in both cases. Both components were bottlenecks.

## Try it in Colab
- Compare single shot, retry with feedback and PRIME-lite: success rate alongside mean calls.
- Inspect the option statistics to identify which tool the search learned to prefer.
- Run one puzzle with `C=0.2` and with `C=2.0`; count the distinct arms tried.
