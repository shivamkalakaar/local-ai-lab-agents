---
summary: A math reasoning pipeline combines distillation, GRPO training and reward-model reranking; ablations attribute AIME'24 accuracy and token use to each stage.
minutes: 16
source: CS329A past project · Enhancing Mathematical Reasoning
slides: https://cs329a.stanford.edu/winter2025projects/enhancing.pdf
---

## Learning objective
- Rebuild the three stages at small scale and use the study’s ablations to attribute changes in accuracy and token use.

# The problem and why it matters

## The project at a glance
- Enhancing Mathematical Reasoning in LLMs through Reasoning Distillation, GRPO, and Multi-agent PRM Reranking.
- Authors: Abhinav Agarwal, Carlo Baronio, Shree Reddy, Shubhra Mishra (CS329A, Winter 2025).
- Sources: the 10-page report and the poster.
- Code: github.com/abhinav30219/math_reasoner. Model: huggingface.co/abhinav302019/Math-Reasoning-Model-32B.

## The target: olympiad math
- AIMO Progress Prize: an AI competition on national-olympiad-level problems.
- Requires careful reasoning, creativity and exact computation.
- Current LLMs are inconsistent on such problems and consume substantial compute.
- Token: a unit of text the model reads or writes; more tokens imply more time and cost.

## Stated challenges
- Maintaining coherent reasoning across many steps.
- Balancing compute cost against answer quality.
- Remaining consistent across heterogeneous problem types.
- The poster adds "cold start" problems in RL for reasoning, and robust verification of solutions.

## Stated contributions
- A curated set of 387K math problems with an olympiad focus.
- A distillation method that transfers reasoning from a large model to a smaller one.
- A memory-efficient GRPO setup that scales to 32B models.
- Multi-agent reranking with a reward model.
- Leading AIME'24 results with substantially fewer tokens.
- AIME'24: the 2024 American Invitational Mathematics Examination; 30 problems with integer answers.

## The recipe at a glance
| Stage | Procedure | Summary |
|---|---|---|
| 1. Distillation | Teacher (DeepSeek R1) writes full reasoning; student (Qwen2.5) learns it | Imitation of worked solutions |
| 2. GRPO | Sample a group of answers, reward correct ones, reinforce above-average ones | Practice against a grader |
| 3. Reranking | Generate several answers at test time; a reward model selects the best | Selection among drafts |

# Background they build on

## Math LLMs and RL
- DeepSeek-Math, MAmmoTH: math-specific pretraining and fine-tuning.
- Tool-augmented reasoning: the model calls a calculator or executes code.
- Plain supervised fine-tuning often reproduces surface patterns rather than reasoning.
- PPO (Schulman et al., 2017): standard RL; compute-intensive; difficult with sparse rewards (correct/incorrect only at the end).
- Alternatives: DPO (learning from preferred vs. rejected answers), RL from language feedback.

## GRPO (Shao et al., 2024, DeepSeekMath)
- GRPO: Group Relative Policy Optimization.
- PPO requires a separate critic (value network) to estimate a baseline.
- GRPO removes the critic: it samples a group of answers to one question and uses the group's mean reward as the baseline.
- Advantage: the normalized amount by which one answer exceeds its group.
- Outcome: substantially lower memory use and stable updates.

## The GRPO objective (Eq. 2)
- `J(θ) = (1/G) Σ_i (1/|o_i|) Σ_t [ π_θ(o_i,t | q, o_i,<t) / [π_θ(o_i,t | q, o_i,<t)]_stopgrad ] · Â_i,t − β · KL(π_θ ‖ π_ref)`.
- G: number of answers in the group. o_i: answer i; |o_i|: its length in tokens.
- π_θ: the model under training. The ratio over its own stop-gradient copy equals 1 but passes the gradient.
- Â_i,t: the normalized advantage for token t of answer i.
- β · KL: a penalty on divergence from a frozen reference model π_ref.

## Checking answers: votes vs. verifiers
| Method | Selection rule | Weakness |
|---|---|---|
| Self-consistency (Wang et al., 2023) | Most common final answer | Fails when the correct answer is rare |
| Verifiers (Lightman et al., 2023, "Let's Verify Step by Step") | A model scores each solution or step | Requires a trained scorer |
| Math-Shepherd (Wang et al., 2023) | Step-level checking, agent roles | Additional calls |

- Their reranker combines these approaches without relying solely on majority vote.

## Knowledge distillation
- Distillation: training a small student to match a large teacher.
- Response-based (Hinton et al., 2015): match the teacher's softened output probabilities.
- Sequence-level (Kim and Rush, 2016): train on the teacher's full outputs.
- Chain-of-thought distillation: imitate the teacher's reasoning steps, not only its answers.
- The authors adapt CoT distillation to math with a mixed KL + CE loss.

# The method, step by step

## Stage 0: the dataset (387K problems)
| Source | Share | Contribution |
|---|---|---|
| OpenR1-Math-220K | 55% | 2–4 reasoning traces per problem |
| Their own generated set | 37.5% | 150K problems with new solutions |
| Bespoke-Stratos-17K | 7.5% | High-quality step-by-step solutions |

- Poster: the 150K came from NuminaMath 1.5 (860K+ competition problems), excluding those in OpenR1 and Bespoke.

## Cleaning the data
- Removal of overlapping problems (prevents test leakage, "contamination").
- Removal of K-12 school-level problems.
- Selection by validity tags and math topics.
- Balancing across difficulty levels.

## Generating and checking 150K solutions
- A faster pipeline: 10 minutes per batch → 3 minutes per batch.
- GPT-4o-mini as a judge of mathematical validity.
- Automatic filtering of problems with invalid tags.
- Checks on correctness, reasoning validity and format.
- About 15% of generated solutions rejected.

## Stage 1: distillation loss (Eq. 1)
- `L = α · L_KL + (1 − α) · L_CE`.
- L_KL: divergence between the teacher's and the student's softened token probabilities.
- L_CE: cross-entropy between the student's predictions and the ground truth.
- α: weight on imitating the teacher relative to matching the reference answer.
- Teacher: DeepSeek R1. Student: Qwen2.5 (the poster specifies Qwen2.5-32B).

## Why KL + CE (their table, Section 4.1)
| Method | Reasoning transfer | Efficiency | Complexity |
|---|---|---|---|
| Pure CE | Low | High | Low |
| Pure KL | Medium | Medium | Medium |
| KL + CE (theirs) | High | Medium | Medium |

- The table is qualitative; no measured values are given.

## Distillation techniques
- Adaptive temperature: high at the start (soft targets, broad patterns), low at the end (precise tokens, correct answers).
- Temperature: the degree to which probabilities are softened; higher values give a flatter distribution.
- Weighted masking: more weight on reasoning steps than on the problem text.
- Throughput: mixed precision (AMP) with gradient accumulation.

## Stage 2: GRPO with β = 0
- Key modification: the KL penalty β is set to 0.
- Faster learning, particularly with the format reward.
- No reference model in memory.
- No additional forward passes through a reference model.
- Poster experiment: on Qwen2.5-1.5B with GSM8K, a smaller KL coefficient learned better.

## A counterintuitive property (poster)
- With β = 0, one gradient step per batch, and normalized advantages:
  - The GRPO loss is always 0.
  - The gradients are not 0, so the model still learns.
- Explanation: the ratio is exactly 1 and normalized advantages sum to 0, but each token's gradient retains its own direction.

## The reward
- `R = 1.0` if the final answer is correct.
- `R = 0.2` if the output uses the correct format.
- Format reward: preserves structured reasoning. Correctness reward: targets the correct answer.

## Systems work to reach 32B
- 8 vLLM inference engines, each with its own prompts.
- vLLM: a high-throughput serving library for LLMs.
- vLLM engines offloaded to CPU memory during policy updates.
- DeepSpeed ZeRO-3: partitions weights, gradients and optimizer state across GPUs.
- Poster: a fork of OpenRLHF that colocates inference and training on the same GPUs.
- Later runs: rollout batch 48, curriculum (easy to hard), 16,384-token context, weighted rewards.

## Stage 3: multi-agent reranking
- Diverse generation: several agents with different settings write solutions.
- Self-reflection and verification: each solution is checked for correctness.
- PRM: here "Preference Reward Model"; ranks by correctness, clarity and suitability of technique.
- Selection: the highest-scored solution is returned.
- A post-GRPO fine-tuning phase stabilizes the model for competition-style problems.

## Why rerank (Section 6.2)
- Robustness: a single poor sample does not determine the answer.
- Diversity: several valid methods for difficult problems.
- Cross-checking: solutions validate one another.
- Quality: the reward model selects the strongest reasoning path.

# Results

## Training observations (Section 7.1)
- Context window: after about 320 steps on 7B, hard problems were truncated and scores declined.
  - Raising the context from 8,192 to 16,384 tokens restored and then improved them.
- Token use: answers first became shorter, then lengthened again only on harder problems.
- The 1.0 + 0.2 reward provided a useful training signal.

## Training curves (poster)
- Training reward over ~550 steps: noisy, increasing overall.
- Response length: decreases from near 6,000 tokens to about 3,500, then increases again late in training.
- KL vs. no-KL run on the same setup: the no-KL run reaches a higher reward.
- These values are read from plots; exact values are not printed.

## Model scale (Section 7.2)
| Model | AIME'24 |
|---|---|
| Qwen2.5-1.5B GRPO | 10.0% |
| Qwen2.5-7B GRPO | 16.7% |
| Qwen2.5-32B Base | 50.0% |
| Qwen2.5-32B Instruct | 26.7% |
| Qwen2.5-32B GRPO | 76.7% |

- "26.7% accuracy gain over the base model" (50.0 → 76.7).
- 76.7% single pass; 79.9% with 4 inference passes.

## Ablation (Section 8.1)
| Configuration | AIME'24 | Avg. tokens |
|---|---|---|
| Full pipeline (multi-agent) | 79.9% | 5,048 × 4 |
| Without multi-agent PRM | 76.7% | 5,048 |
| Without GRPO (distillation only) | 72.1% | 31,764 |
| Without distillation (base) | 50.0% | 32,000 |

- Distillation +22.1; GRPO +4.6; reranking +3.2.
- GRPO's larger effect is on length: tokens fell from 31,764 to 5,048.

## The 7B pipeline
- Same relative gains at lower absolute scores.
- 65.2% accuracy with 5,137 tokens.
- Baseline: 58.7% with 32K tokens.

## Comparison with baselines (Section 9.1)
| Model | AIME'24 | Tokens |
|---|---|---|
| Qwen 32B Base | 50.0% | 32,000 |
| Qwen 32B Instruct | 26.7% | 32,000 |
| Qwen2.5-Math-72B | 30.0% | 32,000 |
| Qwen2.5-Math-72B (TIR) | 40.0% | 32,000 |
| Qwen-R1-Distilled (32B) | 73.3% | 32,000 |
| Theirs, single | 76.7% | 5,048 |
| Theirs, multi-agent | 79.9% | 5,048 × 4 |

- TIR (tool-integrated reasoning): the model executes code to compute.

## Token efficiency (Section 8.2, B.1)
- 32,000 / 5,048 ≈ 6.3× fewer tokens.
- Simple problems: 2,184 tokens on average. Hard problems: up to 7,912.
- The model omits redundant explanation and concentrates on the relevant technique.
- 2.1× faster inference on their test set.

## Holdout check (poster)
- 1,000 held-out tasks from OpenR1-Math-220K.

| Checkpoint | Accuracy |
|---|---|
| Base model | 0.546 |
| Checkpoint-350 | 0.585 |
| Final model | 0.631 |

- Final reasoning traces were shorter and more accurate.

## Tool use and sampling budget (Figure 1)
| Model | Standard | TIR | maj@64 | rm@64 | maj@256 | rm@256 |
|---|---|---|---|---|---|---|
| Qwen2.5-Math-1.5B | 10.0% (3/30) | 23.3% (7/30) | 30.0% | 60.0% | 30.0% | 63.3% |
| Qwen2.5-Math-7B | 16.7% (5/30) | 20.0% (6/30) | 43.3% | 70.0% | 46.7% | 70.0% |
| Qwen2.5-Math-72B | 30.0% (9/30) | 40.0% (12/30) | 46.7% | 60.0% | 53.3% | 63.3% |

- maj@64: majority vote over 64 samples. rm@64: reward-model selection among 64.

## What Figure 1 shows
- TIR improves accuracy at every size; the smallest model gains most in relative terms.
- More samples improve accuracy: single → maj@64/256 → rm@64/256.
- The reward model outperforms majority vote at every size.
  - 7B: 70.0% (rm@64) vs. 43.3% (maj@64).
- Authors' interpretation: a scorer that judges quality outperforms simple consensus.

## Their trade-off summary (Section 9.2, 10.3)
- Single inference (76.7%): best balance of accuracy and cost.
- Multi-agent (79.9%): peak accuracy at 4× the compute.
- Small models (1.5B, 7B): tools remain an effective improvement.
- Suggested combination: a GRPO-trained model that calls tools only when needed.

# Reading the numbers with care

## Caveats we found
- AIME'24 has 30 problems; scores change in steps of 3.3 points.
  - 79.9%, 72.1% and 65.2% are not multiples of 1/30. The report does not state that they are averages.
- The 1.5B and 7B "GRPO" scores (10.0%, 16.7%) equal the "Standard" Qwen2.5-Math scores in Figure 1.
  - It is therefore unclear whether they are the authors' own GRPO runs.
- The 7B pipeline is 65.2% in Section 8.1 but "Qwen2.5-7B GRPO" is 16.7% in Section 7.2.
- The poster's bar for R1-Distill reads 70.0%; the report's table gives 73.3%.
- Baselines received a 32K budget; R1-style models are designed to use it, so token comparisons mix model types.

# Limitations and future work

## Limitations
- Stated: truncation degraded training until the context was enlarged.
- Stated: multi-agent reranking costs 4× the compute.
- Our notes:
  - One benchmark of 30 problems; no error bars or repeated runs.
  - The distillation table is qualitative; α and temperatures are not given.
  - Reranker details (models, prompts) are sparse.

## Future work they list
- Reasoning domains beyond math.
- Hybrids: token-efficient models combined with specialized tools.
- Multi-agent systems with more specialized roles.
- Poster: token efficiency for longer problems; training on Chain of Draft (CoD) data.

# Our smaller Colab rebuild

## What we change
| Paper | Our rebuild |
|---|---|
| 387K olympiad problems | Seeded word problems from `lal.tasks`, exact answers |
| DeepSeek R1 → Qwen2.5 | Teacher llama3.1:8b; distilled file only (SFT behind `RUN_LONG`) |
| GPT-4o-mini judge filters data | Code step-checker plus exact answer filter |
| Reward model reranks | llama3.2:3b writes 4 answers; 5 selection methods |
| GRPO on up to 32B | Optional: GRPO on SmolLM2-135M, same 1.0 + 0.2 reward, β = 0 |

## A step checker in code
```python
print(step_scores("Step 1: 12 * 7 = 84\nStep 2: 84 - 9 = 76\nStep 3: 76 / 4 = 19\nANSWER: 19"))
```
- Input: a three-step solution.
- Step 1: 12 × 7 = 84 is correct → 1.0.
- Step 2: 84 − 9 is 75, not 76 → 0.0.
- Step 3: 76 ÷ 4 = 19 is correct as written → 1.0.
- Output: `[1.0, 0.0, 1.0]`. The code recomputes every "a op b = c".

## Stage 1: filter the teacher's answers
- The teacher writes 2 answers per problem (20 calls).
- Retention criteria: correct final number and no incorrect step.
- Among retained answers, the shortest is kept (a bias toward fewer tokens, as in the paper).
- Output: a ready-to-train SFT file (`ap3_distill.jsonl`).

| Correct answer, incorrect step | Correct answer, all steps correct |
|---|---|
| Rejected: reinforces faulty reasoning | Kept, if shortest |

## Stage 3: five ways to pick among 4 answers
- First sample: the output of a single call.
- Majority vote: the most common answer.
- Code step-checker: score = weakest step (min), as in "Let's Verify Step by Step".
- LLM judge: the 8B model identifies the first incorrect step.
- Oracle (pass@4): whether any of the 4 answers is correct; the upper bound for any selector.

## Stage 2 in code: the paper's reward
```python
def format_reward(completions, **kwargs):
    return [0.2 if re.search(r"<answer>.*?</answer>", _text(c), re.S) else 0.0 for c in completions]
```
- One reward per sampled answer in the group.
- 0.2 if the answer appears inside `<answer></answer>` tags, as in the paper.
- A second function returns 1.0 when the number inside is correct.
- Training uses `beta=0.0`, 8 answers per prompt, fp32 on a T4.

## Reference solutions: three experiments
- Reranking with only 2 of the 4 samples: the oracle also declines.
- Mean vs. min step score: the mean allows a long answer with one incorrect step to be selected.
- SFT on the distilled file (RUN_LONG): an end-to-end run of the full pipeline.

# How this applies to us

## Distill on the firm's machine
- A large local model writes careful reasoning for many clauses.
- Only reasoning that a checker accepts is retained.
- A smaller, faster model learns from the retained examples; no data leaves the building.

## Check each step, not only the verdict
| Final-answer check | Step check |
|---|---|
| "Breach: yes" matches the label | "12 months × $10,000 = $120,000" recomputed |
| Correct answers reached by chance are accepted | Correct answer with an incorrect step rejected |

## Pick the right stage to invest in
- Their largest gain came from teacher data (+22.1), not from RL (+4.6).
- For a firm: invest first in clean, verified examples.
- When the correct answer is rare, rerank with a scorer rather than by majority vote.

## Common mistakes
- RL first → obtain good teacher data first; it contributed +22.1 vs. +4.6.
- Checking only the final answer → check every step.
- Majority vote when the correct answer is rare → use a step checker.
- Ignoring truncated answers during training → monitor length; raise the limit.
- Reporting scores without the test size → on 30 problems, one question is 3.3 points.

## Check your understanding
**Q: Which stage gave the largest gain in the ablation?**
A: In the reported ablation, distillation raised accuracy from 50.0% to 72.1%. GRPO and reranking added smaller gains.

**Q: What was the main effect of GRPO?**
A: Token efficiency: from 31,764 to 5,048 tokens per problem, plus +4.6 points.

**Q: Why score a solution by its weakest step instead of the average?**
A: One incorrect step usually invalidates the answer. An average allows a long solution with one incorrect step to outrank a short correct one.

**Q: What does setting the KL penalty to 0 save?**
A: The frozen reference model is no longer needed, which saves an entire model's memory and its forward passes.

**Q: How does GRPO avoid a value network?**
A: It samples a group of answers per question and uses the group's mean reward as the baseline.

**Q: Why does the 79.9% figure warrant some caution?**
A: AIME'24 has 30 problems, so scores are multiples of 3.3 points. 79.9% is not a multiple, and the report does not explain it.

**Q: What resolved the decline after about 320 GRPO steps on 7B?**
A: Raising the context window from 8,192 to 16,384 tokens, so hard answers were no longer truncated.

## Try it in Colab
- Build the distillation file; count rejected answers, including correct answers with an incorrect step.
- Compare the five selection methods; note the gap between the first sample and the oracle.
- On a GPU, set `RUN_LONG = True` and compare the small model’s mean reward before and after GRPO training.
