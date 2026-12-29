# Local AI Lab: Building and Running AI Agents on Local Hardware

This repository contains a course on engineering AI agents, delivered as Google Colab notebooks. Every agent runs on an **open-weight model served on the same machine** (Meta Llama via [Ollama](https://ollama.com)), without API keys or hosted model services, so no data leave the machine that runs the notebook. Part 1 follows Stanford CS329Z, *Engineering AI Agents* (Fall 2026), topic by topic, with one running example: reviewing service contracts against a law firm's playbook. Part 2 covers the assigned papers of Stanford CS329A, *Self-Improving AI Agents* (Autumn 2025). Every notebook ends with exercises and worked solutions. The contract data are synthetic, so results obtained on them need not reflect performance on real contracts.

The course site at https://shivamkalakaar.github.io/local-ai-lab-agents/ presents each lesson with a link that opens its notebook in Colab.

## Usage
1. Select an **Open in Colab** badge in Tables 1–4.
2. In Colab, select `Runtime → Change runtime type → T4 GPU` (available on the free tier).
3. Run the first code cell. It installs Ollama and downloads the model (about 5 GB), which takes 2–3 minutes. Then run the remaining cells in order.

Each notebook is self-contained. After a Colab disconnection, rerunning the setup cell restores the environment. The same notebooks also run on a laptop with Ollama installed (`ollama pull llama3.1:8b`), or against a vLLM server when `LAL_BASE_URL` is set.

## Part 1: Engineering AI agents (Stanford CS329Z)
Table 1 lists the 16 notebooks of Part 1 and the components each one implements.

*Table 1. Part 1 notebooks.*

| # | Topic | Components implemented | |
|---|---|---|---|
| 00 | Setup | First local model call, speed, temperature | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/00_setup_first_call.ipynb) |
| 01 | What an agent is | Agent loop from scratch vs. a fixed workflow | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/01_agent_loop.ipynb) |
| 02 | LLMs for builders | Forced JSON, validation, majority vote, best-of-n | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/02_llms_for_builders.ipynb) |
| 03 | Context engineering | Event log, masking, compaction, pinned rules | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/03_context_engineering.ipynb) |
| 04 | Retrieval (RAG) | Hybrid BM25 + embeddings, RRF, recall@k, checked citations | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/04_retrieval_rag.ipynb) |
| 05 | Tools | Registry: validate, approve, run, truncate | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/05_tools.ipynb) |
| 06 | Design patterns | Chaining, routing, parallel, checker loops, code actions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/06_design_patterns.ipynb) |
| 07 | Frameworks | DSPy, LangGraph, crash-safe steps | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/07_frameworks.ipynb) |
| 08 | Memory | Corrections log, approved lessons, versioned memory | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/08_memory.ipynb) |
| 09 | Multi-agent | One agent + checker vs. a team of five | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/09_multi_agent.ipynb) |
| 10 | Evaluation | Code graders, baselines, pass@k vs pass^k, LLM judge with order swapping | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/10_evaluation.ipynb) |
| 11 | Optimization | GEPA prompt tuning of a 3B model, GRPO core | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/11_optimization_gepa.ipynb) |
| 12 | Data and flywheels | Synthetic cases, traces, corrections, SFT data | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/12_data_flywheel.ipynb) |
| 13 | Safety | Prompt injection, safe reader, injection twins | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/13_safety.ipynb) |
| 14 | Long-running agents | Checklist, progress file, one step per session | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/14_long_running_agents.ipynb) |
| 15 | Capstone | Full contract-review pipeline with eval | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/notebooks/15_capstone_contract_review.ipynb) |

Abbreviations in Tables 1 and 3: LLM (large language model), RAG (retrieval-augmented generation), BM25 (a lexical ranking function based on term frequency), RRF (reciprocal rank fusion), GEPA (a reflective prompt optimizer), GRPO (Group Relative Policy Optimization), SFT (supervised fine-tuning) and RL (reinforcement learning). pass@k and pass^k denote the probability that at least one, or all, of k attempts succeed.

Table 2 lists the two Part 1 projects. They are our own homework-style projects, modeled on the skills that CS329Z practices. They are not the course's assignments.

*Table 2. Part 1 projects.*

| | Project | |
|---|---|---|
| P1 | **Build your own agent harness** without frameworks: a parser, a tool registry, a loop with limits, a transcript and resistance to prompt injection. The harness is tested deterministically with a scripted model, then with the local model. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/projects/P1_build_your_own_harness.ipynb) |
| P2 | **Build an eval task** in the Terminal-Bench / Harbor structure, without Docker: an instruction, an environment, a hidden verifier and an oracle solution. The task is first shown to be sound; the agent is then run 5× and pass^k is reported. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/projects/P2_build_an_eval_task.ipynb) |

## Part 2: Self-improving agents (Stanford CS329A)
The course site summarizes every assigned paper from [CS329A](https://cs329a.stanford.edu/) (Autumn 2025), and each lecture has a notebook that runs on the local model (Table 3).

*Table 3. Part 2 lectures, with the number of assigned papers per lecture.*

| # | Topic | Papers | |
|---|---|---|---|
| A01 | Test-time compute scaling | 4 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a01_test_time_compute.ipynb) |
| A02 | Robust verification | 4 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a02_verification.ipynb) |
| A03 | Learning from feedback with tools and code | 3 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a03_feedback_tools_code.ipynb) |
| A04 | Multi-step reasoning and planning | 5 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a04_planning_search.ipynb) |
| A05 | Train-time scaling and RL | 3 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a05_rl_training.ipynb) |
| A06 | Open-ended evolution of self-improving agents | 4 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a06_open_ended_evolution.ipynb) |
| A07 | Self-improvement with search and deep research agents | 3 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a07_search_deep_research.ipynb) |
| A08 | Agentic frameworks for software engineering | 3 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a08_agentic_swe.ipynb) |
| A09 | Augmenting agents with memory | 4 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a09_memory.ipynb) |
| A10 | Agentic evaluations and long-horizon tasks | 3 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a10_evals_long_horizon.ipynb) |
| A11 | Guest lectures and reasoning frontiers | 11 papers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a/a11_guest_lectures.ipynb) |

### Past student projects at reduced scale
Table 4 lists small-scale rebuilds of the CS329A Winter 2025 student projects. Each rebuild credits the original authors and runs on the local model.

*Table 4. Rebuilt CS329A student projects and their original reports.*

| # | Project | Original | |
|---|---|---|---|
| AP1 | AppBench: Benchmarking AI-Generated Web Applications | [paper](https://cs329a.stanford.edu/winter2025projects/appbench.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a_projects/ap1_appbench.ipynb) |
| AP2 | PRIME: Planning with Reflective Iterative Multi-Agentic Exploration | [paper](https://cs329a.stanford.edu/winter2025projects/prime.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a_projects/ap2_prime.ipynb) |
| AP3 | Enhancing Mathematical Reasoning in LLMs through Reasoning Distillation, GRPO, and Multi-agent PRM Reranking | [paper](https://cs329a.stanford.edu/winter2025projects/enhancing.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a_projects/ap3_math_reasoning.ipynb) |
| AP4 | Towards Effective Meta-Agents: Designing Agents that Design Agents (paper: Inefficiencies of Meta Agents for Agent Design) | [paper](https://cs329a.stanford.edu/winter2025projects/batu.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a_projects/ap4_meta_agents.ipynb) |
| AP5 | ARCHON Augmented: Planning and Web-Enhanced Components | [paper](https://cs329a.stanford.edu/winter2025projects/archon.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivamkalakaar/local-ai-lab-agents/blob/main/cs329a_projects/ap5_archon_augmented.ipynb) |

## Repository structure
- `lal/`: helper modules for starting Ollama, calling the model, loading data and scoring, plus the P1 reference harness.
- `data/`: 20 **synthetic** service agreements with planted issues and their answer keys, plus a sample playbook. `data/gen.py` regenerates them. The data contain no real contracts or client information.
- `scripts/src/`: notebook sources; `python scripts/build.py` rebuilds `notebooks/` and `projects/`.
- `products/`: source code of Local Coder and of Agent Studio, the research system of the studies of document question answering, legal evidence retrieval and model comparison.
- `site/`: generators for the GitHub Pages site in `docs/`.
- `website/`: a copy of the lab's shared website, kept in step with its own repository (see `site/WEBSITE.md`).

## Models
- `llama3.1:8b` (main model) and `llama3.2:3b` (a faster student model for notebook 11), both from Meta and served by Ollama.
- `BAAI/bge-small-en-v1.5` for embeddings (notebook 04).

## License
The code is released under the MIT License (see `LICENSE`). The license does not cover the text, portraits and artwork in `website/`.

## Citation
To cite this repository, please use the following entry.

```bibtex
@misc{localailab2026agents,
  author       = {{Local AI Lab}},
  title        = {Local AI Lab: Building and Running AI Agents on Local Hardware},
  year         = {2026},
  howpublished = {\url{https://github.com/shivamkalakaar/local-ai-lab-agents}}
}
```
