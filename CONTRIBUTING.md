# Contributing notebooks

This document specifies how notebooks, page content and prose are written for this repository. Notebooks are written as Python files in "percent" format, and `scripts/build.py` converts them into `.ipynb` files. Never edit `.ipynb` files by hand.

- Course part 1 (CS329Z): `scripts/src/notebooks/*.py` is built into `notebooks/`, and its projects, `scripts/src/projects/*.py`, into `projects/`.
- Course part 2 (CS329A, Self-Improving AI Agents): `scripts/src/cs329a/aNN_name.py` is built into `cs329a/`, and the past-project rebuilds, `scripts/src/cs329a_projects/apN_name.py`, into `cs329a_projects/`.

## Cell format

```python
# %% [markdown]
# # a01 · Title of the notebook
# **Local AI Lab** · CS329A Lecture 2 · one-line summary
#
# Two or three sentences: the objective of the notebook and why it matters.

# %%
# EXTRA: rank-bm25            <- optional: extra pip packages for this notebook (setup installs them)
# MODELS: llama3.1:8b llama3.2:3b   <- optional: extra Ollama models to download
import ...

# %% [markdown]
# ## 1. Section title
# Explanation in formal, precise prose (see "Writing style").

# %%
code...
```

- The first markdown cell is the title cell. The build inserts the shared setup cell right after it (see `SETUP` in `scripts/build.py`). After setup, the variable `MODEL` holds the main model name, Ollama is running at `http://localhost:11434/v1`, and the repo root is the working directory.
- End every notebook with the same three parts, in this order:
  - a check cell that uses `from lal.checks import check` and prints PASS or FAIL;
  - a `## Exercises` markdown cell with 2–3 exercises;
  - a `## Reference solutions` markdown cell followed by code cells that solve each exercise, each with a short comment on what to observe.
- A pointer to the following module, if any, is written as `**Next module:**`.
- Prose follows the rules in "Writing style" below.

## Writing style

All public prose in this repository (READMEs, pages, lessons, notebook markdown cells and product documentation) is written in the register of a research paper at venues such as NeurIPS or EMNLP.

### Register
- Use the authorial "we" for the lab's own work ("We evaluate", "We observe"). Do not use "I". Avoid "you" outside step-by-step instructions; procedural steps in tutorials may use the imperative ("Run the next cell.").
- State claims impersonally and precisely: give the condition, the measurement and the number. Hedge in proportion to the evidence ("we observe", "this suggests", "on this benchmark"), and do not generalize beyond what was measured.
- Use the present tense for general facts and for what a document contains ("Section 3 describes", "BM25 scores documents by term overlap"). Use the past tense for experiments that were run.
- Define every term and abbreviation at first use, for example "retrieval-augmented generation (RAG)". Keep definitions short. Academic register does not require obscure wording.
- Avoid marketing and conversational tone. Promotional adjectives and verbs, filler words such as "simply" and "just", exclamation marks, rhetorical questions and emoji do not appear.
- Do not use em dashes. Use commas, colons, parentheses or two sentences instead.
- Prefer specific nouns and verbs to abstractions: "the harness rejects calls with invalid JSON" says more than a general claim of robust handling.

### Structure
- Pages and READMEs about the lab's work open with a short abstract-style paragraph (what was built or measured, how, the main result and the main limitation), followed by sections in paper order where they apply: Overview or Introduction, Method or System, Evaluation or Results, Limitations, Reproducibility, References. A README for a code folder may instead use Overview, Installation, Usage, Reproducibility, Limitations, License.
- Tables and figures carry a numbered caption ("Table 1. Accuracy by harness on the 62-question RAG set.") and are referred to in the text by number.
- Use lists only for genuine enumerations (steps, settings, files). Write arguments as sentences.
- Lessons (`site/lessons/*.md`) keep the slide format in `site/lessons/FORMAT.md` exactly. Only the register changes: terse, precise lecture-slide language as in a university course deck, formal one-line definitions and no casual asides.
- Notebook markdown cells read like the methods section of a tutorial paper: objective, setup, procedure, expected observation and what the result shows.

### Facts and references
- Never change numbers, results, model names, code, commands, file names, paths, URLs, API names or quoted text when editing prose. Never invent a result, a number, a person, a date or a reference.
- Cite the paper behind each idea, for example "(Brown et al. 2024, *Large Language Monkeys*)" in notebook text, or "Brown et al. (2024)" in running prose with a full entry under References.
- Add a reference only after checking it at its source (arXiv, ACL Anthology, proceedings or official documentation): exact title, authors, venue, year and a URL. The cited claim must appear in the source.
- Do not include private data: no user names, home or scratch paths, or keys.

## Helper functions (`lal/`)

| Function | What it does |
|---|---|
| `lal.llm.ask(prompt, system=None, temperature=0, **kw) -> str` | One model call, returns the text. |
| `lal.llm.chat(messages, model_name=None, **kw)` | Returns the OpenAI message object. Tool calls are supported (pass `tools=`). |
| `lal.llm.structured(messages_or_str, PydanticModel, model_name=None, temperature=0, max_tokens=1024)` | JSON output forced to match a schema, with retries. |
| `lal.llm.client` | The raw OpenAI client pointed at Ollama. |
| `lal.checks` | `check(name, ok)`, `quote_is_in_doc`, `prf(pred_set, gold_set)`, `pass_at_k(n, c, k)`, `pass_hat_k(n, c, k)`, `bootstrap_ci(scores)`. |
| `lal.data` | `contract(cid)`, `labels()`, `playbook()`, `ids()`, `clauses(text)`, `sections(text)`. These are the 20 synthetic contracts from part 1. |
| `lal.runtime.pull(model)` | Downloads another Ollama model. |

A small new helper module may be added under `lal/` when several notebooks need it, for example `lal/tasks.py` with small verifiable task sets. Such a module is pure Python, and any data it generates use a fixed seed.

## Hard rules

- **Hardware:** a free Colab T4 GPU (16 GB). Ollama serves `llama3.1:8b` (main) and `llama3.2:3b`, with an 8k context and 2 parallel requests. Other allowed Ollama models: `gemma3:4b`, `gemma3:12b`, `granite3.3:8b`, `phi4-mini`, `mistral:7b`.
- **No Chinese-origin models.** That rules out Qwen, DeepSeek, GLM, Yi and their fine-tunes. For small trainable models (GRPO or SFT with TRL), use `HuggingFaceTB/SmolLM2-135M-Instruct` / `SmolLM2-360M-Instruct` or `meta-llama/Llama-3.2-1B-Instruct`. The Llama models are gated, so prefer SmolLM2.
- **Keep it fast:** at most about 80 model calls and about 15 minutes per notebook. Use small samples and `ThreadPoolExecutor(2)` for parallel calls. Put anything longer behind a flag such as `RUN_LONG = False`.
- **Tasks must have checkable answers**, so the notebook can grade itself. Good choices:
  - arithmetic or word problems generated with a seed, with exact answers;
  - small coding tasks with unit tests run in a subprocess with a timeout;
  - the contract data.
- **Never run untrusted model code outside a subprocess with a timeout.**
- **Do not download datasets bigger than a few MB.** Generate data instead.
- Every model-dependent check must be able to fail, and should be lenient enough that an 8B model usually passes.
- Pin nothing exotic. Colab already has torch, transformers, numpy and pandas. Add `trl`, `peft` or `datasets` through `# EXTRA:` only where needed.
- The author cannot run models locally, so write code that is obviously correct. Guard parsing of model output (`try/except`, `.get`, regex fallbacks). Compile the file with `python3 -m py_compile` before finishing.

## Page content file (one per module)

Alongside each notebook, write `site/cs329a/<same-stem>.json`:

```json
{
  "id": "a01",
  "title": "Test-time compute scaling",
  "lecture": "CS329A Lecture 2 (Sep 26)",
  "big_idea": "One or two sentences stating the central idea.",
  "papers": [
    {"title": "...", "authors": "Brown et al.", "year": 2024, "url": "https://arxiv.org/abs/...",
     "what": "2-3 sentences: what they did.",
     "result": "the key numbers, concretely",
     "takeaway": "what a builder should do because of this paper"}
  ],
  "terms": [["Term", "formal one-line definition", "source"]],
  "traps": ["...", "..."],
  "check": [["question?", "answer."]]
}
```

Each paper is summarized from the paper itself (the abstract and the key results sections). Mark any inference as such, and never invent numbers.
