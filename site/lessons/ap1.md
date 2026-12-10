---
summary: AppBench grades AI-generated web applications with requirement checklists arranged as dependency graphs, and validates the grader against three human raters.
minutes: 19
source: CS329A past project · AppBench
slides: https://cs329a.stanford.edu/winter2025projects/appbench.pdf
---

## Learning objective
- Convert a user request into a requirement checklist, validate the grader against human judgments, and analyze the disagreements.

# The problem and why it matters

## The project at a glance
- AppBench: Benchmarking AI-Generated Web Applications.
- Authors: Ethan Hellman, Brendan McLaughlin, Abhinav Lalwani, Belinda Mo (CS329A, Winter 2025).
- Sources: the 12-page report and the poster.
- Stated claim: "to our knowledge, the first comprehensive framework" for grading AI-built web interfaces in a scalable, automatic, user-centric manner.

## The identified gap
- LLMs now generate multi-file programs and resolve real GitHub issues.
- Current tools scaffold a complete web application from a single sentence.
- Benchmarks have not kept pace:
  - Most measure function-level correctness or project-scale bug fixing.
  - None measures whether an interactive application is usable.
- "A web app is more than just working code — it's an experience."

## "It compiles" vs "a user can use it"
| Unit test | User check |
|---|---|
| `tip(50, 20)` returns 10 | Type a bill, click Calculate, see the tip |
| The page loads | Add two items to the cart, refresh, both are still there |
| Passes on the happy path | An empty search shows a clear error |

- Usability: intuitive interaction, logical navigation and visual coherence.
- Measuring usability requires reasoning about how real users operate the application; unit tests do not capture it.

## Research questions (poster)
- 1. How can a dataset test whether frontier models build high-quality web applications?
- 2. How can a system fairly grade application quality and fidelity to the user's request?
- Dataset requirements: (a) automatic grading must be feasible; (b) the tasks must span the diversity of real web applications.

## Stated contributions
- Problem identification: no benchmark exists for interactive, user-facing applications.
- A simulation-based grader: scripted task plans and heuristics that emulate a user.
- Evidence that automatic UX grading is feasible: strong agreement with human scores across models and agent systems.
- UX (user experience): the ease and quality of using an application.

# Background and related work

## Code-generation benchmarks
| Benchmark | What it evaluates |
|---|---|
| HumanEval, APPS | Single functions, judged by test cases |
| CodeXGLUE, DS-1000, MultiPL-E | Many languages, data-science code, varied tasks |
| SWE-bench, ClassEval, InterCode | Project-scale bug fixing, class-level code, interactive coding |

- All of them evaluate by test cases or unit assertions.
- Criticism: a high pass rate need not indicate reliable software, particularly under user interaction.

## Web-agent benchmarks
- WebArena, Mind2Web, AgentBench, WebShop: evaluate an LLM acting inside a browser.
  - Navigation, search and goal completion on a website.
- Gap: these benchmarks evaluate use of the web, not construction of a usable application.
- They also assume fixed, pre-designed pages.
- AppBench instead evaluates whether a model can create the interface from scratch.

## UX research (HCI)
- HCI (human-computer interaction): the field that studies usability.
- Prior work spans decades: heuristic evaluation (Nielsen and Molich, 1990), automated usability testing, design scoring.
- WebQEM and layout-quality methods: structured scoring of effectiveness, efficiency and aesthetics.
- UIcrit: a dataset of UI design critiques.
  - Limitation: reliance on static screenshots or human labels, which does not scale.

## Simulation-based evaluation
- Principle: evaluate a system by enacting tasks rather than by fixed metrics.
- Prior use in NLP (Dynabench), agent benchmarks (AgentBench) and test generation (LMUnit, HITS).
- SimulBench: simulation tasks that test creativity and procedure.
- AppBench applies the principle to web applications: an agent acts as the user and grades the application as an experience.

# The method, step by step

## What one task contains
- A natural-language user request.
- An executable grading script written for that request.
- Script outputs:
  - A single quality score on a 0–100 scale.
  - A natural-language justification for the score.
- Each script is calibrated against human judgment.

## Six axes of web development
| # | Axis | What it tests |
|---|---|---|
| 1 | UI complexity | Visual and structural sophistication |
| 2 | Feature coverage | Breadth of capabilities |
| 3 | State management | User actions and saved data |
| 4 | API integration | Calls to external services |
| 5 | Cross-page functionality | Navigation, multi-page flows |
| 6 | Data processing | Handling of structured data |

- The authors note that the axes should later be weighted by real-world importance.

## Five difficulty levels
- L0: static application, minimal interaction.
- L1: basic interaction, simple state.
- L2: multiple pages, navigation, moderate state.
- L3: complex state across views and an external API.
- L4: advanced state, real-time updates, complex interaction.

## The nine tasks (Table 4)
| Task | Level | Axes | Description |
|---|---|---|---|
| l0-about-us | L0 | 1, 2 | Static about page, responsive |
| l0-welcome-page | L0 | 1, 2 | Landing page with hero section |
| l1-color-switcher | L1 | 1, 2, 3 | Theme switcher |
| l1-weather-search | L1 | 1, 3, 4 | Weather app with an API |
| l2-bookstore | L2 | 1, 2, 5, 6 | Multi-page book catalog |
| l2-add-to-cart | L2 | 1, 3, 5 | Shop with a cart |
| l3-food-order | L3 | 1, 2, 3, 5, 6 | Restaurant menu with an order |
| l3-newsletter | L3 | 1, 3, 4 | Sign-up that sends an email |
| l4-whiteboard | L4 | 1, 2, 3, 4, 6 | Live shared drawing board |

## Caveat: inconsistent task labels
- Table 5 (full requests) assigns different labels to five tasks:
  - l1-food-order, l2-newsletter, l2-weather-search, l3-add-to-cart, l3-bookstore.
- Figure 3 also reads "l3-add-to-cart"; Tables 3 and 4 give l2.
- The poster presents the weather request as an L2 example.
- The poster's L4 example (live stock prices) is not among the nine report tasks.
- We adopt the Table 4 labels, consistent with Table 3.

## Example requests (Table 5)
- L0 welcome page: "a header, a centered welcome message, and a footer... a warm, welcoming landing page."
- Theme switcher: three buttons (light, dark, blue); the entire page updates at once; "no backend... just simple state management."
- Newsletter: name and email fields, submission, and "receive a welcome email" through the MailSlurp email service.
- Whiteboard: mouse drawing, at least 3 colors, a connected-users list, an invite link, live display of other users' strokes.
- For private APIs, the request supplies the access keys.

## Step 1: request → checklist
- Example request (add-to-cart): a product list from an API, a detail page with "Add to Cart", a cart icon in the header, and a cart that persists across navigation and refresh.
- Human evaluators converted the request into an ordered checklist.
- Two item types:
  - Core (explicit): requirements the user stated.
  - Quality-enhancing (implicit): behavior a well-built application would also provide.
- The checklist is the intermediate step between the request and the final grading graph.

## The add-to-cart checklist (Figure 2)
| Core (explicit) | Quality-enhancing (implicit) |
|---|---|
| Home page lists products | A sensible site title |
| Each shows name, price, thumbnail | A back button to the home page |
| Persistent header with cart | Add several items with a quantity control |
| Clicking a product opens a new page | View items in the cart |
| Detail page: description, large image, add button | Remove items from the cart |
| Cart icon still in header on detail page | |
| Add to cart → icon shows 1 | |
| Refresh or go back → cart persists | |

- Each item carries one tag: UI, navigation or state.

## Step 2: checklist → dependency graph
- Some checks presuppose others.
  - "Add to cart" requires that the detail page opens.
  - The detail page requires clickable products on the home page.
- Graph: each node is one testable requirement; each edge means "needs this first".
- The graph models a user's path through the application.

## The add-to-cart graph (Figure 3)
- Root: "Has home page with list of products".
- Children: name/price/thumbnail, header with cart icon, site title (implicit), product click opens the detail page.
- Under "detail page": description + large image + add button, cart icon on the detail page, back button (implicit).
- Under "add button": cart count updates, view cart (implicit).
- Leaves: cart persists on refresh; add several at once (implicit); remove from cart (implicit).
- Pink nodes: core, scored first. Purple nodes: implicit, additional points.

## Step 3: graph → script (the harness)
- Harness: a shared library of grading tools, composed per node.
- All tools run on Playwright (a library that controls a real browser).

| Tool | Function |
|---|---|
| Multimodal LLM reasoning | A model answers a question about a screenshot; no parsing of page code required |
| LLM-driven browser (Stagehand) | Natural-language commands such as "click the add to cart button" |
| Network interception | Blocks or corrupts API calls to test error states |

## Screenshot checks with a typed output schema (A.3.1)
- The judge must populate a typed schema, so its answer is a number rather than prose.
- Weather UI schema fields:
  - has_search, has_button, has_title: yes/no.
  - layout_score: a number from 0 to the layout maximum.
  - reasoning: text.
- Error states use a separate check, e.g. "empty search submission".

## Skip children of failed parents (A.3.3)
- Weather example: the weather-display and error tests run only if the UI score is at least 4.
- Otherwise the script logs "Skipping weather tests due to insufficient UI score".
- Rationale: prevents cascading failures when a basic requirement is missing.
- The authors state that the rule "mirrors how human testers would approach" an application.

## Weighted scoring config (A.4)
| Category | Max | Subcategories (max) |
|---|---|---|
| Initial UI | 8 | Search input 2.5, search button 2.5, layout 2, title 1 |
| Weather display | 15 | Temperature 4, condition 3, extra data 3, display quality 5 |
| Error handling | 4 | Empty search 2, invalid city 2 |

- Weights are declared at the top of each script and mapped to graph nodes.
- Recalibrating the weights against human scores requires a one-line change.
- Scores are scaled to 0–100 so that tasks of different size are comparable.

## A graded example (poster)
- Mobile landing page UI: 6.8 / 7.
- Detected in the mobile view: search input, search button, page title.
- Judge note: "Clear, well-organized layout."
- Deduction: an "Edit with lovable" button overlaps the page.

# Setup

## Seven builders, one shot each
| Type | Builders |
|---|---|
| Closed-source agent products | Replit, Bolt, Cursor Agent, Lovable |
| Zero-shot models | Claude Sonnet 3.7, GPT-4.5 |
| Open-source agent | OpenHands CodeAct 2.1 |

- One-shot protocol: the same prompt and a single turn to produce a working application.
- The report's tables label the four products "Service 1–4" without mapping names to numbers.
- The poster's chart lists Replit, Bolt, Cursor Agent, Lovable in the same order and colors.

## Scaffolding for the zero-shot models (A.5)
- Claude 3.7 and GPT-4.5 first received a description of a starter Next.js project.
  - Next.js 15.2.3, TypeScript, Tailwind CSS, ESLint, React 19.
  - Directory layout: src/pages, src/styles, public, configuration files.
- Instruction: "Build the following application as described starting from the default code."
- Rationale: to avoid applications that are "overly simplistic" relative to the agent products.
- The same task script graded every application.

## Human validation of the grader
- 3 independent human raters scored every generated application.
- Raters were blind to the automatic scores.
- Grader-human agreement metrics: MSE, MAE, Pearson, Spearman.
  - MSE: mean squared error (0–1 scale; lower is better).
  - MAE: mean absolute error.
  - Pearson: linear correlation between the two sets of scores.
  - Spearman: rank correlation; agreement in the ordering of applications.

# Results

## Grader vs. humans (Table 1)
| Metric | Value |
|---|---|
| Mean MSE | 0.0302 |
| Mean MAE | 0.1313 |
| Pearson correlation | 0.8173 |
| Spearman correlation | 0.6827 |

- MAE of 0.1313: the grader deviates from the human score by about 13 points out of 100 on average.
- Pearson exceeds Spearman: the overall trend agrees more closely than the exact ordering.

## Error per builder (Table 2)
| Builder | MSE |
|---|---|
| Service 1 | 0.0466 |
| Service 2 | 0.0307 |
| Service 3 | 0.0303 |
| Service 4 | 0.0160 |
| Claude 3.7 | 0.0199 |
| GPT 4.5 | 0.0179 |
| CodeAct | 0.0501 |

- Lowest grader-human agreement: CodeAct and Service 1.

## Error per task (Table 3)
| Task | MSE |
|---|---|
| l0-about-us | 0.0194 |
| l0-welcome-page | 0.0179 |
| l1-color-switcher | 0.0194 |
| l1-weather-search | 0.0163 |
| l2-bookstore | 0.0212 |
| l2-add-to-cart | 0.0042 |
| l3-food-order | 0.0751 |
| l3-newsletter | 0.0653 |
| l4-whiteboard | 0.0334 |

- Best agreement on add-to-cart, the task with the fully specified graph; worst on the two L3 tasks.

## Human vs. grader scatter (Figure 6)
- x-axis: human score (0–1). y-axis: grader score (0–1). Dotted line: perfect agreement.
- Most points lie in the upper right: both rate the application highly.
- Lower-scored applications show wider dispersion around the line.
- A few points lie well below the line: the grader was stricter than the human raters.

## Scores per builder per task (Figure 4)
- Bar chart: one group per task, one bar per builder, score 0–1.
- L0–L2 tasks: most bars high.
- l3-food-order and l3-newsletter: lower and more variable.
- l4-whiteboard: most bars low; some builders near zero.
- Poster: 2 of 7 builders produced no compiling application for one L3 and one L4 task.

## Scores by builder type and level (Figure 5)
- Three lines over L0–L4: closed-source agents, zero-shot models, open-source agent.
- All three decline as the level rises; all decline steeply at L4.
- Zero-shot models match or exceed the agent products up to L1, then fall below them.
- The open-source agent dips at L2 and is lowest at L4.
- Closed-source agents score highest at L4, although the absolute score remains low.

## Closed-source products compared (poster)
- A poster chart compares Replit, Bolt, Cursor Agent and Lovable by level.
- Lovable is the most stable through L3–L4.
- Cursor Agent falls to near zero at L4.
- Poster conclusion: "Loveable and Bolt emerge as the top-performing agents."
- Qualitative table: whiteboard screenshots from Replit, Lovable, Claude Sonnet 3.7 and CodeAct differ substantially in polish.

## Main findings (poster)
- All builder types score above 75% up to L2.
- Scores begin to decline at L3 and fall sharply at L4.
- 2 of 7 builders failed to produce a compiling application for 1 L3 and 1 L4 task.
- The gap between builder types narrows at higher levels, which suggests shared limitations.
- Zero-shot models are "surprisingly competitive" despite a simpler design and lower compute.

# Analysis and discussion

## Value of agent frameworks
- Expectation: agent products substantially ahead of single prompts, particularly on difficult tasks.
- Observation: the gap was "modest, and in some cases negligible".
- The authors ask whether agent pipelines justify their added complexity and cost.
- Alternative explanation they raise: diminishing returns without better design or supervision.

## Why L4 erases differences
- At L4, most systems fail to build a usable application.
- The distinction between "partially functional" and "completely broken" no longer matters to a user.
- Agents sometimes produce cleaner code or better structure.
- Better code structure does not make the application more usable.

## Visual polish vs. usability
- Closed-source agent products tend to produce more polished pages.
- They do not complete user tasks substantially better than zero-shot models.
- Implication: visual appeal and functional usability are separate dimensions of quality.
- Agent infrastructure alone does not close the gap.

## What the grader result shows
- Strong correlation with human raters: simulated UX grading can approximate human judgment.
- Authors' position: automation and user-centered design are compatible.
- Weakest region: the middle band of applications that are neither clearly working nor clearly broken.

# Limitations and future work

## Stated limitations
- Only 9 tasks: "premature to draw strong generalizations".
- Grading scripts were written manually for each task.
- Graders require calibration with expert UX reviewers:
  - Sharper thresholds, better detection of failure types.
  - Better separation of builders in the middle band.
- Additional limitations (our note): one run per builder, 3 raters, and the label inconsistency between Tables 4 and 5.

## Stated future work
- Additional request–grader pairs for wider coverage.
- Improved grading scripts: more tools, stricter criteria.
- A more accurate grader agent.
- Automatic construction of graders.
- Finer-grained experiments that score each of the six axes.

# Our smaller Colab rebuild

## What we change
| AppBench | Our rebuild |
|---|---|
| 9 apps, L0–L4 | 5 single-file HTML apps, L0–L3 |
| Real browser (Playwright, Stagehand) | No browser: Node.js runs the app's script in a simulated page |
| Screenshot LLM judge | Python HTML parser for structure; LLM judge only in the reference solutions |
| 7 commercial builders | The local model, one shot, then one fix round |
| 3 human raters | Known-good, known-broken, crashing apps; the reader's own manual scores in the reference solutions |

- Each application exposes its logic as functions on `window.app`, so that test code can "click" it.

## Our five apps
| App | Level | Key checks |
|---|---|---|
| l0-about-us | L0 | header names Acme Labs, 2+ paragraphs, footer address |
| l1-theme-switcher | L1 | default light, setTheme works, unknown theme ignored |
| l1-tip-calculator | L1 | tip(50, 20) = 10, total(80, 15) = 92, rounds to cents |
| l2-food-order | L2 | 2 Burgers + Soda = 18.75, remove never below zero |
| l3-todo-saved | L3 | saved under 'todos', survives a refresh |

## The checklist in code (L3 to-do app)
```python
("app loads", 1, True, [], APP_LOADS),
("add + toggle + remaining", 3, True, ["app loads"], js([["app.addTask('a')", "app.addTask('b')", "app.toggle(0)", "app.remaining()"]], 1)),
("saves JSON under 'todos'", 2, True, ["add + toggle + remaining"], js([["app.addTask('a')", "JSON.parse(localStorage.getItem('todos')).length"]], 1)),
("survives a refresh", 3, True, ["saves JSON under 'todos'"], js([["app.addTask('a')", "app.addTask('b')"], ["app.remaining()"]], 2)),
("ignores blank tasks", 1, False, ["app loads"], js([["app.addTask('   ')", "app.all().length"]], 0)),
```
- Tuple fields: name, weight, explicit (True) or implicit (False), parent checks, test.
- Line 1: tests whether `window.app` exists. Every other check depends on it.
- Line 2: adds two tasks, marks one complete, expects 1 remaining.
- Line 3: reads the saved list from `localStorage` (the browser's small key-value store).
- Line 4: two inner lists denote two page loads. After the reload, 2 tasks are expected.
- Line 5: implicit check. Although not requested, blank tasks should be ignored.

## Skipping children, in code
```python
if any(not results.get(d, (False,))[0] for d in deps):
    results[cname] = (False, "skipped: depends on " + ", ".join(deps))
```
- `deps`: the parent checks listed in the tuple.
- If any parent failed, the check does not run.
- It scores 0 and names the blocking parent, analogous to AppBench's "insufficient UI score" skip.

## Grader validation before use
- Known-good tip calculator: must score 100.
- Known-broken version (labels removed, tip not divided by 100, button id changed): must score under 60.
- Crashing script (calls an undefined function first): core behavior score must be under 50.
- Model-built applications are graded only after these checks pass.

## One shot vs one fix round
| One shot | One fix round |
|---|---|
| Same prompt, one turn, no feedback | Model receives the names of its failed checks and one repair attempt |
| 1 call per app | 1 more call per app (0 if nothing failed) |

- Our checks name the exact failure, so the fix round often improves the score.
- AppBench builders received no such feedback, which may partly explain the small advantage of their agents.

## Reference solutions: three extensions
- An implicit "clear the order" check that the request does not mention; most applications fail it.
- Manual scoring of the applications and the Spearman correlation with the grader (AppBench: 0.68 with 3 humans).
- A text-only LLM judge that scores each file 0–10.
  - It often rates broken logic highly: reading code is not equivalent to clicking through it.

# How this applies to us

## Small tools a firm requests
- Examples: a deadline tracker, a fee calculator, a playbook-breach list.
- A local model can build each one as a single page.
- Relevant criterion: not "does it load" but "can a lawyer use it".

## A checklist for a contract tool
| Core (explicit) | Implicit |
|---|---|
| Upload a contract, see its liability clause | Blank upload shows an error |
| "Liability cap over 12 months of fees" is flagged | Flag links to the clause text |
| Flags survive a refresh | Export the flag list |

- Parent checks first: no clause found → skip the "flagged" check.

## Grader validation on the firm's machine
- Keep a known-good and a known-broken tool alongside the grader.
- Before each run: known-good must score 100 and known-broken must score low.
- Next, one or two lawyers score a few tools manually; compute Spearman against the grader.
- The full pipeline runs locally: Node.js, Python, a local model. No contract leaves the machine.

## Cost-benefit of an agent loop
- AppBench: large agent products barely outperformed one-shot models.
- Our low-cost approximation of an agent: one fix round with named failures.
- Measure both configurations on the firm's tasks before paying for additional calls.

## Common mistakes
- Grading by "it compiles" → test user actions, including a refresh.
- Explicit checks only → add implicit checks with lower weights.
- One failure cascading into ten → skip children of failed parents.
- Unvalidated grader → require 100 for known-good and a low score for known-broken; then compare with human scores.
- Equating a polished page with a working one → polish and usability are separate dimensions.

## Check your understanding
**Q: Why does AppBench skip a check when its parent check fails?**
A: If navigation to a page fails, the page's controls cannot be tested. Marking dependent checks as blocked lets the report identify the original failure.

**Q: What is the difference between an explicit and an implicit check?**
A: An explicit check tests a requirement the user stated. An implicit check tests behavior a well-built application would also provide, such as a back button.

**Q: How did the team validate their grader?**
A: Three human raters scored every application without seeing the grader's scores. The grader's Pearson correlation with them was 0.8173 (Table 1).

**Q: Why is Spearman (0.6827) lower than Pearson (0.8173)?**
A: The overall trend agrees, but the grader often orders applications with similar scores differently from the human raters.

**Q: On which task did the grader agree best with humans, and on which worst?**
A: Best on l2-add-to-cart (MSE 0.0042); worst on l3-food-order (MSE 0.0751), Table 3.

**Q: Did agent products outperform one-shot models?**
A: The measured advantage was small or absent. At the hardest level, nearly all systems failed, so the scores did little to distinguish them.

**Q: Why does our rebuild require `window.app`?**
A: Colab has no browser. Exposed functions let Node.js call the application's logic as a user's clicks would.

## Try it in Colab
- Grade the known-good, known-broken and crashing tip calculators; verify the scores.
- Have the local model build all five applications; record which checks fail as the level rises.
- Run the fix round and compare one-shot and post-fix scores.
