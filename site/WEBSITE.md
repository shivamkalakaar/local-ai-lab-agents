# The shared website

`website/` is a copy of [av1659/local-ai-website](https://github.com/av1659/local-ai-website), the public website of the Local AI Lab. It is connected with `git subtree`, so both repositories can change it.

The same pages appear at two addresses:

| Address | Source |
|---|---|
| https://local-ai.stanford.edu | `main` of `av1659/local-ai-website` |
| https://shivamkalakaar.github.io/local-ai-lab-agents/ | `docs/` on `main` of this repository |

`site/website_pages.py` copies the shared pages from `website/` into `docs/`, so the two sites look the same. The lessons (`docs/school/`, `docs/m/`) and the reports exist only in `docs/`; they take the same header, footer and colors from `site/lab_navigation.py` and `docs/lab-nav.css`.

Both products can be tried on one page, `demos.html`. The demo servers answer only the addresses they know. From any other address the page shows a link to the Demos page on GitHub Pages.

## Who changes what

| Part | Changed in |
|---|---|
| `index.html`, `join.html`, `learn.html`, `assets/js/`, `assets/css/style.css`, portraits, all in `website/` | by hand, in either repository |
| `assets/video/` | recorded with the scripts in the private product repository (`videos/`); shows only what a user sees |
| `assets/games/` | games written by Local Coder, kept exactly as it wrote them |
| `assets/examples/` | pages written or repaired by Local Coder, kept exactly as it left them; `room-bookings/before/` is our own page with three deliberate errors |
| `site/legal_examples.json` | the recorded Legal RAG questions of the Demos page; made with the scripts in the private product repository (`videos/`), never by hand |
| `demos.html`, `research.html`, `assets/css/pages.css` | only by `site/website_pages.py` |
| `docs/index.html`, `docs/demos.html`, `docs/research.html`, `docs/join.html`, `docs/assets/` | only by `site/website_pages.py` |

The generated pages take their header and footer from `join.html`. After a change to the header, the footer or a study, run the script again.

## What the site does not show

The site shows demos and results. It does not show how our own agents work: no code, commands or notebooks, no recorded sessions, no full reports, and no description of prompts, rules, settings or training. The script stops if a generated page links to our code or uses one of the words in `METHODS`. A new study therefore needs its own public text in `PUBLIC`.

## Fetch the changes of the website repository

```bash
git subtree pull --prefix website https://github.com/av1659/local-ai-website.git main --squash
python3 site/website_pages.py
```

## Send our changes

Commit the changes first. Sending requires write access to `av1659/local-ai-website`.

```bash
python3 site/website_pages.py --check
git subtree push --prefix website https://github.com/av1659/local-ai-website.git main
```

Without write access, push to a fork of that repository and open a pull request.

## License

The MIT License of this repository does not cover `website/`. The text, portraits and artwork there belong to their authors.
