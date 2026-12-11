"""Shared navigation and footer for the public site. Prefix is relative to the current page."""
from html import escape

REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"

SECTIONS = (("Products", "products"), ("Research", "research"), ("About", "about"),
            ("School", "school"), ("Join Us", "join"))

FOOTER = (
    ("Products", (("Local Coder", "products/local-coder.html"), ("Legal RAG", "products/legal-rag.html"),
                  ("Try Local Coder", "demo/"))),
    ("Research", (("Studies", "research/#studies"), ("Reports", "research/#reports"),
                  ("Agent Studio", "research/agent-studio.html"))),
    ("School", (("Agent Engineering School", "school/"), ("12 rules for building agents", "research/playbook.html"))),
    ("Lab", (("About", "about/"), ("Join us", "join/"), ("Source on GitHub", REPO))),
)


def stylesheet(prefix):
    return f'<link rel="stylesheet" href="{prefix}lab-nav.css">'


def navigation(prefix, active=""):
    links = []
    for name, route in SECTIONS:
        current = ' aria-current="page"' if route == active else ""
        links.append(f'<a href="{prefix}{route}/"{current}>{name}</a>')
    links.append(f'<a class="lab-cta" href="{prefix}demo/">Try Local Coder</a>')
    return (f'<nav class="lab-nav" aria-label="Main navigation"><div class="lab-nav-inner">'
            f'<a class="lab-brand" href="{prefix}index.html"><span aria-hidden="true"></span>Local AI Lab</a>'
            f'<div class="lab-links">{"".join(links)}</div></div></nav>')


def footer(prefix):
    """Site footer with link columns; pages that load lab.css style it (.site-foot)."""
    columns = "".join(
        f'<div><h2>{escape(title)}</h2><ul>'
        + "".join(f'<li><a href="{url if url.startswith("http") else prefix + url}">{escape(label)}</a></li>' for label, url in links)
        + "</ul></div>"
        for title, links in FOOTER)
    return (f'<footer class="site-foot"><div class="inner"><div><a class="brand" href="{prefix}index.html">Local AI Lab</a>'
            f'<p>Open-source agents for self-hosted language models.</p></div>{columns}'
            f'<p class="legal">© 2026 Local AI Lab</p></div></footer>')
