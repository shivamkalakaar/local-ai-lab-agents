"""Shared navigation and footer for the public site. Prefix is relative to the current page."""
REPO = "https://github.com/shivamkalakaar/local-ai-lab-agents"

SECTIONS = (("Products", "products"), ("Research", "research"), ("About", "about"),
            ("School", "school"), ("Join Us", "join"))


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
    """One-line site footer; pages that load lab.css style it (.site-foot). The prefix is kept for call compatibility."""
    return (f'<footer class="site-foot"><div class="inner"><span>© 2026 Local AI Lab</span>'
            f'<a href="{REPO}">GitHub</a></div></footer>')
