"""Shared navigation for the public site. Prefix is relative to the current page."""

SECTIONS = (("Products", "products"), ("Research", "research"), ("About", "about"),
            ("School", "school"), ("Join Us", "join"))


def stylesheet(prefix):
    return f'<link rel="stylesheet" href="{prefix}lab-nav.css">'


def navigation(prefix, active=""):
    links = []
    for name, route in SECTIONS:
        current = ' aria-current="page"' if route == active else ""
        links.append(f'<a href="{prefix}{route}/"{current}>{name}</a>')
    return (f'<nav class="lab-nav" aria-label="Main navigation"><div class="lab-nav-inner">'
            f'<a class="lab-brand" href="{prefix}index.html"><span aria-hidden="true"></span>Local AI Lab</a>'
            f'<div class="lab-links">{"".join(links)}</div></div></nav>')
