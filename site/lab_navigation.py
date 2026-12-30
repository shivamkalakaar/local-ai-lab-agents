"""Header, footer and styles that the lessons and reports share with the lab's website (website/, see WEBSITE.md).
Prefix is relative to the current page."""

# Same typefaces as website/, with the heavier Inter weights that lessons and reports use.
FONTS = ("https://fonts.googleapis.com/css2?family=Alegreya:ital,wght@0,400;0,500;0,700;1,400;1,500"
         "&family=Inter:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Source+Serif+4:wght@600&display=swap")

# Name, address and section key. The order is that of the website's menu.
LINKS = (("About", "index.html#about", ""), ("People", "index.html#people", ""), ("Principles", "index.html#principles", ""),
         ("Partners", "index.html#partners", ""), ("FAQ", "index.html#faq", ""), ("Demos", "demos.html", "demos"),
         ("Research", "research.html", "research"), ("Learn", "school/", "school"))

MOON = ('<svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true"><path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z"/></svg>')
SUN = ('<svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
       'aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6'
       'M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></svg>')


def stylesheet(prefix):
    """Fonts, tokens and the theme choice. The script runs before the first paint and reads the choice that the website saves."""
    return ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            f'<link rel="stylesheet" href="{FONTS.replace("&", "&amp;")}">'
            f'<link rel="stylesheet" href="{prefix}lab-nav.css">'
            '<script>try{var t=localStorage.getItem("theme");if(t==="dark"||t==="light")document.documentElement.setAttribute("data-theme",t)}catch(e){}</script>'
            f'<script defer src="{prefix}lab-nav.js"></script>')


def navigation(prefix, active=""):
    links = "".join(f'<a href="{prefix}{route}"{" aria-current=" + chr(34) + "page" + chr(34) if key and key == active else ""}>{name}</a>'
                    for name, route, key in LINKS)
    return (f'<header class="lab-nav"><div class="lab-nav-inner"><a class="lab-brand" href="{prefix}index.html">Local AI Lab</a>'
            f'<nav class="lab-links" aria-label="Main">{links}<a class="lab-cta" href="{prefix}join.html">Join Us</a></nav>'
            f'<button class="lab-theme" type="button" aria-label="Switch between light and dark theme">{MOON}{SUN}</button></div></header>')


def footer(prefix):
    items = "".join(f'<li><a href="{prefix}{route}">{name}</a></li>' for name, route, _ in LINKS)
    return ('<footer class="lab-foot"><div class="lab-foot-inner"><div class="lab-foot-top"><div><p class="lab-foot-brand">The Local AI Lab</p>'
            '<p class="lab-foot-desc">The full stack to run AI on your own computers: hardware, open models, agents and training. '
            f'A student lab at Stanford University.</p></div><div><p class="lab-foot-head">Explore</p><ul>{items}'
            f'<li><a href="{prefix}join.html">Get involved</a></li></ul></div></div>'
            '<div class="lab-foot-bottom"><span>© 2026 The Local AI Lab</span><span>Stanford University</span></div></div></footer>')


def moved_page(target, title, anchors=None):
    """A stub left at a page's former address: canonical link, redirect that keeps the #anchor, meta refresh for
    readers without scripts, and a plain link. target is relative to the stub. anchors maps old #anchors to new ones."""
    import json
    page, _, place = target.partition("#")
    names = json.dumps(anchors or {}, separators=(",", ":"))
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<title>{title} · Local AI Lab</title>\n'
            f'<meta name="robots" content="noindex"><link rel="canonical" href="{target}">\n'
            f'<script>var h=location.hash.slice(1),m={names};h=m[h]||h||"{place}";location.replace("{page}"+(h?"#"+h:""));</script>\n'
            f'<noscript><meta http-equiv="refresh" content="0; url={target}"></noscript></head>\n'
            f'<body><p>This page has moved to <a href="{target}">{title}</a>.</p></body></html>\n')
