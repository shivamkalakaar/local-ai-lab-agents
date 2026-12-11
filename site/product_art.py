"""Write the two product illustrations (flat, square, no text) into docs/products/img/.

    python3 site/product_art.py
"""
import math, sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs" / "products" / "img"

def svg(title, desc, style, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 1200" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{title}</title>\n<desc id="d">{desc}</desc>\n<style>{style}</style>\n{body}</svg>\n')

# ---------- Local Coder: graph paper, braces, code lines, a model circle on a machine stack, one looping line ----------
coder_style = """
.ground{fill:#d4e2d4}.paper{fill:#f8f7f2}.frame{stroke:#1b1c1a;stroke-width:10}.grid{fill:none;stroke:#e3e8df;stroke-width:3}
.ink{fill:#1b1c1a}.line{fill:none;stroke:#1b1c1a;stroke-width:10;stroke-linecap:round;stroke-linejoin:round}
.brace{fill:none;stroke:#1b1c1a;stroke-width:24;stroke-linejoin:miter;stroke-linecap:butt}
.bar{fill:#b9c8bb}.accent{fill:#3e6b52}.check{fill:none;stroke:#f8f7f2;stroke-width:10;stroke-linecap:round;stroke-linejoin:round}
.sky{fill:#d6e3ea}.term{fill:#1b1c1a}.termbar{fill:#5f6b62}.termok{fill:#9cc8a9}.prompt{fill:none;stroke:#9cc8a9;stroke-width:10;stroke-linecap:round;stroke-linejoin:round}
@media (prefers-color-scheme:dark){
.ground{fill:#2a3a2e}.paper{fill:#1a1c19}.frame{stroke:#ecebe5}.grid{stroke:#262b25}.ink{fill:#ecebe5}.line{stroke:#ecebe5}.brace{stroke:#ecebe5}
.bar{fill:#4a5a4d}.accent{fill:#9cc8a9}.check{stroke:#121311}.sky{fill:#26333b}.term{fill:#121311}.termbar{fill:#4a5a4d}}
"""
grid = " ".join([f"M{x} 150V790" for x in range(170, 820, 50)] + [f"M120 {y}H820" for y in range(200, 790, 50)])
bars = [(320, 300, 200), (360, 352, 230), (360, 404, 160), None, (360, 508, 120), (320, 560, 250), (320, 612, 140)]
code = "".join(f'<rect class="bar" x="{x}" y="{y}" width="{w}" height="24" rx="12"/>' for b in bars if b for x, y, w in [b])
units = "".join(
    f'<rect class="paper frame" x="660" y="{y}" width="420" height="80" rx="14"/>'
    f'<circle class="{"accent" if i == 0 else "ink"}" cx="706" cy="{y + 40}" r="12"/>'
    f'<rect class="bar" x="880" y="{y + 26}" width="150" height="9" rx="4.5"/><rect class="bar" x="880" y="{y + 45}" width="150" height="9" rx="4.5"/>'
    for i, y in enumerate((840, 940, 1040)))
coder_body = f"""<rect class="ground" width="1200" height="1200"/>
<rect class="sky" x="940" y="250" width="200" height="200"/>
<rect class="paper" x="120" y="150" width="700" height="640"/>
<path class="grid" d="{grid}"/>
<rect class="frame" x="120" y="150" width="700" height="640" fill="none"/>
<path class="brace" d="M300 270H262V440L228 470L262 500V670H300"/>
<path class="brace" d="M640 270H678V440L712 470L678 500V670H640"/>
{code}
<rect class="accent" x="360" y="456" width="200" height="24" rx="12"/>
<rect class="accent" x="584" y="440" width="56" height="56" rx="6"/>
<path class="check" d="M597 469L608 480L628 456"/>
<rect class="term frame" x="140" y="870" width="400" height="230" rx="16"/>
<path class="prompt" d="M182 922L204 940L182 958"/>
<rect class="termbar" x="228" y="930" width="160" height="20" rx="10"/>
<rect class="termbar" x="182" y="984" width="250" height="20" rx="10"/>
<rect class="termok" x="182" y="1038" width="120" height="20" rx="10"/>
{units}
<circle class="ink" cx="1040" cy="780" r="36"/>
<path class="line" d="M1040 744C1040 640 1075 540 1000 540A70 70 0 0 1 1000 400A70 70 0 0 1 1000 540C900 540 800 468 640 468"/>
"""
(OUT / "local-coder-art.svg").write_text(svg(
    "Local Coder",
    "A line leaves a circle resting on a stack of machine units, loops once, and ends at a green square with a check mark beside a highlighted line of code. The code sits between two braces on a sheet of graph paper; a terminal window below shows a passing result.",
    coder_style, coder_body))

# ---------- Legal RAG: three tilted sheets, one highlighted sentence, a lens magnifying it, one connecting line ----------
legal_style = """
.ground{fill:#ece2cd}.paper{fill:#f8f7f2}.frame{stroke:#1b1c1a;stroke-width:10}.ink{fill:#1b1c1a}
.line{fill:none;stroke:#1b1c1a;stroke-width:10;stroke-linecap:round;stroke-linejoin:round}.ring{fill:none;stroke:#1b1c1a;stroke-width:10}
.handle{fill:none;stroke:#1b1c1a;stroke-width:34;stroke-linecap:round}
.bar{fill:#cfc7b5}.accent{fill:#3e6b52}.hl{fill:#f8f7f2}.lilac{fill:#ddd8e8}.sky{fill:#d6e3ea}
@media (prefers-color-scheme:dark){
.ground{fill:#3a3428}.paper{fill:#1a1c19}.frame{stroke:#ecebe5}.ink{fill:#ecebe5}.line{stroke:#ecebe5}.ring{stroke:#ecebe5}.handle{stroke:#ecebe5}
.bar{fill:#4c4a42}.accent{fill:#9cc8a9}.hl{fill:#121311}.lilac{fill:#322e3c}.sky{fill:#26333b}}
"""
WIDTHS = [360, 320, 380, 300, 350, 300, 370, 280, 340, 250, 310]
HL = 5  # the cited sentence on the front sheet

def sheet(cx, cy, angle, highlight):
    rows = []
    for i, w in enumerate(WIDTHS):
        y = -200 + 44 * i
        if highlight and i == HL:
            rows.append(f'<rect class="accent" x="-206" y="{y - 24}" width="412" height="48" rx="6"/>'
                        f'<rect class="hl" x="-180" y="{y - 10}" width="{w}" height="20" rx="10"/>')
        else:
            rows.append(f'<rect class="bar" x="-180" y="{y - 10}" width="{w}" height="20" rx="10"/>')
    return (f'<g transform="translate({cx} {cy}) rotate({angle})"><rect class="paper frame" x="-230" y="-300" width="460" height="600" rx="10"/>'
            f'<rect class="ink" x="-180" y="-264" width="180" height="26" rx="13"/>{"".join(rows)}</g>')

def world(cx, cy, angle, x, y):
    a = math.radians(angle)
    return cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)

ex, ey = world(560, 700, -2, 212, -200 + 44 * HL)  # just past the right end of the highlighted band
lx, ly = 900 - 150 * math.cos(math.radians(45)), 300 + 150 * math.sin(math.radians(45))
legal_body = f"""<rect class="ground" width="1200" height="1200"/>
<g transform="translate(-40 0)">
<rect class="lilac" x="960" y="110" width="190" height="190"/>
<rect class="sky" x="930" y="880" width="170" height="170"/>
{sheet(500, 600, -10, False)}
{sheet(640, 640, 6, False)}
{sheet(560, 700, -2, True)}
<path class="handle" d="M1012 412L1092 492"/>
<circle class="paper" cx="900" cy="300" r="150"/>
<clipPath id="lens"><circle cx="900" cy="300" r="145"/></clipPath>
<g clip-path="url(#lens)">
<rect class="bar" x="780" y="200" width="260" height="26" rx="13"/>
<rect class="accent" x="740" y="266" width="330" height="68" rx="8"/>
<rect class="hl" x="780" y="287" width="220" height="26" rx="13"/>
<rect class="bar" x="780" y="374" width="180" height="26" rx="13"/>
</g>
<circle class="ring" cx="900" cy="300" r="150"/>
<path class="line" d="M{lx:.0f} {ly:.0f}C700 500 900 600 846 676C820 710 {ex + 24:.0f} {ey:.0f} {ex:.0f} {ey:.0f}"/>
<circle class="ink" cx="{ex:.0f}" cy="{ey:.0f}" r="14"/>
</g>
"""
(OUT / "legal-rag-art.svg").write_text(svg(
    "Legal RAG",
    "Three tilted document pages, one sentence on the front page highlighted in green. A magnifying lens shows the same sentence enlarged, and a single line runs from the lens to the highlighted sentence.",
    legal_style, legal_body))
print("ok", ex, ey, lx, ly)
