// WCAG 2.2 contrast of every text and background pair used by the interface, in both themes.
// Reads app/tokens.css, prints a table and exits with status 1 if any pair is below 4.5:1 (AA, normal text).
import { readFile } from 'node:fs/promises';

const css = await readFile(new URL('../app/tokens.css', import.meta.url), 'utf8');
function block(selector) {
  const start = css.indexOf(selector + ' {');
  if (start < 0) throw Error('Missing token block ' + selector);
  const body = css.slice(css.indexOf('{', start) + 1, css.indexOf('}', start));
  return Object.fromEntries([...body.matchAll(/--([\w-]+):\s*(#[0-9a-f]{6})/gi)].map(m => [m[1], m[2]]));
}
const themes = { light: block(':root'), dark: { ...block(':root'), ...block(':root[data-theme=dark]') } };

// [text, background, where the pair appears]
const pairs = [
  ['ink', 'paper', 'body text, claims, passages'],
  ['ink', 'surface', 'query text, document reader'],
  ['ink', 'tint', 'retrieval steps, hovered rows'],
  ['muted', 'paper', 'sources, metrics, notices'],
  ['muted', 'surface', 'placeholder, reader footer, empty reader'],
  ['muted', 'tint', 'step counts and summaries'],
  ['wine', 'paper', 'links, panel icons, hovered titles'],
  ['wine', 'surface', 'accent text in the reader'],
  ['wine', 'tint', 'active mode, citation chips'],
  ['on-wine', 'wine', 'primary button, selected chip'],
  ['on-wine', 'wine-strong', 'primary button on hover'],
  ['ink', 'mark', 'hit sentences'],
  ['ink', 'selected', 'selected citation'],
  ['warning', 'paper', 'unsupported claims, errors'],
  ['warning', 'surface', 'errors in the reader'],
];

function luminance(hex) {
  const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map(c => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function ratio(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

let failures = 0;
console.log('| Text | Background | Use | Light | Dark |\n|---|---|---|---|---|');
for (const [fg, bg, use] of pairs) {
  const cells = Object.values(themes).map(t => {
    if (!t[fg] || !t[bg]) throw Error(`Missing token --${fg} or --${bg}`);
    const value = ratio(t[fg], t[bg]);
    if (value < 4.5) failures++;
    return `${value.toFixed(2)}${value < 4.5 ? ' FAIL' : ''}`;
  });
  console.log(`| --${fg} | --${bg} | ${use} | ${cells.join(' | ')} |`);
}
if (failures) { console.error(failures + ' pair(s) below 4.5:1'); process.exit(1); }
console.log('All pairs meet WCAG AA (4.5:1) in light and dark themes.');
