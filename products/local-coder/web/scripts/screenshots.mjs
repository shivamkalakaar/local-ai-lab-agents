// C2 browser test of the real CLI (`local-coder serve --scripted`) on a disposable starter copy, with screenshots.
// Run with Node 22+ after npm run build and uv sync:
//   node scripts/screenshots.mjs [--out dir] [--static web/out]
// --out defaults to the product's screenshots/ folder; --static serves another export through LOCAL_CODER_STATIC.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { cp, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const product = fileURLToPath(new URL('../../', import.meta.url));
const arg = (name, fallback) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; };
const chrome = process.env.CHROME_PATH || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
const scratch = await mkdtemp(path.join(tmpdir(), 'local-coder-c2-'));
const repo = path.join(scratch, 'pacekit'), profile = path.join(scratch, 'chrome');
const images = path.resolve(arg('out', path.join(product, 'screenshots')));
const staticDir = arg('static', '') && path.resolve(arg('static'));
const wait = ms => new Promise(r => setTimeout(r, ms));
const procs = [], pending = new Map(), errors = [], failures = [];
let socket, frameHost, serial = 0;
function launch(file, args, options = {}) {
  const child = spawn(file, args, { stdio: ['ignore', 'pipe', 'pipe'], ...options });
  child.on('error', e => errors.push(e.message)); procs.push(child); return child;
}
async function until(fn, label, timeout = 18000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { const value = await fn(); if (value) return value; await wait(90); }
  throw Error('Timed out waiting for ' + label + '. ' + errors.join(' / '));
}
function cdp(method, params = {}) {
  return new Promise((resolve, reject) => { const id = ++serial; pending.set(id, { resolve, reject }); socket.send(JSON.stringify({ id, method, params })); });
}
async function js(expression) {
  const r = await cdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
const visible = expr => until(() => js(expr).catch(() => false), expr);
const click = expr => js('(' + expr + ').click()');
const button = (label, scope = 'document') => '[...' + scope + '.querySelectorAll("button")].find(b=>b.textContent.trim()===' + JSON.stringify(label) + ' && !b.disabled)';
async function press(label, scope) { const b = button(label, scope); await visible('!!(' + b + ')'); await click(b); }
async function shot(name) {
  await wait(250);
  const image = await cdp('Page.captureScreenshot', { format: 'png' });
  await writeFile(path.join(images, name + '.png'), Buffer.from(image.data, 'base64'));
}
async function sendMessage(text) {
  await js('document.querySelector("textarea").focus()');
  await cdp('Input.insertText', { text });
  await click('document.querySelector("button[aria-label=Send]")');
}
const status = label => `[...document.querySelectorAll(".turnFoot .status")].at(-1)?.textContent === ${JSON.stringify(label)}`;
const openWorkspace = async () => { const b = '[...document.querySelectorAll(".bar .btn")].find(b=>b.textContent.startsWith("Workspace"))'; await visible('!!(' + b + ')'); await click(b); };
const row = file => `document.querySelector(".workspace .wsList .treeRow[title='${file}']")`;
try {
  await cp(path.join(product, 'starter'), repo, { recursive: true }); await mkdir(images, { recursive: true });
  // The example also writes a log file, so one shell command changes a file that has no diff event.
  const example = path.join(repo, 'pacekit', 'example.py');
  await writeFile(example, (await readFile(example, 'utf8')).replace('    print(', '    open("runs.log", "a").write("25 km in 5 min\\n")\n    print('));
  const cli = process.env.LOCAL_CODER_CLI || path.join(product, '.venv/bin/local-coder');
  const env = { ...process.env, PATH: path.dirname(cli) + path.delimiter + process.env.PATH };
  const args = ['serve', '--scripted', '--port', '0', '--workspace', repo, '--state-dir', path.join(scratch, 'state'), '--test-command', 'python -m unittest discover -s tests'];
  if (staticDir) { // serve another export: a throwaway package layout with the export as coder/static
    const pkg = path.join(scratch, 'pkg');
    await cp(path.join(product, 'coder'), path.join(pkg, 'coder'), { recursive: true, filter: s => !s.includes('__pycache__') && !s.endsWith(path.join('coder', 'static')) });
    await cp(staticDir, path.join(pkg, 'coder', 'static'), { recursive: true });
    env.PYTHONPATH = pkg;
  }
  const server = launch(staticDir ? path.join(path.dirname(cli), 'python') : cli, staticDir ? ['-m', 'coder.cli', ...args] : args, { env });
  let logs = '';
  server.stdout.on('data', d => { logs += d; }); server.stderr.on('data', d => { logs += d; });
  const login = await until(() => {
    if (server.exitCode !== null) throw Error(logs.replace(/token=\S+/g, 'token=[redacted]'));
    return logs.match(/http:\/\/127\.0\.0\.1:\d+\/\?token=[A-Za-z0-9_-]{43}(?=\s)/)?.[0];
  }, 'server');
  const url = new URL(login).origin, access = new URL(login).searchParams.get('token');
  const browser = launch(chrome, ['--headless=new', '--remote-debugging-port=0', '--disable-background-networking', '--disable-extensions',
    '--no-first-run', '--no-default-browser-check', '--user-data-dir=' + profile, 'about:blank']);
  const devPort = await until(async () => { if (browser.exitCode !== null) throw Error('Chrome exited ' + browser.exitCode); try { return (await readFile(path.join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0]; } catch { return null; } }, 'Chrome');
  const targets = await (await fetch('http://127.0.0.1:' + devPort + '/json')).json();
  socket = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data), p = pending.get(m.id);
    if (p) { pending.delete(m.id); if (m.error) p.reject(Error(m.error.message)); else p.resolve(m.result); }
    if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    if (m.method === 'Network.responseReceived' && m.params.response.status >= 400) failures.push(m.params.response.status + ' ' + m.params.response.url);
  };
  await cdp('Page.enable'); await cdp('Runtime.enable'); await cdp('Network.enable');
  await cdp('Page.addScriptToEvaluateOnNewDocument', { source:
    "window.editorWorkers=[];window.Worker=class extends Worker{constructor(url,options){super(url,options);window.editorWorkers.push(new URL(url,location.href).href);}}"
  });
  await cdp('Emulation.setDeviceMetricsOverride', { width: 1420, height: 890, deviceScaleFactor: 1, mobile: false });
  await cdp('Page.navigate', { url: login });
  await visible('document.querySelector(".lead")?.textContent.includes("pacekit")');
  // Files before the first request; Monaco loads with the panel.
  await openWorkspace();
  await visible('!!document.querySelector(".workspace.open .monaco-editor .view-lines")');
  await visible('!!document.querySelector(".workspace .treeRow[title=\'pacekit/pace.py\']")');
  await shot('file-tree');
  await click('document.querySelector("button[aria-label=\'Close the workspace\']")');
  // Settings: Trust (local mode only).
  await click('document.querySelector("button[aria-label=Settings]")');
  await click('document.querySelector(".setting input")');
  await until(() => js('fetch("/api/session").then(r=>r.json()).then(s=>s.trusted)'), 'trusted');
  await cdp('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape' });
  await sendMessage('Fix the pace calculation');
  await visible('document.querySelector("[data-testid=prompt]")?.textContent.includes("python -m pacekit.example")');
  await shot('approval');
  await press('Approve');
  await visible('document.querySelector("[data-testid=prompt]")?.textContent.includes("unittest discover")');
  await press('Approve');
  await visible(status('Done'));
  await visible('[...document.querySelectorAll(".testLine.pass")].some(e=>e.textContent.includes("Tests passed"))');
  // The command's own edit: listed under the command, counted for the turn, and reviewable with a diff.
  await visible('document.querySelector(".changedFiles")?.textContent.includes("runs.log")');
  await visible('document.querySelector(".turnFoot")?.textContent.includes("3 files changed")');
  await shot('chat');
  await press('Review changes');
  await visible('!!' + row('runs.log'));
  await click(row('pacekit/pace.py'));
  await visible('!!document.querySelector(".monaco-diff-editor .line-insert")');
  await visible('window.editorWorkers.some(u=>u===location.origin+"/editor/worker.js")');
  await shot('diff-review');
  await press('Reject');
  await until(async () => !(await readFile(path.join(repo, 'pacekit/pace.py'), 'utf8')).includes('raise ValueError'), 'file rejection');
  await click(row('README.md'));
  await visible('document.querySelector(".crumb")?.textContent.includes("README.md")');
  await press('Accept');
  await visible('document.querySelector(".crumb")?.textContent.includes("runs.log")');
  await visible('!!document.querySelector(".monaco-diff-editor .line-insert")');
  await press('Accept');
  await visible('document.querySelector(".editorEmpty")?.textContent.includes("All changes reviewed")');
  await press('Terminal');
  await visible('document.querySelector(".termBody")?.textContent.includes("OK")');
  await click('document.querySelector("button[aria-label=\'Close the workspace\']")');
  await press('Restore files'); await press('Restore files', 'document.querySelector(".confirm")');
  await until(async () => !(await readFile(path.join(repo, 'README.md'), 'utf8')).includes('must be positive'), 'turn restore');
  await until(async () => !(await stat(path.join(repo, 'runs.log')).catch(() => null)), 'restore removes the logged file');
  await sendMessage('Ask me which file to inspect.');
  await visible('document.querySelector("[data-testid=prompt]")?.textContent.includes("Which file")');
  await press('Stop'); await visible(status('Stopped'));
  const transport = () => js('fetch("/api/session").then(r=>r.json()).then(s=>fetch("/api/stats?session_id="+s.session_id)).then(r=>r.json()).then(s=>s.transport)');
  await cdp('Page.navigate', { url: url + '/?transport=sse' });
  await visible('document.querySelectorAll(".turn").length===2');
  await until(async () => await transport() === 'sse', 'replay over SSE');
  await cdp('Network.setBlockedURLs', { urls: ['*/api/events?*transport=sse*'] });
  await cdp('Page.navigate', { url: url + '/?transport=sse' });
  await visible('document.querySelectorAll(".turn").length===2');
  await until(async () => await transport() === 'long-poll', 'fallback to long-poll', 30000);
  await cdp('Network.setBlockedURLs', { urls: [] });
  await cdp('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await openWorkspace();
  await press('Files');
  await visible('document.querySelector(".workspace .treeRow")?.getBoundingClientRect().width>0');
  assert.equal(await js('document.documentElement.scrollWidth<=innerWidth'), true);
  await click('document.querySelector("button[aria-label=\'Close the workspace\']")');
  const stats = await js('fetch("/api/session").then(r=>r.json()).then(s=>fetch("/api/stats?session_id="+s.session_id)).then(r=>r.json())');
  assert(Object.values(stats.checks).every(Boolean), JSON.stringify(stats));
  // New chat: a new conversation on the same files.
  await cdp('Emulation.setDeviceMetricsOverride', { width: 1420, height: 890, deviceScaleFactor: 1, mobile: false });
  await click('document.querySelector(".newChat")');
  await visible('[...document.querySelectorAll("h2")].some(h=>h.textContent.includes("Start a coding task")) && document.querySelectorAll(".chatItem").length===2');
  await cdp('Page.navigate', { url: 'about:blank' });
  await cdp('Network.clearBrowserCookies');
  const headers = { 'X-Local-Coder-Token': access, 'Content-Type': 'application/json' };
  const info = await (await fetch(url + '/api/session', { headers })).json();
  await fetch(url + '/api/transport', { method: 'POST', headers, body: JSON.stringify({ session_id: info.session_id, transport: 'sse' }) });
  // localhost embeds 127.0.0.1 across sites. This frame has no existing login cookie.
  frameHost = createServer((_req, res) => {
    res.setHeader('Content-Type', 'text/html'); res.end('<iframe src="' + login + '#access=' + access + '"></iframe>');
  });
  await new Promise(resolve => frameHost.listen(0, '127.0.0.1', resolve));
  await cdp('Page.navigate', { url: 'http://localhost:' + frameHost.address().port });
  await until(async () => (await (await fetch(url + '/api/stats?session_id=' + info.session_id, { headers })).json()).transport === 'long-poll', 'authenticated cross-site iframe');
  assert.equal(errors.length, 0, errors.join('\n'));
  // Expected: the event poll that ends when the new conversation starts, and the broker probe of a page opened
  // without a workspace link (a local server has no broker, so the page stays in local mode).
  assert.deepEqual(failures.filter(u => !u.endsWith('/favicon.ico') && !/^404 \S+\/api\/(events|transport)\?|^404 \S+\/broker\/api\/health$/.test(u)), []);
  await cdp('Network.clearBrowserCookies');
  await cdp('Page.navigate', { url });
  await visible('document.querySelector(".notice")?.textContent.includes("Open the private link")');
  for (const name of ['file-tree', 'approval', 'chat', 'diff-review']) assert((await stat(path.join(images, name + '.png'))).size > 10000);
  console.log('Browser passed: file tree, Trust setting, approval, tests, shell edit listed and reviewed, Reject, Accept, Restore, Stop, replay over SSE, fallback to long-poll, phone workspace, New chat, authenticated cross-site iframe and sign-in notice.', JSON.stringify(stats.checks));
} catch (error) {
  if (socket?.readyState === WebSocket.OPEN) {
    console.error((await js('document.body.innerText').catch(() => '')).slice(-4000));
    await shot('failure').catch(() => {});
  }
  throw error;
} finally {
  frameHost?.close();
  socket?.close();
  for (const proc of procs.reverse()) if (proc.exitCode === null) { proc.kill(); await Promise.race([new Promise(r => proc.once('exit', r)), wait(3000)]); }
  await rm(scratch, { recursive: true, force: true, maxRetries: 4, retryDelay: 250 });
}
