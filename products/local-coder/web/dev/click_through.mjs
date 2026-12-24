// End-to-end click-through of the chat UI against dev/fake_server.py, with screenshots.
// Needs Node 22+ (global WebSocket), Python 3 and Google Chrome. Run after `npm run build`:
//   node dev/click_through.mjs --out /path/to/screenshots [--static out]
// Hosted flow, as on the live demo: the start page talks only to the broker; when a session is ready the browser
// moves to that session's own origin, which serves the same page and the workspace API.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdir, mkdtemp, readdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const web = fileURLToPath(new URL('..', import.meta.url));
const arg = (name, fallback) => { const i = process.argv.indexOf('--' + name); return i > 0 ? process.argv[i + 1] : fallback; };
const out = path.resolve(arg('out', path.join(web, 'dev', 'screenshots'))), staticDir = path.resolve(arg('static', path.join(web, 'out')));
const chrome = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const wait = ms => new Promise(r => setTimeout(r, ms));
const procs = [], pending = new Map(), errors = [], failures = [], urls = new Map();
let socket, serial = 0;

function launch(file, args) { const p = spawn(file, args, { stdio: ['ignore', 'pipe', 'pipe'] }); procs.push(p); return p; }
async function until(fn, label, timeout = 30000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { const v = await fn(); if (v) return v; await wait(100); }
  throw Error('Timed out waiting for ' + label + (errors.length ? '. Page errors: ' + errors.join(' / ') : ''));
}
function cdp(method, params = {}) {
  return new Promise((resolve, reject) => { const id = ++serial; pending.set(id, { resolve, reject }); socket.send(JSON.stringify({ id, method, params })); });
}
async function js(expression) {
  const r = await cdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
// D is the app's document: the page itself, or the 390 px iframe when one is present.
const D = '(document.querySelector("#phone")?.contentDocument || document)';
const visible = (expr, label, timeout) => until(() => js('!!(' + expr + ')').catch(() => false), label || expr, timeout);
const find = (selector, text) => `[...${D}.querySelectorAll(${JSON.stringify(selector)})].find(e => e.textContent.includes(${JSON.stringify(text)}) && !e.disabled)`;
async function click(selector, text) { const e = text ? find(selector, text) : `${D}.querySelector(${JSON.stringify(selector)})`; await visible(e, 'click ' + selector + ' ' + (text || '')); await js(`(${e}).click()`); }
async function type(selector, text) { await js(`${D}.querySelector(${JSON.stringify(selector)}).focus()`); await cdp('Input.insertText', { text }); }
async function clear(selector) { await js(`(() => { const i = ${D}.querySelector(${JSON.stringify(selector)}); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(i, ''); i.dispatchEvent(new Event('input', { bubbles: true })); })()`); }
async function viewport(width, height) { await cdp('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false }); }
async function scheme(value) { await cdp('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value }] }); await wait(300); }
async function shot(name, clip) {
  await wait(400);
  const image = await cdp('Page.captureScreenshot', { format: 'png', ...(clip ? { clip: { ...clip, scale: 1 } } : {}) });
  await writeFile(path.join(out, name + '.png'), Buffer.from(image.data, 'base64'));
  console.log('saved', name + '.png');
}
async function server(args) {
  const p = launch('python3', [path.join(web, 'dev', 'fake_server.py'), '--static', staticDir, ...args]);
  let log = ''; p.stdout.on('data', d => { log += d; }); p.stderr.on('data', d => { log += d; });
  return until(() => { if (p.exitCode !== null) throw Error(log); return log.match(/http:\/\/127\.0\.0\.1:\d+\/\S*/)?.[0]; }, 'fake server');
}
const origin = () => js('location.origin').catch(() => '');
// After a start, the page moves to the session's own origin.
async function moved(from) { return until(async () => { const o = await origin(); return o && o !== from && o; }, 'the session page', 40000); }
const noSideScroll = () => js(`${D}.documentElement.scrollWidth <= ${D}.defaultView.innerWidth`);
const PHONE = { x: 0, y: 0, width: 390, height: 844 };
async function phone(url) {
  // Headless Chrome will not go below 500 px wide, so the app runs in a 390 x 844 iframe on a same-origin page.
  await viewport(520, 900);
  await cdp('Page.navigate', { url: new URL('/models.json', url).href }); await wait(300);
  await js(`document.open();document.write('<!doctype html><body style="margin:0;background:#888"><iframe id="phone" src="${url}" style="width:390px;height:844px;border:0;display:block"></iframe>');document.close();true`);
  await visible(`${D}.querySelector(".bar")`, 'phone frame');
}

try {
  await mkdir(out, { recursive: true });
  const site = await server(['--port', '0', '--warmup', '7', '--speed', '3', '--ask-after', '4']);
  const siteOrigin = new URL(site).origin;
  const profile = await mkdtemp(path.join(tmpdir(), 'lc-chat-e2e-')), downloads = path.join(profile, 'downloads');
  const browser = launch(chrome, ['--headless=new', '--remote-debugging-port=0', '--disable-extensions', '--no-first-run', '--no-default-browser-check', '--hide-scrollbars', '--user-data-dir=' + profile, 'about:blank']);
  let devtools = '';
  browser.stderr.on('data', d => { devtools += d; });
  const ws = await until(() => devtools.match(/ws:\/\/\S+/)?.[0], 'Chrome');
  const targets = await (await fetch(new URL('/json', ws.replace('ws:', 'http:')).href)).json();
  socket = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data), p = pending.get(m.id);
    if (p) { pending.delete(m.id); m.error ? p.reject(Error(m.error.message)) : p.resolve(m.result); }
    if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    if (m.method === 'Network.responseReceived' && m.params.response.status >= 400) failures.push(m.params.response.status + ' ' + m.params.response.url);
    if (m.method === 'Network.requestWillBeSent') urls.set(m.params.requestId, m.params.request.url);
    if (m.method === 'Network.loadingFailed' && !m.params.canceled) failures.push('failed ' + m.params.errorText + ' ' + urls.get(m.params.requestId));
  };
  await cdp('Page.enable'); await cdp('Runtime.enable'); await cdp('Network.enable');
  await cdp('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloads });

  // 1. Start page: empty state, model picker and start options (1280 px, light).
  await viewport(1280, 800); await scheme('light');
  await cdp('Page.navigate', { url: site });
  await visible(find('h2', 'Start a coding task'), 'empty state');
  await visible(find('.option', 'Example tasks'), 'start options');
  await visible(find('.sourceChip', 'Empty workspace'), 'blank workspace is the default source');
  await shot('01-empty-light-1280');
  await click('.pickerButton');
  await visible(find('.pickerMenu', '197 of 219'), 'picker with the measured score');
  assert.equal(await js(`[...${D}.querySelectorAll('.pickerMenu > button')].length`), 5, 'five models listed');
  assert.equal(await js(`[...${D}.querySelectorAll('.pickerMenu > button:disabled')].length`), 4, 'four models are coming soon');
  assert.equal(await js(`[...${D}.querySelectorAll('.pickerMenu > button:disabled .pmScore b')].length`), 0, 'no score on unmeasured models');
  await shot('02-model-picker-light-1280');
  await cdp('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape' });
  await click('.option', 'Example tasks');
  await click('.example', 'Invoicer');
  await visible(`${D}.querySelector('textarea').value.includes('coupon')`, 'task filled from the example');
  await type('#code', 'DEMO-CODE-0001');
  await shot('03-start-example-light-1280');

  // 2. Cold start ("warming up", estimate from the server), then the session's own page runs the task.
  await click('button[aria-label="Send"]');
  await visible(`${D}.querySelector('.warmCard')`, 'warming card');
  await visible(`${D}.querySelector('.warmCard p')?.textContent.includes('left')`, 'server estimate shown');
  await wait(2000);
  await shot('04-warming-light-1280');
  const sandbox = await moved(siteOrigin);
  await visible(`${D}.querySelector('[data-testid=state]')?.textContent === 'Running'`, 'running state', 40000);
  assert.match(await js(`${D}.querySelector('.you').textContent`), /coupon/, 'the typed task was sent on the session page');
  assert.equal(await js(`!!${D}.querySelector('button[aria-label=Settings]')`), false, 'no settings (Trust) on a hosted session');
  await visible(`${D}.querySelector('[data-testid=prompt]')`, 'ask_user card', 40000);
  assert.equal(await js(`${D}.querySelector('[data-testid=state]').textContent`), 'Waiting for your answer');
  await shot('05-waiting-light-1280');
  await type('[data-testid=prompt] input', 'No, the code change is enough.');
  await click('[data-testid=prompt] button', 'Answer');
  await visible(find('.turnFoot .status', 'Done'), 'done', 60000);
  await visible(`${D}.querySelector('.diffCard .diffText .add')`, 'inline diff');
  await visible(find('.testLine.pass', 'Tests passed'), 'test result line');
  assert.equal(await js(`${D}.querySelector('[data-testid=state]').textContent`), 'Done');
  assert.equal(await js(`[...${D}.querySelectorAll('.note')].some(n => /^Check/.test(n.textContent))`), false, 'harness nudges hidden');
  await shot('06-done-light-1280');

  // 3. Workspace panel: files (Monaco loads now), changes with the diff editor, terminal, download.
  assert.equal(await js('!!document.querySelector("link[data-monaco]")'), false, 'Monaco not loaded before the panel opens');
  await click('.bar .btn', 'Workspace');
  await visible(`${D}.querySelector('.workspace.open .monaco-editor .view-lines')`, 'Monaco file view');
  await click('.tabs button', 'Changes');
  await visible(`${D}.querySelector('.workspace .monaco-diff-editor .view-lines')`, 'Monaco diff view');
  await shot('07-workspace-light-1280');
  await scheme('dark');
  await visible(`${D}.querySelector('.workspace .monaco-diff-editor .view-lines')`, 'diff view in dark');
  await shot('08-workspace-dark-1280');
  const pendingBefore = await js(`[...${D}.querySelectorAll('.workspace .wsList .treeRow')].length`);
  await click('.workspace .btn', 'Accept');
  await until(async () => await js(`[...${D}.querySelectorAll('.workspace .wsList .treeRow')].length`) === pendingBefore - 1, 'change accepted');
  await click('.tabs button', 'Terminal');
  await visible(find('.termBody', 'pytest'), 'terminal output');
  await click('button[aria-label="Download the project as a .zip file"]');
  await until(async () => (await readdir(downloads).catch(() => [])).some(f => f.endsWith('.zip')), 'zip download');
  await click('button[aria-label="Close the workspace"]');
  await shot('09-done-dark-1280');

  // 4. New chat on the session page: a new conversation on the same files (POST /api/new).
  await click('.newChat');
  await visible(find('h2', 'Start a coding task'), 'new conversation');
  await visible(find('.lead', 'invoicer'), 'same workspace');
  assert.equal(await js(`${D}.querySelectorAll('.chatItem').length`), 2, 'both conversations listed');
  await shot('10-new-chat-dark-1280');
  await type('textarea', 'Summarize what changed.');
  await click('button[aria-label="Send"]');
  await visible(find('.turnFoot .status', 'Done'), 'second conversation answered', 20000);
  await click('.chatItem', 'Invoices with a coupon');
  await visible(`${D}.querySelector('.diffCard .diffText .add')`, 'first conversation from this browser');

  // 5. Back on the start page: the session is listed; a refused code; a zip upload, then Stop; a failed cold start.
  await scheme('light');
  await click('.homeLink');
  await until(async () => await origin() === siteOrigin, 'back on the start page');
  await click('.chatItem', 'Invoices with a coupon');
  await visible(find('.readyCard', 'Open the workspace'), 'ready card for a live session');
  await click('.newChat');
  await clear('#code');
  await type('#code', 'BAD');
  await type('textarea', 'Add a --verbose flag to the command-line tool.');
  await click('button[aria-label="Send"]');
  await visible(find('.failCard', 'The invite code is not valid'), 'error card');
  assert.equal(await js(`${D}.querySelector('[data-testid=state]').textContent`), 'Error');
  await shot('11-error-light-1280');

  const archive = path.join(profile, 'project.zip');
  spawnSync('python3', ['-c', 'import shutil,sys; shutil.make_archive(sys.argv[1][:-4], "zip", sys.argv[2], "invoicer")', archive, path.join(web, '..', 'gallery')]);
  await click('.newChat');
  const { root } = await cdp('DOM.getDocument', { depth: -1 });
  const { nodeId } = await cdp('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' });
  await cdp('DOM.setFileInputFiles', { nodeId, files: [archive] });
  await visible(find('.sourceChip', 'project.zip'), 'zip chosen');
  await clear('#code'); await type('#code', 'DEMO-CODE-0001');
  await type('textarea', 'Explain how refunds are computed.');
  await click('button[aria-label="Send"]');
  const zipOrigin = await moved(siteOrigin);
  assert.notEqual(zipOrigin, sandbox, 'each session has its own origin');
  await visible(`${D}.querySelector('[data-testid=state]')?.textContent === 'Running'`, 'zip session running', 40000);
  await click('.btn.stop');
  await visible(find('.turnFoot .status', 'Stopped'), 'stopped', 20000);
  await click('.homeLink');
  await until(async () => await origin() === siteOrigin, 'back on the start page');
  await click('.newChat');
  await click('.option', 'GitHub repository');
  await type('#repo', 'https://github.com/pallets/click');
  await click('.panel .btn', 'Use');
  await visible(find('.sourceChip', 'pallets/click'), 'repository chosen');
  await clear('#code'); await type('#code', 'FAIL');
  await type('textarea', 'Fix the failing boolean flag test.');
  await click('button[aria-label="Send"]');
  await visible(find('.failCard', 'model not ready'), 'cold start failure', 30000);

  // 5b. A typed task with no repository runs in an empty workspace; the new file shows in Changes.
  await click('.newChat');
  await visible(find('.sourceChip', 'Empty workspace'), 'blank source');
  await clear('#code'); await type('#code', 'DEMO-CODE-0001');
  await type('textarea', 'Write a small greeting script.');
  await click('button[aria-label="Send"]');
  await moved(siteOrigin);
  await visible(find('.turnFoot .status', 'Done, changes not tested'), 'blank session done', 40000);
  await visible(find('.diffCard', 'hello.py'), 'new file diff');
  await click('.bar .btn', 'Workspace');
  await click('.tabs button', 'Changes');
  await visible(find('.workspace .wsList .treeRow', 'hello.py'), 'new file in Changes');
  await click('button[aria-label="Close the workspace"]');

  // 6. Phone width (390 px) in an iframe: start page and chat list, then a session page with its chats and workspace.
  await phone(site);
  await visible(find('h2', 'Start a coding task'), 'phone empty state');
  assert.equal(await noSideScroll(), true, 'no horizontal scroll (empty, light)');
  await shot('12-empty-light-390', PHONE);
  await click('button[aria-label="Open the chat list"]');
  await visible(`${D}.querySelector('.sidebar.open')`, 'drawer');
  await wait(300);
  await shot('13-chats-light-390', PHONE);
  await phone(sandbox + '/');
  await click('button[aria-label="Open the chat list"]');
  await click('.chatItem', 'Invoices with a coupon');
  await visible(find('.turnFoot .status', 'Done'), 'stored chat on the phone');
  assert.equal(await noSideScroll(), true, 'no horizontal scroll (chat, light)');
  await shot('14-chat-light-390', PHONE);
  await scheme('dark');
  assert.equal(await noSideScroll(), true, 'no horizontal scroll (chat, dark)');
  await shot('15-chat-dark-390', PHONE);
  await click('.bar .btn', 'Workspace');
  await visible(`${D}.querySelector('.workspace.open .monaco-editor .view-lines')`, 'phone workspace sheet');
  await shot('16-workspace-dark-390', PHONE);
  await click('button[aria-label="Close the workspace"]');
  await click('button[aria-label="Open the chat list"]');
  await click('.newChat');
  await visible(find('h2', 'Start a coding task'), 'phone new chat');
  assert.equal(await noSideScroll(), true, 'no horizontal scroll (empty, dark)');
  await shot('17-empty-dark-390', PHONE);

  // 7. Local mode (like `local-coder serve`): one workspace, no broker, Trust in settings, New chat on the same files.
  await scheme('light'); await viewport(1280, 800);
  const local = await server(['--port', '0', '--local', '--speed', '4', '--ask-after', '0']);
  await cdp('Page.navigate', { url: local });
  await visible(find('.lead', 'invoicer'), 'local empty state');
  assert.equal(await js('!!document.querySelector(".option")'), false, 'no hosted start options in local mode');
  await click('button[aria-label=Settings]');
  await click('.setting input');
  await until(() => js('fetch("/api/session").then(r => r.json()).then(s => s.trusted)'), 'repository trusted');
  await visible('document.querySelector(".setting input").checked', 'Trust shown as on');
  await shot('18-local-settings-light-1280');
  await cdp('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape' });
  await type('textarea', 'Fix the coupon totals and run the tests.');
  await click('button[aria-label="Send"]');
  await visible(find('.turnFoot .status', 'Done'), 'local run done', 60000);
  await shot('19-local-done-light-1280');
  await click('.newChat');
  await visible(find('h2', 'Start a coding task'), 'local new chat');
  assert.equal(await js('document.querySelectorAll(".chatItem").length'), 2, 'local chats listed');
  await click('.chatItem', 'Fix the coupon totals');
  await visible(find('.turnFoot .status', 'Done'), 'earlier local chat');

  assert.deepEqual(errors, [], 'page errors');
  // Expected: refused and missing broker calls, and the event poll that ends when a new conversation starts.
  const unexpected = failures.filter(f => !/\/broker\/api\/(health|start)|favicon|404 \S+\/api\/(events|transport)\?/.test(f));
  assert.deepEqual(unexpected, [], 'failed requests');
  console.log('Click-through passed: start page (blank default, picker with 1 available and 4 coming soon, no unmeasured scores), example start, warming with the server estimate, move to the session origin, auto-sent task, running, waiting for an answer, done with an inline diff and a test line, nudges hidden, no Trust on hosted, workspace files/diff/terminal, accept, zip download, new chat on the same files, return to the start page, refused code, zip upload and Stop on its own origin, GitHub source with a failed cold start, blank workspace, phone layout without horizontal scroll, and local mode with Trust and New chat.');
} catch (error) {
  if (socket?.readyState === WebSocket.OPEN) console.error((await js(`${D}.body.innerText`).catch(() => '')).slice(-3000));
  console.error(error); process.exitCode = 1;
} finally {
  socket?.close();
  for (const p of procs.reverse()) if (p.exitCode === null) p.kill();
  await wait(300);
}
