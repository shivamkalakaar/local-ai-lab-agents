// Node 22+, a local Chromium binary, and the export produced by npm run build.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { once } from 'node:events';
import { setTimeout as wait } from 'node:timers/promises';
import { evidence, mock } from './mock.mjs';

const profile = await mkdtemp(join(tmpdir(), 'legal-rag-ui-'));
const { server, windows, state } = mock();
const pending = new Map();
const errors = [];
const requested = new Set();
let socket, chrome, id = 0;
async function until(fn, label) {
  const deadline = Date.now() + 15000;
  while (Date.now() < deadline) { const value = await fn(); if (value) return value; await wait(45); }
  throw Error('Timed out waiting for ' + label);
}
function cdp(method, params={}) {
  const key = ++id;
  return new Promise((resolve,reject) => { pending.set(key,{resolve,reject}); socket.send(JSON.stringify({id:key,method,params})); });
}
async function js(expression) {
  const value = await cdp('Runtime.evaluate', {expression,returnByValue:true,awaitPromise:true});
  if (value.exceptionDetails) throw Error(value.exceptionDetails.exception?.description || value.exceptionDetails.text);
  return value.result.value;
}
const visible = code => until(() => js('Boolean(' + code + ')'), code);
async function click(selector) {
  const elem = `document.querySelector(${JSON.stringify(selector)})`;
  await visible(`!!${elem} && !${elem}.disabled && ${elem}.getBoundingClientRect().height > 0`);
  await js(elem + '.click()');
}
async function snapshot(name) {
  await wait(120);
  const result = await cdp('Page.captureScreenshot', {format:'png'});
  await writeFile(new URL('../verification/' + name + '.png', import.meta.url), Buffer.from(result.data,'base64'));
}
async function checkEvidence() {
  const m = 'document.querySelector(\'mark[data-selected="true"]\')';
  await visible(`${m}?.textContent === ${JSON.stringify(evidence)}`);
  await visible(`(()=>{const a=${m}.getBoundingClientRect(), b=document.querySelector('.reader-scroll').getBoundingClientRect(); return a.top>=b.top-2 && a.bottom<=b.bottom+2})()`);
  assert.ok(await js("document.querySelectorAll('.text-block').length < 30"));
  assert.ok(await js("document.documentElement.scrollWidth <= window.innerWidth"));
}
try {
  server.listen(0,'127.0.0.1'); await once(server,'listening');
  const binary = process.env.CHROME_PATH || (process.platform === 'darwin'
    ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
  chrome = spawn(binary, ['--headless','--disable-background-networking','--disable-extensions','--no-first-run',
    '--no-default-browser-check','--remote-debugging-port=0','--user-data-dir=' + profile,'about:blank'],{stdio:'ignore'});
  chrome.on('error', err => errors.push(err.message));
  const port = await until(async () => {
    if (chrome.exitCode !== null || chrome.signalCode || errors.length) throw Error('Chrome could not start. ' + errors.join(', '));
    try { return (await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]; } catch { return null; }
  }, 'Chrome');
  const targets = await (await fetch('http://127.0.0.1:' + port + '/json')).json();
  socket = new WebSocket(targets.find(v=>v.type === 'page').webSocketDebuggerUrl);
  await once(socket,'open');
  socket.onmessage = ({data}) => {
    const message = JSON.parse(data), task = pending.get(message.id);
    if (task) {
      pending.delete(message.id);
      if (message.error) task.reject(Error(message.error.message)); else task.resolve(message.result);
    }
    if (message.method === 'Network.requestWillBeSent') requested.add(message.params.request.url);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text);
    if (message.method === 'Network.responseReceived' && message.params.response.status >= 400
      && !message.params.response.url.endsWith('/favicon.ico')) errors.push(message.params.response.url);
  };
  await cdp('Runtime.enable'); await cdp('Page.enable'); await cdp('Network.enable');
  for (const [width,height,theme] of [[1340,900,'light'],[1340,900,'dark'],[390,844,'light'],[390,844,'dark']]) {
    const base = width + '-' + theme;
    await cdp('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:width===390});
    await cdp('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:theme}]});
    await cdp('Page.navigate',{url:'http://127.0.0.1:' + server.address().port});
    await visible(`document.documentElement?.dataset.theme === '${theme}' && document.querySelector('.documents button')`);
    // The self-hosted faces must load from this origin (no third-party font requests; checked after the loop).
    await visible(`document.fonts.status === 'loaded' && ['Source Serif 4','Instrument Sans'].every(name =>
      [...document.fonts].some(f => f.family.replace(/["']/g, '') === name && f.status === 'loaded'))`);
    await js('document.querySelector("[aria-label=Query]").focus()');
    await cdp('Input.insertText',{text:'When must confidential materials be returned?'});
    await click('.action');
    await visible('document.querySelector(".passage mark")?.textContent === ' + JSON.stringify(evidence));
    if (width===390 && theme==='light') await snapshot(base + '-results');
    await click('.citation');
    await checkEvidence();
    await snapshot(base + '-source');
    assert.ok(windows.at(-1)[0] > 100000);
    await click('[aria-label="Next window"]');
    await visible(`document.querySelector('.window-nav span') && !document.querySelector('mark[data-selected="true"]')`);
    if (width===390) await click('.back');
    await click('.switch button:nth-child(2)');
    await js("const modeSelector=document.querySelector('select'); modeSelector.value='agent'; modeSelector.dispatchEvent(new Event('change',{bubbles:true}))");
    await click('.action');
    await visible("document.querySelector('.trace summary')?.textContent.includes('1')");
    assert.equal(state.answerMode,'agent');
    assert.ok(!(await js("document.querySelector('.claim')")));
    await js("document.querySelector('.trace summary').click()");
    await visible(`[...document.fonts].some(f => f.family.replace(/["']/g, '') === 'JetBrains Mono' && f.status === 'loaded')`);
    state.release();
    await visible("document.querySelector('.warning')?.textContent.includes('Unsupported claim') && document.querySelector('.metrics')?.textContent.includes('2 model calls')");
    await click('.claim .citation'); await checkEvidence();
    if (width===1340) await snapshot(theme === 'light' ? 'answer-source' : 'answer-source-dark');
    console.log(base + ': exact Unicode highlight, bounded document window, streamed steps, unsupported claim and answer citation passed');
  }
  assert.deepEqual(errors,[]);
  const origin = 'http://127.0.0.1:' + server.address().port + '/';
  const foreign = [...requested].filter(url => !url.startsWith(origin) && !/^(data|blob|about):/.test(url));
  assert.deepEqual(foreign, [], 'Requests left the local origin');
  assert.ok([...requested].some(url => url.endsWith('/fonts/source-serif-4-normal.woff2')));
  console.log(requested.size + ' requests, all to the local origin; self-hosted fonts loaded');
} finally {
  state.release?.();
  socket?.close();
  if (chrome && chrome.exitCode===null && !chrome.signalCode) { const stopped=once(chrome,'exit'); chrome.kill(); await stopped; }
  server.closeAllConnections(); server.close();
  await rm(profile,{recursive:true,force:true,maxRetries:5,retryDelay:100});
}
