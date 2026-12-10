// Run with Node 22+ after npm run build and uv sync. Uses the real CLI and a disposable starter copy.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { cp, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const product = fileURLToPath(new URL('../../', import.meta.url));
const chrome = process.env.CHROME_PATH || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');
const scratch = await mkdtemp(path.join(tmpdir(), 'local-coder-c2-'));
const repo = path.join(scratch, 'pacekit'), profile = path.join(scratch, 'chrome');
const images = path.join(product, 'screenshots');
const wait = ms => new Promise(r => setTimeout(r,ms));
const procs = [], pending = new Map(), errors = [], failures = [];
let socket, frameHost, serial = 0;
function launch(file,args,options={}) {
  const child = spawn(file,args,{stdio:['ignore','pipe','pipe'],...options});
  child.on('error',e=>errors.push(e.message)); procs.push(child); return child;
}
async function until(fn,label,timeout=18000) {
  const end=Date.now()+timeout;
  while(Date.now()<end){const value=await fn();if(value)return value;await wait(90);}
  throw Error('Timed out waiting for ' + label + '. ' + errors.join(' / '));
}
function cdp(method,params={}) {
  return new Promise((resolve,reject)=>{const id=++serial;pending.set(id,{resolve,reject});socket.send(JSON.stringify({id,method,params}));});
}
async function js(expression) {
  const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
const visible = expr => until(()=>js(expr),expr);
const click = expr => js('('+expr+').click()');
const button = (label,scope='document') => '[...'+scope+'.querySelectorAll("button")].find(b=>b.textContent.trim()==='+JSON.stringify(label)+' && !b.disabled)';
async function press(label,scope){const b=button(label,scope);await visible('!!('+b+')');await click(b);}
async function shot(name){
  await wait(250);
  const image=await cdp('Page.captureScreenshot',{format:'png'});
  await writeFile(path.join(images,name+'.png'),Buffer.from(image.data,'base64'));
}
async function sendMessage(text) {
  await js('document.querySelector("textarea").focus()');
  await cdp('Input.insertText',{text});
  await click('document.querySelector("[aria-label=\'Send request\']")');
}
try {
  await cp(path.join(product,'starter'),repo,{recursive:true}); await mkdir(images,{recursive:true});
  const cli=process.env.LOCAL_CODER_CLI || path.join(product,'.venv/bin/local-coder');
  const server=launch(cli,['serve','--scripted','--port','0','--workspace',repo,'--state-dir',path.join(scratch,'state'),'--test-command','python -m unittest discover -s tests'],
    {env:{...process.env,PATH:path.dirname(cli)+path.delimiter+process.env.PATH}});
  let logs='';
  server.stdout.on('data',d=>{logs+=d;});server.stderr.on('data',d=>{logs+=d;});
  const login=await until(()=>{
    if(server.exitCode!==null)throw Error(logs.replace(/token=\S+/g,'token=[redacted]'));
    return logs.match(/http:\/\/127\.0\.0\.1:\d+\/\?token=[A-Za-z0-9_-]{43}(?=\s)/)?.[0];
  },'server');
  const url=new URL(login).origin, access=new URL(login).searchParams.get('token');
  const browser=launch(chrome,['--headless=new','--remote-debugging-port=0','--disable-background-networking','--disable-extensions',
    '--no-first-run','--no-default-browser-check','--user-data-dir='+profile,'about:blank']);
  const devPort=await until(async()=>{if(browser.exitCode!==null)throw Error('Chrome exited '+browser.exitCode);try{return (await readFile(path.join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0];}catch{return null;}},'Chrome');
  const targets=await (await fetch('http://127.0.0.1:'+devPort+'/json')).json();
  socket=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
  socket.onmessage=({data})=>{
    const m=JSON.parse(data), p=pending.get(m.id);
    if(p){pending.delete(m.id);if(m.error)p.reject(Error(m.error.message));else p.resolve(m.result);}
    if(m.method==='Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text);
    if(m.method==='Network.responseReceived' && m.params.response.status>=400) failures.push(m.params.response.url);
  };
  await cdp('Page.enable');await cdp('Runtime.enable');await cdp('Network.enable');
  await cdp('Page.addScriptToEvaluateOnNewDocument',{source:
    "window.editorWorkers=[];window.Worker=class extends Worker{constructor(url,options){super(url,options);window.editorWorkers.push(new URL(url,location.href).href);}}"
  });
  await cdp('Emulation.setDeviceMetricsOverride',{width:1420,height:890,deviceScaleFactor:1,mobile:false});
  await cdp('Page.navigate',{url:login});
  await visible('!!document.querySelector(".monaco-editor .view-lines")');
  await visible('document.querySelector(".repo")?.textContent.includes("pacekit")');
  await shot('file-tree');
  await press('Fix the pace calculation');
  await click('document.querySelector("[aria-label=\'Send request\']")');
  await visible('document.querySelector("[data-testid=approval]")?.textContent.includes("python -m pacekit.example")');
  await shot('approval');
  await press('Approve');
  await visible('document.querySelector("[data-testid=approval]")?.textContent.includes("unittest discover")');
  await press('Approve');
  await visible('document.querySelector(".local small")?.textContent==="done"');
  await visible('document.querySelector(".termBody")?.textContent.includes("OK")');
  await shot('chat');
  await click('document.querySelector(".changes button[title=\'pacekit/pace.py\']")');
  await visible('!!document.querySelector(".monaco-diff-editor .line-insert")');
  await visible('window.editorWorkers.some(u=>u===location.origin+"/editor/worker.js")');
  await shot('diff-review');
  await press('Reject');
  await until(async()=>!(await readFile(path.join(repo,'pacekit/pace.py'),'utf8')).includes('raise ValueError'),'file rejection');
  await visible('document.querySelector(".crumb")?.textContent.includes("README.md")');
  await press('Accept');
  await visible('document.querySelector(".editorEmpty")?.textContent.includes("All changes reviewed")');
  await press('Restore'); await press('Restore files');
  await until(async()=>!(await readFile(path.join(repo,'README.md'),'utf8')).includes('must be positive'),'turn restore');
  await sendMessage('Ask me which file to inspect.');
  await visible('document.querySelector("[data-testid=approval]")?.textContent.includes("Which file")');
  await press('Stop');await visible('Array.from(document.querySelectorAll(".local small")).at(-1)?.textContent==="stopped"');
  await cdp('Page.navigate',{url:url+'/?transport=sse'});
  await visible('document.querySelector("footer")?.textContent.includes("Streaming") && document.querySelectorAll(".turn").length===2');
  await cdp('Network.setBlockedURLs',{urls:['*/api/events?*transport=sse*']});
  await cdp('Page.navigate',{url:url+'/?transport=sse'});
  await visible('document.querySelector("footer")?.textContent.includes("Steady") && document.querySelectorAll(".turn").length===2');
  await cdp('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  await press('files','document.querySelector(".mobileNav")');
  await visible('document.querySelector(".treeRow").getBoundingClientRect().width>0');
  assert.equal(await js('document.documentElement.scrollWidth<=innerWidth'),true);
  const stats=await js('fetch("/api/session").then(r=>r.json()).then(s=>fetch("/api/stats?session_id="+s.session_id)).then(r=>r.json())');
  assert(Object.values(stats.checks).every(Boolean),JSON.stringify(stats));
  await cdp('Page.navigate',{url:'about:blank'});
  await cdp('Network.clearBrowserCookies');
  const headers={'X-Local-Coder-Token':access,'Content-Type':'application/json'};
  const info=await (await fetch(url+'/api/session',{headers})).json();
  await fetch(url+'/api/transport',{method:'POST',headers,body:JSON.stringify({session_id:info.session_id,transport:'sse'})});
  // localhost embeds 127.0.0.1 across sites. This frame has no existing login cookie.
  frameHost=createServer((_req,res)=>{
    res.setHeader('Content-Type','text/html');res.end('<iframe src="'+login+'#access='+access+'"></iframe>');
  });
  await new Promise(resolve=>frameHost.listen(0,'127.0.0.1',resolve));
  await cdp('Page.navigate',{url:'http://localhost:'+frameHost.address().port});
  await until(async()=> (await (await fetch(url+'/api/stats?session_id='+info.session_id,{headers})).json()).transport==='long-poll','authenticated cross-site iframe');
  assert.equal(errors.length,0,errors.join('\n'));
  assert.deepEqual(failures.filter(u=>!u.endsWith('/favicon.ico')),[]);
  await cdp('Network.clearBrowserCookies');
  await cdp('Page.navigate',{url});
  await visible('document.querySelector("footer > span")?.textContent === "Sign-in required"');
  for(const name of ['file-tree','approval','chat','diff-review'])assert((await stat(path.join(images,name+'.png'))).size>10000);
  console.log('Browser passed: editor and diff rendered, approval, tests, Reject, Accept, Restore, Stop, replay over SSE, fallback to long-poll, phone navigation and authenticated cross-site iframe.', JSON.stringify(stats.checks));
} catch (error) {
  if (socket?.readyState === WebSocket.OPEN) console.error((await js('document.body.innerText')).slice(-4000));
  throw error;
} finally {
  frameHost?.close();
  socket?.close();
  for(const proc of procs.reverse())if(proc.exitCode===null){proc.kill();await Promise.race([new Promise(r=>proc.once('exit',r)),wait(3000)]);}
  await rm(scratch,{recursive:true,force:true,maxRetries:4,retryDelay:250});
}
