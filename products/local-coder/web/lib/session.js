import { useCallback, useEffect, useMemo, useState } from 'react';

// A workspace connection is {token}: the workspace API is always on the page's own origin (the local CLI, Colab,
// or a hosted Sandbox, which serves this page itself, as the v2 demo does). token is the access token from the
// link, sent as a header; '' relies on the sign-in cookie.
const SAME = { token: '' };

// Read what a linked workspace page receives in its hash: the access token (#access=...), a first request
// (#task=...), whether to send it at once (#send=1, from the site's start page) and the site's address to link
// back to (#home=...). The hash is removed so the token does not stay in the address bar.
export function readLinkAccess() {
  const params = new URLSearchParams(location.hash.slice(1));
  let token = params.get('access') || '', home = '';
  const task = (params.get('task') || '').slice(0, 4000), send = params.get('send') === '1';
  try { const url = new URL(params.get('home') || ''); if (/^https?:$/.test(url.protocol)) home = url.href; } catch {}
  if (token) history.replaceState(null, '', location.pathname + location.search);
  try {
    if (token) sessionStorage.setItem('local-coder-access', token); else token = sessionStorage.getItem('local-coder-access') || '';
    if (home) sessionStorage.setItem('local-coder-home', home); else home = sessionStorage.getItem('local-coder-home') || '';
  } catch {}
  return { token, task, send: send && !!task, home };
}

// The workspace page of a hosted session, with the first request to send there and the way back to this page.
export function workspaceLink(url, task) {
  const link = new URL(url), params = new URLSearchParams(link.hash.slice(1));
  if (task) { params.set('task', task); params.set('send', '1'); }
  params.set('home', location.origin + location.pathname);
  link.hash = params.toString();
  return link.href;
}

const headers = (conn, extra = {}) => (conn?.token ? { ...extra, 'X-Local-Coder-Token': conn.token } : extra);

export async function api(action, query = {}, body, signal, conn = SAME) {
  const url = '/api/' + action + '?' + new URLSearchParams(query);
  const options = body === undefined ? { headers: headers(conn) } : {
    method: 'POST', headers: headers(conn, { 'Content-Type': 'application/json' }), body: JSON.stringify(body),
  };
  const response = await fetch(url, { ...options, signal, cache: 'no-store' });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(data.error || response.statusText), { status: response.status });
  return data;
}

export async function downloadProject(conn = SAME) {
  // A plain link would miss the header token, so fetch the zip and save it as a blob.
  const response = await fetch('/api/download', { cache: 'no-store', headers: headers(conn) });
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'The download failed.');
  const name = (response.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/)?.[1] || 'project.zip';
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(await response.blob()), download: name });
  document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

// The broker starts hosted sessions (hosted/modal_app.py). Same calls as docs/demo/index.html.
export const BROKER = process.env.NEXT_PUBLIC_LC_BROKER || '/broker';
export async function broker(path, body) {
  const init = body instanceof FormData ? { method: 'POST', body }
    : body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {};
  const response = await fetch(BROKER + path, { ...init, cache: 'no-store' });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = typeof data.detail === 'string' ? data.detail : data.error || 'The service did not respond.';
    throw Object.assign(new Error(message), { status: response.status });
  }
  return data;
}

const TEST_COMMAND = /\b(pytest|unittest|go test|cargo test|npm (run )?test|node --test|jest|vitest|mvn\b.*\btest|gradlew\b.*\btest|ctest|make test|rspec)\b/;
export const isTestCall = e => e.name === 'run_tests' || (e.name === 'run' && TEST_COMMAND.test(e.args?.cmd || ''));

// Summarize a test run from the tool output: pass/fail from the exit code, plus the runner's own count line.
export function testOutcome(content = '') {
  const code = content.match(/^Exit code (-?\d+)/m)?.[1];
  const lines = content.split('\n').map(l => l.trim()).filter(Boolean);
  const summary = [...lines].reverse().find(l =>
    /\b\d+ (passed|failed)\b|^test result:|^# (pass|fail) \d+|^Ran \d+ tests?|^(OK|FAILED)\b|^ok\s+\S+|^FAIL\s+\S+/.test(l));
  const passed = code !== undefined ? code === '0' : summary ? !/fail/i.test(summary) : null;
  return { passed, code, summary: summary?.replace(/^=+\s*|\s*=+$/g, '').slice(0, 120) || '' };
}

// Translate the native session transcript into chat turns, inline diffs, test lines and terminal output.
export function derive(events) {
  const turns = [], terminal = [], calls = new Map();
  let turn, prompt, todo = [], busy = false, revision = 0, settings = 0, metrics = {};
  let separateAnswer = false, separateThought = false;
  for (const e of events) {
    if (e.type === 'preparing') { busy = true; turn = null; }
    else if (e.type === 'user') {
      turn = { id: e.turn, text: e.text, ts: e.ts, steps: [], answer: '', status: null, files: new Set() };
      turns.push(turn); busy = true; todo = []; separateAnswer = separateThought = false;
    } else if (e.type === 'files_changed') {
      revision = e.seq + 1;
      // Files a command changed have no diff event; list them under the command and count them for the turn.
      const step = calls.get(e.call);
      if (turn && e.paths?.length) {
        for (const path of e.paths) turn.files.add(path);
        if (step && ['run', 'run_tests'].includes(step.event.name)) step.changed = e.paths;
      }
    }
    else if (e.type === 'settings') settings = e.seq + 1;
    else if (e.type === 'context') metrics = { ...metrics, tokens: e.tokens, n_ctx: e.n_ctx };
    else if (e.type === 'usage') {
      separateAnswer = separateThought = true;
      if (e.tokens_per_second != null) metrics.tokens_per_second = e.tokens_per_second;
    } else if (e.type === 'end') {
      if (turn) { turn.answer = e.text; turn.status = e.status; turn.end = e.ts; }
      else turns.push({ id: e.seq, text: '', steps: [], answer: e.text, status: e.status, ts: e.ts, end: e.ts, files: new Set() });
      busy = false; prompt = null; revision = e.seq + 1; turn = null;
    } else if (turn) {
      if (e.type === 'tool_call') {
        const step = { kind: 'tool', event: e, id: e.seq, test: isTestCall(e) };
        calls.set(e.id, step); turn.steps.push(step);
        if (['run', 'run_tests'].includes(e.name)) terminal.push(step);
      } else if (e.type === 'tool_result') {
        const step = calls.get(e.id);
        if (step) {
          step.result = ['run', 'run_tests'].includes(e.name)
            ? { ...e, content: e.content.replace(/^Full output: \.local-coder\/outputs\/[^\n]+\n?/m, '') } : e;
          if (step.test) step.outcome = testOutcome(step.result.content);
        } else turn.steps.push({ kind: 'note', text: e.name + ' · ' + e.content, id: e.seq });
      } else if (e.type === 'diff') {
        // Attach the diff to the edit that produced it, so the chat shows one card per edit.
        const owner = [...turn.steps].reverse().find(s => s.kind === 'tool' && ['edit', 'write_file'].includes(s.event.name)
          && s.event.args?.path === e.path && !s.diff);
        if (owner) owner.diff = e.text; else turn.steps.push({ kind: 'diff', path: e.path, diff: e.text, id: e.seq });
        turn.files.add(e.path);
      } else if (e.type === 'thinking') {
        const last = turn.steps.at(-1);
        if (!separateThought && last?.kind === 'thinking') last.text += e.text;
        else turn.steps.push({ kind: 'thinking', text: e.text, id: e.seq });
        separateThought = false;
      } else if (e.type === 'text') {
        turn.answer += (separateAnswer && turn.answer ? '\n\n' : '') + e.text;
        separateAnswer = false;
      } else if (e.type === 'todo') todo = e.items;
      else if (['permission', 'ask_user'].includes(e.type)) {
        prompt = e; turn.steps.push({ kind: 'prompt', event: e, id: e.seq });
      } else if (e.type === 'resolved') {
        const step = turn.steps.find(s => s.id === e.request);
        if (step) step.reply = e.value;
        prompt = null;
      } else if (['steer_queued', 'steer_applied', 'steer_unused', 'compaction'].includes(e.type)) {
        // Harness reminders to the model (nudge, repaired) stay in the event log but are not shown.
        const label = { steer_queued: 'Message queued', steer_applied: 'Message received by the agent', steer_unused: 'Message arrived after the last step', compaction: 'Context shortened' }[e.type];
        turn.steps.push({ kind: 'note', text: [label, e.text || e.name].filter(Boolean).join(' · '), id: e.seq });
      }
    }
  }
  return { turns, terminal, prompt, todo, busy, revision, settings, metrics };
}

// Follow one live workspace session. conn null means no live session (a stored chat or a cold start).
export function useSession(conn) {
  const [session, setSession] = useState(null), [events, setEvents] = useState([]);
  const [connection, setConnection] = useState('Idle'), [error, setError] = useState('');
  const view = useMemo(() => derive(events), [events]);
  const key = conn ? 'live|' + conn.token : '';
  useEffect(() => {
    setSession(null); setEvents([]); setError('');
    if (!conn) { setConnection('Idle'); return; }
    setConnection('Connecting');
    const controller = new AbortController(), signal = controller.signal;
    let stream, watchdog, flush, buffer = [], cursor = 0;
    const call = (action, query, body) => api(action, query, body, signal, conn);
    const apply = () => { const batch = buffer; buffer = []; flush = null; if (batch.length) setEvents(prev => prev.concat(batch)); };
    const receive = batch => {
      for (const e of batch) if (e.seq === cursor) { buffer.push(e); cursor++; }
      if (!flush && buffer.length) flush = setTimeout(apply, 45);
    };
    const pause = () => new Promise(r => setTimeout(r, 800));
    async function connect() {
      while (!signal.aborted) {
        try {
          const info = await call('session', {});
          cursor = 0; buffer = []; setEvents([]); setSession(info);
          const params = { session_id: info.session_id };
          const transport = value => call('transport', {}, { ...params, transport: value });
          // SSE cannot send the token header, so it relies on the sign-in cookie.
          if (new URLSearchParams(location.search).get('transport') === 'sse') {
            await new Promise(resolve => {
              const fallback = () => { stream.close(); clearTimeout(watchdog); resolve(); };
              const pulse = () => { clearTimeout(watchdog); watchdog = setTimeout(fallback, 20000); };
              stream = new EventSource('/api/events?' + new URLSearchParams({ ...params, since: cursor, transport: 'sse' }));
              stream.onopen = () => { setConnection('Streaming'); pulse(); transport('sse').catch(fallback); };
              stream.addEventListener('heartbeat', pulse);
              stream.onmessage = m => { receive([JSON.parse(m.data)]); pulse(); };
              stream.onerror = fallback; signal.addEventListener('abort', fallback, { once: true }); pulse();
            });
          }
          if (signal.aborted) return;
          await transport('long-poll');
          while (!signal.aborted) {
            setConnection('Connected');
            try { const batch = await call('events', { ...params, since: cursor }); receive(batch.events); }
            catch (e) {
              if (e.status === 401) throw e;
              if (e.status === 404) break;
              if (signal.aborted) return;
              setConnection('Reconnecting'); await pause();
            }
          }
        } catch (e) {
          if (signal.aborted) return;
          if (e.status === 401) { setError(e.message); setConnection('Sign-in required'); return; }
          setConnection('Reconnecting'); await pause();
        }
      }
    }
    connect();
    return () => { controller.abort(); stream?.close(); clearTimeout(watchdog); clearTimeout(flush); };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  const id = session?.session_id;
  useEffect(() => {
    if (!id || !conn) return;
    const ctl = new AbortController();
    api('session', {}, undefined, ctl.signal, conn).then(setSession).catch(() => {});
    return () => ctl.abort();
  }, [id, view.settings, view.revision, key]); // eslint-disable-line react-hooks/exhaustive-deps
  const post = useCallback(async (action, fields = {}) => {
    try { setError(''); await api(action, {}, { session_id: id, ...fields }, undefined, conn); return true; }
    catch (e) { setError(e.message); return false; }
  }, [id, key]); // eslint-disable-line react-hooks/exhaustive-deps
  return { session, events, view, connection, post, error, setError };
}
