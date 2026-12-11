import { useCallback, useEffect, useMemo, useState } from 'react';

let frameToken = '';
function readFrameToken() {
  const params = new URLSearchParams(location.hash.slice(1)), token = params.get('access');
  // The hosted demonstration may pass a suggested request (a gallery challenge's issue text); the composer shows it.
  if (params.get('task')) try { sessionStorage.setItem('local-coder-task', params.get('task').slice(0, 4000)); } catch {}
  if (token) {
    frameToken = token;
    history.replaceState(null, '', location.pathname + location.search);
    try { sessionStorage.setItem('local-coder-access', token); } catch {}
  } else {
    try { frameToken = sessionStorage.getItem('local-coder-access') || ''; } catch {}
  }
}

export async function downloadProject() {
  // A plain link would miss the header token that framed sessions use, so fetch the zip and save it as a blob.
  const response = await fetch('/api/download', { cache: 'no-store', headers: frameToken ? { 'X-Local-Coder-Token': frameToken } : {} });
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || 'Download failed');
  const name = (response.headers.get('Content-Disposition') || '').match(/filename="([^"]+)"/)?.[1] || 'project.zip';
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(await response.blob()), download: name });
  document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}

export async function api(action, query = {}, body, signal) {
  const url = '/api/' + action + '?' + new URLSearchParams(query);
  const options = body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  };
  if (frameToken) options.headers = { ...options.headers, 'X-Local-Coder-Token': frameToken };
  const response = await fetch(url, { ...options, signal, cache: 'no-store' });
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || response.statusText), { status: response.status });
  return data;
}

// Translate the native session transcript into the browser's chat, plan and terminal views.
export function derive(events) {
  const turns = [], terminal = [], calls = new Map();
  let turn, prompt, todo = [], busy = false, revision = 0, settings = 0, metrics = {};
  let separateAnswer = false, separateThought = false;
  for (const e of events) {
    if (e.type === 'preparing') { busy = true; turn = null; }
    else if (e.type === 'user') {
      turn = { id: e.turn, text: e.text, ts: e.ts, steps: [], answer: '', status: null };
      turns.push(turn); busy = true; todo = []; separateAnswer = separateThought = false;
    } else if (e.type === 'files_changed') revision = e.seq + 1;
    else if (e.type === 'settings') settings = e.seq + 1;
    else if (e.type === 'context') metrics = { ...metrics, tokens: e.tokens, n_ctx: e.n_ctx };
    else if (e.type === 'usage') {
      separateAnswer = separateThought = true;
      if (e.tokens_per_second != null) metrics.tokens_per_second = e.tokens_per_second;
    } else if (e.type === 'end') {
      if (turn) { turn.answer = e.text; turn.status = e.status; }
      else turns.push({id:e.seq, text:'Request failed', steps:[], answer:e.text, status:e.status, ts:e.ts});
      busy = false; prompt = null; revision = e.seq + 1;
    } else if (turn) {
      if (e.type === 'tool_call') {
        const step = { kind: 'tool', event: e, id: e.seq };
        calls.set(e.id, step); turn.steps.push(step);
        if (['run', 'run_tests'].includes(e.name)) terminal.push(step);
      } else if (e.type === 'tool_result') {
        const step = calls.get(e.id);
        if (step) {
          step.result = ['run', 'run_tests'].includes(e.name)
            ? { ...e, content: e.content.replace(/^Full output: \.local-coder\/outputs\/[^\n]+\n?/m, '') } : e;
        }
        else turn.steps.push({ kind: 'note', text: e.name + ' · ' + e.content, id: e.seq });
      } else if (e.type === 'thinking') {
        const last = turn.steps.at(-1);
        if (!separateThought && last?.kind === 'thinking') last.text += e.text;
        else turn.steps.push({ kind: 'thinking', text: e.text, id: e.seq });
        separateThought = false;
      } else if (e.type === 'text') {
        turn.answer += (separateAnswer && turn.answer ? '\n\n' : '') + e.text;
        separateAnswer = false;
      }
      else if (e.type === 'todo') todo = e.items;
      else if (['permission', 'ask_user'].includes(e.type)) {
        prompt = e; turn.steps.push({ kind: 'prompt', event: e, id: e.seq });
      } else if (e.type === 'resolved') {
        const step = turn.steps.find(s => s.id === e.request);
        if (step) step.reply = e.value;
        prompt = null;
      } else if (['steer_queued', 'steer_applied', 'steer_unused', 'nudge', 'compaction', 'repaired'].includes(e.type)) {
        const label = { steer_queued:'Steering queued', steer_applied:'Steering applied', steer_unused:'Steering arrived after the last step', nudge:'Verification', compaction:'Context shortened', repaired:'Tool call repaired' }[e.type];
        turn.steps.push({ kind:'note', text:[label, e.text || e.name].filter(Boolean).join(' · '), id:e.seq });
      }
    }
  }
  return { turns, terminal, prompt, todo, busy, revision, settings, metrics };
}

export function useSession() {
  const [session, setSession] = useState(null), [events, setEvents] = useState([]);
  const [connection, setConnection] = useState('Connecting'), [error, setError] = useState('');
  const view = useMemo(() => derive(events), [events]);
  useEffect(() => {
    readFrameToken();
    const controller = new AbortController(), signal = controller.signal;
    let stream, watchdog, flush, buffer = [], cursor = 0;
    const apply = () => { const batch = buffer; buffer = []; flush = null; if (batch.length) setEvents(prev => prev.concat(batch)); };
    const receive = batch => {
      for (const e of batch) if (e.seq === cursor) { buffer.push(e); cursor++; }
      if (!flush && buffer.length) flush = setTimeout(apply, 45);
    };
    const pause = () => new Promise(r => setTimeout(r, 800));
    async function connect() {
      while (!signal.aborted) {
        try {
          const info = await api('session', {}, undefined, signal);
          cursor = 0; buffer = []; setEvents([]); setSession(info);
          const params = { session_id:info.session_id };
          const transport = value => api('transport', {}, { ...params, transport:value }, signal);
          if (new URLSearchParams(location.search).get('transport') === 'sse') {
            await new Promise(resolve => {
              const fallback = () => { stream.close(); clearTimeout(watchdog); resolve(); };
              const pulse = () => { clearTimeout(watchdog); watchdog = setTimeout(fallback, 20000); };
              stream = new EventSource('/api/events?' + new URLSearchParams({ ...params, since:cursor, transport:'sse' }));
              stream.onopen = () => {
                setConnection('Streaming'); pulse(); transport('sse').catch(fallback);
              };
              stream.addEventListener('heartbeat', pulse);
              stream.onmessage = m => { receive([JSON.parse(m.data)]); pulse(); };
              stream.onerror = fallback; signal.addEventListener('abort', fallback, { once:true }); pulse();
            });
          }
          if (signal.aborted) return;
          await transport('long-poll');
          while (!signal.aborted) {
            setConnection('Steady');
            try { const batch = await api('events', { ...params, since:cursor }, undefined, signal); receive(batch.events); }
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
  }, []);
  const id = session?.session_id;
  useEffect(() => {
    if (!id) return;
    const ctl = new AbortController();
    api('session', {}, undefined, ctl.signal).then(setSession).catch(() => {});
    return () => ctl.abort();
  }, [id, view.settings, view.revision]);
  const post = useCallback(async (action, fields = {}) => {
    try { setError(''); await api(action, {}, { session_id:id, ...fields }); return true; }
    catch (e) { setError(e.message); return false; }
  }, [id]);
  return { session, view, connection, post, error, setError };
}
