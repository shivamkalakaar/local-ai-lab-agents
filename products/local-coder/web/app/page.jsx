'use client';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Download, ExternalLink, Menu, PanelRight, Settings2 } from 'lucide-react';
import Chat, { END } from '../components/Chat';
import Composer from '../components/Composer';
import Sidebar from '../components/Sidebar';
import Start from '../components/Start';
import Workspace from '../components/Workspace';
import { broker, derive, downloadProject, readLinkAccess, useSession, workspaceLink } from '../lib/session';
import { loadChats, loadEvents, loadSession, saveChats, saveEvents, saveSession } from '../lib/store';
import { useTheme } from '../lib/theme';

const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
const titleOf = text => { const t = text.replace(/\s+/g, ' ').trim(); return t.length > 60 ? t.slice(0, 59) + '…' : t; };
const BLANK = { kind: 'blank' };
const sourceLabel = s => s.kind === 'gallery' ? s.title + ' (example)' : s.kind === 'github' ? s.url.replace(/^https:\/\/github\.com\//, '')
  : s.kind === 'zip' ? s.file.name : 'Empty workspace';
const PILL = { warming: 'Warming up', running: 'Running', waiting: 'Waiting for your answer', approval: 'Waiting for your approval',
  done: 'Done', error: 'Error', ended: 'Session ended', ready: 'Workspace open' };

function statusOf(view) {
  if (view.prompt) return view.prompt.type === 'permission' ? 'approval' : 'waiting';
  if (view.busy) return 'running';
  const last = view.turns.at(-1);
  if (last?.status) return END[last.status]?.[1] === 'bad' ? 'error' : 'done';
  return 'idle';
}

// Settings for a workspace the visitor runs themselves (local CLI, Colab). A hosted session leaves them out.
function SettingsMenu({ session, busy, post }) {
  const [open, setOpen] = useState(false), box = useRef(null);
  useEffect(() => {
    if (!open) return;
    const close = e => { if (e.key === 'Escape' || (e.type === 'pointerdown' && !box.current?.contains(e.target))) setOpen(false); };
    document.addEventListener('pointerdown', close); document.addEventListener('keydown', close);
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', close); };
  }, [open]);
  return <div className="settings" ref={box}>
    <button type="button" className="iconBtn" aria-label="Settings" aria-expanded={open} title="Settings" onClick={() => setOpen(!open)}><Settings2 size={16}/></button>
    {open && <div className="settingsMenu" role="dialog" aria-label="Settings">
      <label className="setting"><input type="checkbox" checked={!!session.trusted} disabled={busy}
        onChange={() => post('trust', { trusted: !session.trusted })}/>
        <span><b>Trust this repository</b><small>Let the agent read the repository's own instructions (AGENTS.md, LOCALCODER.md).</small></span></label>
      {busy && <p className="small muted">Stop the running request to change this.</p>}
    </div>}
  </div>;
}

export default function Page() {
  const theme = useTheme();
  const [mode, setMode] = useState(null), [health, setHealth] = useState(null), [home, setHome] = useState('');
  const [models, setModels] = useState([]), [modelId, setModelId] = useState(''), [gallery, setGallery] = useState({});
  const [chats, setChats] = useState([]), [activeId, setActiveId] = useState(null);
  const [conn, setConn] = useState(null);
  const [warm, setWarm] = useState(null), [ready, setReady] = useState(null), [failure, setFailure] = useState(null), [notice, setNotice] = useState('');
  const [draft, setDraft] = useState(''), [source, setSource] = useState(BLANK);
  const [code, setCode] = useState(''), [testCommand, setTestCommand] = useState('');
  const [panel, setPanel] = useState(false), [tab, setTab] = useState('files'), [focus, setFocus] = useState(null), [drawer, setDrawer] = useState(false);
  const live = useSession(conn);
  const chatsRef = useRef(chats), pollRef = useRef(null), scrollRef = useRef(null), follow = useRef(true), input = useRef(null);
  const activeRef = useRef(activeId), linkRef = useRef({}), localRef = useRef(null);
  chatsRef.current = chats; activeRef.current = activeId;

  const update = useCallback((id, patch) => setChats(prev => {
    let changed = false;
    const next = prev.map(c => {
      if (c.id !== id) return c;
      const values = typeof patch === 'function' ? patch(c) : patch;
      if (Object.entries(values).every(([k, v]) => c[k] === v)) return c;
      changed = true; return { ...c, ...values };
    });
    return changed ? next : prev;
  }), []);

  // Startup: models, saved chats, and the mode. A workspace page (opened with #access=, as a hosted session's own
  // page or a local link) or ?mode=local talks to its own origin. Otherwise, if the broker answers, this is the
  // site's start page for hosted sessions; if not, a local server.
  useEffect(() => {
    const access = readLinkAccess(), forced = new URLSearchParams(location.search).get('mode');
    linkRef.current = access; setHome(access.home);
    fetch('/models.json').then(r => r.json()).then(m => { setModels(m.models || []); setModelId(id => id || m.default); }).catch(() => {});
    setChats(loadChats()); setCode(loadSession('lc-invite'));
    if (access.task && !access.send) setDraft(access.task);
    const local = () => { setMode('local'); setConn({ token: access.token }); };
    if (forced === 'local' || (access.token && forced !== 'hosted')) return local();
    broker('/api/health').then(h => {
      setHealth(h); setMode('hosted');
      fetch('/gallery.json').then(r => r.json()).then(setGallery).catch(() => {});
    }).catch(local);
  }, []);
  useEffect(() => { saveChats(chats); }, [chats]);

  // A workspace page: the server has one live conversation, shown as one chat. "New chat" starts another
  // conversation on the same files (POST /api/new), which arrives here as a new session id.
  const localId = mode === 'local' && live.session ? 'local-' + live.session.session_id : null;
  useEffect(() => {
    if (!localId) return;
    const previous = localRef.current; localRef.current = localId;
    setChats(prev => prev.some(c => c.id === localId) ? prev
      : [{ id: localId, title: '', created: Date.now(), updated: Date.now(), mode: 'local', status: 'idle' }, ...prev]);
    setActiveId(a => (!a || a === previous ? localId : a));
  }, [localId]);

  const chat = chats.find(c => c.id === activeId);
  const onLive = !!activeId && activeId === localId;
  // A chat that is not live shows its saved transcript; the last live transcript is kept in memory too.
  const lastLive = useRef({ id: null, events: [] });
  if (localId && live.events.length) lastLive.current = { id: localId, events: live.events };
  const stored = useMemo(() => (!activeId ? [] : lastLive.current.id === activeId ? lastLive.current.events : loadEvents(activeId)),
    [activeId, localId, conn]); // eslint-disable-line react-hooks/exhaustive-deps
  const events = onLive && live.events.length ? live.events : stored;
  const view = useMemo(() => (onLive && live.events.length ? live.view : derive(events)), [onLive, live.view, events]);
  const isLive = onLive && !!live.session;
  const busy = isLive && (view.busy || !!live.session?.busy);
  // The workspace files belong to the page's live session, whichever of its chats is shown.
  const liveBusy = !!live.session && (live.view.busy || !!live.session.busy);
  const hostedWorkspace = mode === 'local' && !!live.session?.hosted;
  // A model is offered when models.json lists it as available and, on the site, the broker serves it.
  const served = id => !health?.models || health.models.some(m => m.id === id);
  const offered = models.map(m => (m.status === 'available' && !served(m.id) ? { ...m, status: 'coming soon' } : m));
  const modelOf = id => offered.find(m => m.id === id);
  // A workspace page shows the model the server reports; one not in models.json is shown by name only, with no score or license.
  const sessionModel = !live.session?.model ? null : models.find(m => m.match?.some(k => live.session.model.toLowerCase().includes(k)))
    || { id: 'session', name: live.session.model.split('/').pop(), maker: '', size: '', license: '', status: 'available', score: null };
  const shownModel = mode === 'local' ? sessionModel : modelOf(chat?.model || modelId);
  const pickerModels = sessionModel?.id === 'session' ? [...offered, sessionModel] : offered;

  // Keep the live chat's transcript and status in this browser.
  const pending = useRef(null);
  const flush = useCallback(() => { const p = pending.current; pending.current = null; if (p) saveEvents(p.id, p.events, chatsRef.current); }, []);
  useEffect(() => {
    if (!localId || !live.events.length) return;
    pending.current = { id: localId, events: live.events };
    const t = setTimeout(flush, 600);
    return () => clearTimeout(t);
  }, [live.events, localId, flush]);
  useEffect(() => { addEventListener('pagehide', flush); return () => { removeEventListener('pagehide', flush); flush(); }; }, [conn, flush]);
  useEffect(() => {
    if (!localId) return; // the events and the session id change together, so this never writes to an older chat
    const v = live.view, first = v.turns.find(t => t.text), status = statusOf(v);
    update(localId, c => ({ title: c.title || (first ? titleOf(first.text) : ''), status, ...(c.status !== status ? { updated: Date.now() } : {}) }));
  }, [live.view, localId, update]);

  // A hosted session's page sends the task typed on the start page once, when its conversation is still empty.
  useEffect(() => {
    const link = linkRef.current;
    if (!link.send || !live.session || live.view.turns.length || live.view.busy || live.session.busy) return;
    let sent = false;
    try { sent = sessionStorage.getItem('local-coder-sent') === '1'; sessionStorage.setItem('local-coder-sent', '1'); } catch {}
    link.send = false;
    if (!sent) live.post('send', { message: link.task });
  }, [live.session, live.view]); // eslint-disable-line react-hooks/exhaustive-deps

  const fail = useCallback((id, title, text) => {
    update(id, { status: 'error', failure: { title, text } });
    if (activeRef.current !== id) return; // the visitor has moved to another chat
    clearTimeout(pollRef.current); setWarm(null); setReady(null); setFailure({ title, text });
  }, [update]);

  // Follow a hosted session through its cold start (broker /api/status). The estimate comes from the server. When
  // the workspace is ready, a new chat moves to the session's own page, which serves the conversation itself.
  const poll = useCallback((id, session, started, open) => {
    clearTimeout(pollRef.current);
    const tick = async () => {
      if (activeRef.current !== id) return; // polling resumes when the chat is selected again
      try {
        const s = await broker('/api/status?session=' + encodeURIComponent(session));
        if (activeRef.current !== id) return;
        if (s.state === 'ended') { setWarm(null); setReady(null); update(id, { status: 'ended' }); return; }
        if (s.state.startsWith('failed')) {
          const reason = s.state.slice(7).trim();
          broker('/api/end', { session }).catch(() => {});
          return fail(id, 'The session could not start', (reason ? reason.replace(/[.]?$/, '. ') : '') + 'The session was ended.');
        }
        if (s.state === 'ready' && s.url) {
          const task = chatsRef.current.find(c => c.id === id)?.task || '';
          const next = chatsRef.current.map(c => (c.id === id ? { ...c, status: 'ready', updated: Date.now() } : c));
          saveChats(next); setChats(next); setWarm(null);
          if (open) { location.assign(workspaceLink(s.url, task)); return; }
          setReady({ url: s.url, task });
        } else setWarm({ state: s.state, eta: s.eta_seconds ?? null, started });
      } catch (e) { setWarm(w => w && { ...w, note: e.message }); }
      pollRef.current = setTimeout(tick, 2000);
    };
    tick();
  }, [fail, update]);
  useEffect(() => () => clearTimeout(pollRef.current), []);

  async function startHosted(task) {
    if (!code.trim()) { setNotice('Enter your invite code to start.'); return; }
    const id = uid(), src = source, started = Date.now();
    setChats(prev => [{ id, title: titleOf(task), created: started, updated: started, mode: 'hosted', model: modelId, source: sourceLabel(src), task, status: 'warming' }, ...prev]);
    setActiveId(id); activeRef.current = id; setDraft(''); setFailure(null); setReady(null); setNotice(''); setPanel(false);
    setWarm({ state: 'starting', started });
    const body = { code: code.trim(), model: modelId, test_command: src.kind === 'github' || src.kind === 'zip' ? testCommand.trim() : '',
      source: src.kind === 'gallery' ? { kind: 'gallery', slug: src.slug } : src.kind === 'github' ? { kind: 'github', url: src.url } : { kind: src.kind } };
    setSource(BLANK); setTestCommand('');
    let session;
    try {
      session = (await broker('/api/start', body)).session;
      saveSession('lc-invite', code.trim());
      update(id, { brokerSession: session });
      if (src.kind === 'zip') {
        setWarm({ state: 'uploading', started });
        const form = new FormData(); form.append('archive', src.file);
        await broker('/api/upload?session=' + encodeURIComponent(session), form);
      }
      if (activeRef.current === id) poll(id, session, started, true);
    } catch (e) {
      if (session) broker('/api/end', { session }).catch(() => {});
      fail(id, 'The session could not start', e.message);
    }
  }

  async function submit() {
    const text = draft.trim();
    if (!text) return;
    if (!chat && mode === 'hosted') return startHosted(text);
    if (!isLive) return;
    if (await live.post(busy ? 'steer' : 'send', busy ? { text } : { message: text })) { setDraft(''); follow.current = true; }
  }

  function select(id) {
    setDrawer(false); setNotice('');
    if (id === activeId) return;
    const c = chats.find(x => x.id === id);
    setActiveId(id); activeRef.current = id; setPanel(false); setFailure(c?.failure || null);
    if (mode !== 'hosted') return;
    clearTimeout(pollRef.current); setWarm(null); setReady(null);
    if (c?.brokerSession && !['ended', 'error'].includes(c.status)) poll(id, c.brokerSession, c.created, false);
  }
  async function newChat() {
    setDrawer(false); setFailure(null); setNotice(''); setPanel(false); setDraft('');
    clearTimeout(pollRef.current); setWarm(null); setReady(null);
    if (mode === 'local') {
      // The live conversation is still empty: show it. Otherwise start a new one on the same files.
      if (!live.view.turns.length && !live.view.busy) { setActiveId(localId); activeRef.current = localId; }
      else if (await live.post('new')) { setActiveId(null); activeRef.current = null; }
    } else { setActiveId(null); activeRef.current = null; }
    setTimeout(() => input.current?.focus(), 0);
  }
  const download = () => downloadProject(conn).catch(e => setNotice(e.message));
  const openPanel = (name = 'files') => { setTab(name); setPanel(true); };
  const openFile = path => { setFocus({ path, at: Date.now() }); openPanel('changes'); };

  useEffect(() => { const n = scrollRef.current; if (follow.current && n) n.scrollTop = n.scrollHeight; }, [view, warm, failure, ready]);

  const empty = !warm && (!chat || (chat.mode === 'local' && onLive && !view.turns.length && !busy));
  const status = warm ? 'warming' : chat?.status === 'ended' ? 'ended' : failure ? 'error' : isLive ? statusOf(view) : chat?.status;
  const changed = new Set(view.turns.flatMap(t => [...t.files])).size;
  const placeholder = empty ? 'Describe a coding task' : warm ? 'Warming up…' : busy ? 'Send a message to the running agent'
    : isLive ? 'Ask a follow-up' : mode === 'local' ? (live.session ? 'This chat is from an earlier conversation.' : 'Connecting to the workspace…')
      : ready ? 'Continue in the workspace.' : failure ? 'The session did not start. Start a new chat to try again.' : 'This session has ended. Start a new chat to continue.';
  const composerDisabled = !mode || (!empty && !isLive) || (empty && mode === 'local' && !live.session);
  const localControls = mode === 'local' && isLive && <>
    <button type="button" className="toggle" aria-pressed={live.session.mode === 'plan'} disabled={busy} title="Plan mode: the agent reads and plans but does not edit files"
      onClick={() => live.post('mode', { mode: live.session.mode === 'plan' ? 'agent' : 'plan' })}>Plan</button>
    <button type="button" className="toggle" aria-pressed={!!live.session.auto} disabled={busy} title="Auto: run permitted commands without asking each time"
      onClick={() => live.post('mode', { auto: !live.session.auto })}>Auto</button></>;
  const composer = <Composer value={draft} setValue={setDraft} onSubmit={submit} busy={busy} disabled={composerDisabled} placeholder={placeholder}
    models={pickerModels} model={mode === 'local' ? sessionModel?.id || '' : chat?.model || modelId} setModel={setModelId} modelLocked={!empty || mode === 'local'}
    source={empty && mode === 'hosted' ? sourceLabel(source) : ''} clearSource={source.kind !== 'blank' ? () => setSource(BLANK) : null}
    onStop={() => live.post('stop')} extra={localControls} inputRef={input}/>;
  const fine = <p className="fineprint">Your code is never used for training.{shownModel && <> · {shownModel.name}{shownModel.license && <> · {shownModel.license}</>}</>}</p>;
  const signIn = mode === 'local' && !live.session && live.error;
  const errors = <>{notice && <p className="notice" role="alert">{notice}</p>}{(onLive || signIn) && live.error && <p className="notice" role="alert">{live.error}</p>}</>;
  const openWorkspace = ready && <section className="card readyCard"><div className="cardTitle"><ExternalLink size={15}/>The workspace is ready</div>
    <p>This chat continues on the workspace's own page.</p>
    <button type="button" className="btn primary" onClick={() => location.assign(workspaceLink(ready.url, ready.task))}>Open the workspace</button></section>;

  return <div className={'app' + (panel ? ' withPanel' : '')}>
    <Sidebar chats={chats} activeId={activeId} onSelect={select} onNew={newChat} canNew={mode === 'hosted' || (!!live.session && !busy)} theme={theme}
      newHint={live.session ? 'Stop the running request first.' : 'Connecting to the workspace…'} open={drawer} onClose={() => setDrawer(false)}
      home={home && <a className="homeLink" href={home}><ArrowLeft size={14}/>All sessions</a>}
      note={hostedWorkspace ? 'Chats in this workspace. Files are deleted when the session ends.' : ''}/>
    {drawer && <div className="scrim" onClick={() => setDrawer(false)}/>}
    <main className="main">
      <header className="bar"><button type="button" className="iconBtn onlyPhone" aria-label="Open the chat list" onClick={() => setDrawer(true)}><Menu size={17}/></button>
        <h1 className="chatName">{empty ? 'New chat' : chat?.title || 'Chat'}</h1>
        {status && PILL[status] && <span className={'pill ' + status} data-testid="state">{PILL[status]}</span>}
        <span className="grow"/>
        {(!!live.session || (!empty && view.turns.length > 0)) && <button type="button" className="btn ghost" aria-pressed={panel} onClick={() => setPanel(!panel)}><PanelRight size={15}/><span className="hidePhoneText">Workspace</span>{!!changed && <b className="count">{changed}</b>}</button>}
        {!!live.session && <button type="button" className="iconBtn" title="Download the project as a .zip file" aria-label="Download the project as a .zip file" onClick={download}><Download size={16}/></button>}
        {mode === 'local' && live.session && !live.session.hosted && <SettingsMenu session={live.session} busy={busy} post={live.post}/>}
      </header>
      {empty ? <div className="scroll"><div className="column emptyState">
        <h2>Start a coding task</h2>
        <p className="lead">{mode === 'local' ? <>Local Coder works in <b>{live.session?.workspace || 'your workspace'}</b>: it edits the code and runs the tests.</>
          : <>Local Coder edits the code and runs the tests in a private workspace with its own GPU. A session lasts up to {health?.session_minutes || 20} minutes.</>}</p>
        {composer}{errors}
        {mode === 'hosted' && <Start gallery={gallery} source={source} setSource={setSource} setTask={t => { setDraft(t); input.current?.focus(); }}
          code={code} setCode={setCode} testCommand={testCommand} setTestCommand={setTestCommand} setNotice={setNotice}/>}
        {fine}</div></div>
        : <>
          <div className="scroll" ref={scrollRef} onScroll={e => { const n = e.currentTarget; follow.current = n.scrollHeight - n.clientHeight - n.scrollTop < 80; }}>
            <div className="column">{chat?.source && <p className="sourceLine">Workspace: {chat.source} · {modelOf(chat.model)?.name || ''}</p>}
              <Chat view={view} live={isLive} busy={busy} post={live.post} pendingText={chat?.task} warm={warm} failure={failure}
                onRetry={chat?.mode === 'hosted' && chat.task ? () => { const task = chat.task; newChat(); setDraft(task); } : null}
                modelName={shownModel?.name || 'the model'} openFile={openFile} openPanel={openPanel} download={download}/>{openWorkspace}</div></div>
          <div className="dock"><div className="column">{errors}{composer}{fine}</div></div></>}
    </main>
    <Workspace open={panel} onClose={() => setPanel(false)} tab={tab} setTab={setTab} focus={focus} conn={live.session ? conn : null} sessionId={live.session?.session_id}
      name={live.session?.workspace || chat?.source} revision={live.view.revision} busy={liveBusy} post={live.post} terminal={view.terminal} dark={theme.dark} download={download}/>
  </div>;
}
