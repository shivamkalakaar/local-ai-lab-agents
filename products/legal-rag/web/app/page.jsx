'use client';

import { useEffect, useRef, useState } from 'react';
import { ArrowRight, BookOpen, ChevronRight, CircleAlert, FileText, LibraryBig, Moon, Search, Sun } from 'lucide-react';
import Reader from '../components/Reader';
import { formatSource, post, readEvents, request } from '../lib/api';

// Claims stay in the answer at any score (support threshold 0.0, Study S9); below this score they are flagged.
const WARN_BELOW = 0.5;

function useHealth() {
  const [state, setState] = useState({});
  useEffect(() => {
    const ctl = new AbortController();
    let timer;
    async function poll() {
      try {
        const health = await (await request('/api/health', { signal: ctl.signal })).json();
        if (!ctl.signal.aborted) setState({ health });
      } catch (e) {
        if (!ctl.signal.aborted) setState({ error: e.message });
      } finally {
        if (!ctl.signal.aborted) timer = setTimeout(poll, 8000);
      }
    }
    poll();
    return () => { ctl.abort(); clearTimeout(timer); };
  }, []);
  return state;
}

function Browse({ onOpen }) {
  const [filter, setFilter] = useState('');
  const [docs, setDocs] = useState([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    const ctl = new AbortController();
    setLoading(true);
    setError('');
    const timer = setTimeout(async () => {
      try {
        const params = new URLSearchParams({ q: filter, limit: 30 });
        const data = await (await request('/api/docs?' + params, { signal: ctl.signal })).json();
        if (!ctl.signal.aborted) setDocs(data.documents);
      } catch (e) {
        if (!ctl.signal.aborted) setError(e.message);
      } finally {
        if (!ctl.signal.aborted) setLoading(false);
      }
    }, filter ? 160 : 0);
    return () => { clearTimeout(timer); ctl.abort(); };
  }, [filter]);
  return <>
    <div className="filter"><Search size={16}/><input type="search" aria-label="Filter documents by title"
      placeholder="Filter by title" value={filter} onChange={e => setFilter(e.target.value)}/></div>
    {error || loading || !docs.length ? <p className="notice" role="status">{error || (loading ? 'Loading documents…' : 'No matching titles.')}</p>
      : <ul className="documents">{docs.map(d => <li key={d.doc_id}><button onClick={() => onOpen({ ...d, start: 0, marks: [] })}>
        <FileText size={18}/><span><span className="source">{formatSource(d.source)}</span><strong>{d.title}</strong></span><ChevronRight size={16}/></button></li>)}</ul>}
  </>;
}

function Chip({ id, active, onClick, title }) {
  return <button className={'citation' + (active ? ' active' : '')} onClick={onClick} aria-label={'Open citation ' + id}
    title={title || ('Open citation ' + id)}>{id}</button>;
}

function Passage({ result, numbers, selection, open }) {
  const marks = result.sentences.filter(s => s.hit);
  const first = marks[0] || result.sentences[0];
  const chars = Array.from(result.text);
  let cursor = 0;
  const excerpt = [];
  for (const s of marks) {
    const left = Math.max(cursor, s.start - result.start);
    const right = Math.min(chars.length, s.end - result.start);
    if (right <= left) continue;
    excerpt.push(chars.slice(cursor, left).join(''), <mark key={s.sid}>{chars.slice(left, right).join('')}</mark>);
    cursor = right;
  }
  excerpt.push(chars.slice(cursor).join(''));
  function select(s) {
    open({ doc_id: result.doc_id, title: result.title, source: result.source, start: s?.start ?? result.start,
      end: s?.end ?? result.end, sid: s?.sid, marks: s && !s.hit ? [...marks, s] : marks });
  }
  return <article className="passage"><span className="source">{formatSource(result.source)}</span>
    <h3><button onClick={() => select(first)}>{result.title}<ChevronRight size={16}/></button></h3>
    <p>{excerpt}</p>
    {marks.length > 0 && <div className="chips"><span>Sentences</span>{marks.map(s => <Chip key={s.sid} id={numbers.get(s.sid)}
      active={selection?.sid === s.sid} onClick={() => select(s)}/>)}</div>}
  </article>;
}

function Answer({ answer, steps, selection, open }) {
  const ids = [...new Set(answer?.claims.flatMap(c => c.sids) || [])];
  return <>
    {steps.length > 0 && <details className="trace"><summary>Retrieval steps <span>{steps.length}</span></summary>
      <ol>{steps.map((s, i) => <li key={i}><b>{s.tool}</b> <code>{JSON.stringify(s.arguments)}</code><p>{s.summary}</p></li>)}</ol></details>}
    {answer?.claims.map((claim, i) => <article className="claim" key={i}>
      {(!claim.supported || claim.score < WARN_BELOW) && <div className="warning"><CircleAlert size={15}/> Unsupported claim</div>}
      <p>{claim.text}</p><div className="chips">{claim.sids.map(sid => {
        const c = answer.citations[sid];
        if (!c) return null;
        return <Chip id={ids.indexOf(sid) + 1} key={sid} title={c.title} active={selection?.sid === sid}
          onClick={() => open({ ...c, sid, marks: [{ ...c, sid }] })}/>;
      })}</div></article>)}
    {answer && !answer.claims.length && <p className="notice">No claims were returned.</p>}
  </>;
}

export default function Page() {
  const { health, error: healthError } = useHealth();
  const [theme, setTheme] = useState('light');
  const [mode, setMode] = useState('search');
  const [config, setConfig] = useState('pipeline');
  const [query, setQuery] = useState('');
  const [view, setView] = useState('browse');
  const [results, setResults] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [steps, setSteps] = useState([]);
  const [stats, setStats] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [selection, setSelection] = useState(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const controller = useRef(null);
  const trigger = useRef(null);
  const readerVersion = useRef(0);
  const queryBox = useRef(null);

  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)');
    function sync() {
      let choice;
      try { choice = localStorage.getItem('legal-rag-theme'); } catch {}
      const value = choice || (media.matches ? 'dark' : 'light');
      document.documentElement.dataset.theme = value;
      setTheme(value);
    }
    sync();
    media.addEventListener('change', sync);
    return () => { media.removeEventListener('change', sync); controller.current?.abort(); };
  }, []);
  function toggleTheme() {
    const next = theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('legal-rag-theme', next); } catch {}
    setTheme(next);
  }
  function clear() {
    controller.current?.abort();
    setBusy(false); setError(''); setStats(null); setResults(null); setAnswer(null); setSteps([]);
    setSelection(null); setMobileOpen(false); setView('browse');
  }
  function open(selection) {
    trigger.current = document.activeElement;
    readerVersion.current++;
    setSelection(selection);
    setMobileOpen(true);
  }
  function back() {
    setMobileOpen(false);
    requestAnimationFrame(() => trigger.current?.focus());
  }
  async function submit(e) {
    e.preventDefault();
    if (!query.trim()) { queryBox.current?.focus(); return; }
    clear();
    const ctl = new AbortController();
    controller.current = ctl;
    setView(mode); setBusy(true);
    try {
      if (mode === 'search') {
        const data = await (await request('/api/search', post({ query: query.trim(), k: 10 }, ctl.signal))).json();
        if (!ctl.signal.aborted) { setResults(data); setStats({ seconds: data.seconds }); }
      } else {
        const response = await request('/api/answer', post({ query: query.trim(), mode: config }, ctl.signal));
        await readEvents(response, event => {
          if (ctl.signal.aborted) return;
          if (event.type === 'step') setSteps(s => [...s, event]);
          if (event.type === 'answer') setAnswer(event);
          if (event.type === 'done') setStats(event);
          if (event.type === 'error') setError(event.message || event.error || 'Answer generation failed.');
        });
      }
    } catch (e) { if (!ctl.signal.aborted) setError(e.message); }
    finally { if (!ctl.signal.aborted) setBusy(false); }
  }
  const ids = [...new Set(results?.results.flatMap(r => r.sentences.filter(s => s.hit).map(s => s.sid)) || [])];
  const numbers = new Map(ids.map((id, i) => [id, i + 1]));
  const ready = mode === 'search' ? health?.search_ready : health?.model_ready && health?.search_ready;
  const title = { browse: 'Documents', search: 'Search results', answer: 'Cited answer' }[view];
  return <>
    <header className="mast"><div className="shell"><span className="brand"><i aria-hidden="true"/>Local AI Lab</span>
      <button className="theme" onClick={toggleTheme} aria-label={'Use ' + (theme === 'light' ? 'dark' : 'light') + ' theme'}>
        {theme === 'light' ? <Moon size={18}/> : <Sun size={18}/>}</button></div></header>
    <main className={'shell workspace' + (mobileOpen ? ' reading' : '')}>
      <div className="query-area"><div className="heading"><h1>Legal RAG</h1>
        <div className="corpus"><LibraryBig size={17}/>{health ? <span>{health.corpus} · {health.documents.toLocaleString()} documents</span> : 'Connecting…'}</div></div>
        <form onSubmit={submit}><div className="modes"><div className="switch" aria-label="Query mode">
          {['search','answer'].map(m => <button key={m} type="button" aria-pressed={mode === m} onClick={() => { if (m !== mode) { clear(); setMode(m); } }}>
            {m === 'search' ? <Search size={16}/> : <BookOpen size={16}/>} {m === 'search' ? 'Search' : 'Answer'}</button>)}</div>
          {mode === 'answer' && <label className="configuration">Method <select value={config} onChange={e => setConfig(e.target.value)}>
            <option value="pipeline">Pipeline</option><option value="agent">Agent</option></select></label>}</div>
          <div className="query"><Search size={21}/><input ref={queryBox} value={query} onChange={e => setQuery(e.target.value)} aria-label="Query"
            placeholder={mode === 'search' ? 'Search for a clause, party, or phrase' : 'Ask a question about the documents'} />
            <button className="action" disabled={!ready || busy || !query.trim()}>{mode === 'search' ? 'Search' : 'Answer'} <ArrowRight size={16}/></button></div>
          {(healthError || (health && !ready)) && <p className="availability" role="status">{healthError ||
            (!health.search_ready ? 'The search index is loading.' : 'The answer model is loading. Search is available.')}</p>}
        </form>
      </div>
      <div className="panes"><section className="results panel" aria-label={title}>
        <header className="panel-bar"><div><BookOpen size={17}/><h2>{title}</h2></div>
          {view !== 'browse' && <button className="link" onClick={clear}>Browse documents</button>}</header>
        {view === 'browse' && health?.search_ready && <Browse onOpen={open}/>}
        {busy && <p className="notice" role="status">{mode === 'search' ? 'Searching documents…' : 'Preparing answer…'}</p>}
        {error && <p className="notice warning" role="alert">{error}</p>}
        {stats && <p className="metrics">{view === 'search' ? `${results?.results.length} ${results?.results.length === 1 ? 'passage' : 'passages'}` : `${stats.model_calls} model ${stats.model_calls === 1 ? 'call' : 'calls'}`} · {stats.seconds.toFixed(2)} s</p>}
        {results?.route && <p className="route">Matched document · {results.route.title}</p>}
        {view === 'search' && results?.results.map(r => <Passage key={r.chunk_id} result={r} selection={selection} numbers={numbers} open={open}/>)}
        {view === 'search' && results?.results.length === 0 && <p className="notice">No passages matched the query.</p>}
        {view === 'answer' && <Answer answer={answer} steps={steps} selection={selection} open={open}/>}
      </section>
      <Reader key={readerVersion.current} selection={selection} mobileOpen={mobileOpen} onBack={back}/></div>
    </main>
  </>;
}
