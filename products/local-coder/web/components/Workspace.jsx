import { useEffect, useRef, useState } from 'react';
import { Check, Download, FileCode2, FolderTree, GitCompareArrows, TerminalSquare, X } from 'lucide-react';
import Editor from './Editor';
import Explorer, { FileIcon } from './Explorer';
import { api } from '../lib/session';

const EMPTY = { files: [], changes: {} };

function Terminal({ commands }) {
  if (!commands.length) return <p className="empty">Command output will appear here.</p>;
  return <div className="termBody">{commands.map(s => <div key={s.id}><strong><em>$</em> {s.event.args?.cmd || s.event.command || 'run tests'}</strong>
    {s.result && <pre>{s.result.content}</pre>}</div>)}</div>;
}

// The workspace panel: files, pending changes (accept or reject) and command output. Monaco loads on first use.
export default function Workspace({ open, onClose, tab, setTab, focus, conn, sessionId, name, revision, busy, post, terminal, dark, download }) {
  const [tree, setTree] = useState(EMPTY), [selected, setSelected] = useState(''), [data, setData] = useState(null), [notice, setNotice] = useState('');
  // A tree requested before an Accept or Reject may answer after it and list the file again; such answers are
  // dropped (the review action's own files_changed event brings a fresh tree).
  const epoch = useRef(0);
  const decide = (action, fields) => { epoch.current++; return post(action, fields); };
  const changes = Object.keys(tree.changes).sort();
  const review = tab === 'changes', path = review ? (tree.changes[selected] ? selected : changes[0]) : selected;
  useEffect(() => { if (focus?.path) setSelected(focus.path); }, [focus]);
  useEffect(() => {
    if (!open || !sessionId || !conn) return;
    const ctl = new AbortController(), mine = epoch.current;
    api('tree', { session_id: sessionId }, undefined, ctl.signal, conn).then(t => {
      if (mine !== epoch.current) return;
      setTree(t);
      setSelected(prev => prev && t.files.includes(prev) ? prev : t.files.find(p => /^readme\.md$/i.test(p)) || t.files[0] || '');
    }).catch(e => { if (!ctl.signal.aborted) setNotice(e.message); });
    return () => ctl.abort();
  }, [open, sessionId, revision, conn]);
  useEffect(() => {
    setNotice('');
    if (!open || !sessionId || !path || tab === 'terminal' || !conn) return;
    const ctl = new AbortController();
    api(review ? 'diff' : 'file', { session_id: sessionId, path }, undefined, ctl.signal, conn)
      .then(d => setData({ ...d, review })).catch(e => { if (!ctl.signal.aborted) { setData(null); setNotice(e.message); } });
    return () => ctl.abort();
  }, [open, sessionId, review, path, tab, tree, conn]); // a new tree follows each file change, so the view refreshes after it
  const active = data && data.path === path && data.review === review ? data : null;
  const tabs = [['files', 'Files', FolderTree], ['changes', 'Changes', GitCompareArrows], ['terminal', 'Terminal', TerminalSquare]];
  return <aside className={'workspace' + (open ? ' open' : '')} aria-label="Workspace" aria-hidden={!open} inert={!open}>
    <div className="wsHead"><span className="wsName" title={name}>{name || 'Workspace'}</span>
      <div className="tabs" role="tablist">{tabs.map(([key, label, Icon]) => <button type="button" role="tab" key={key} aria-selected={tab === key} onClick={() => setTab(key)}>
        <Icon size={13}/>{label}{key === 'changes' && !!changes.length && <b>{changes.length}</b>}</button>)}</div>
      <span className="grow"/>
      <button type="button" className="iconBtn" disabled={!conn} title="Download the project as a .zip file" aria-label="Download the project as a .zip file" onClick={download}><Download size={15}/></button>
      <button type="button" className="iconBtn" aria-label="Close the workspace" onClick={onClose}><X size={16}/></button></div>
    {!conn ? <p className="empty">This chat's workspace has ended. Its diffs stay in the chat; files are not kept in the browser.</p>
      : tab === 'terminal' ? <Terminal commands={terminal}/>
        : <div className="wsBody">
          <div className="wsList">{review ? (!changes.length ? <p className="empty small">No pending changes.</p>
            : changes.map(p => <button type="button" key={p} className={'treeRow' + (p === path ? ' selected' : '')} title={p} onClick={() => setSelected(p)}>
              <FileIcon path={p}/><span>{p}</span><b className={'badge ' + tree.changes[p]}>{tree.changes[p]}</b></button>))
            : <Explorer files={tree.files} changes={tree.changes} selected={path} open={p => setSelected(p)}/>}</div>
          <div className="wsView">
            {path && <div className="crumb"><span>{path}</span>{review && active && <span className="row">
              <button type="button" className="btn" disabled={busy} onClick={() => decide('reject', { path, version: active.version })}><X size={13}/>Reject</button>
              <button type="button" className="btn primary" disabled={busy} onClick={() => decide('accept', { path, version: active.version })}><Check size={13}/>Accept</button></span>}</div>}
            {open && active && !active.notice ? <Editor path={path} dark={dark} text={review ? active.modified : active.text} original={review ? active.original : undefined}/>
              : <div className="editorEmpty"><FileCode2 size={20}/><p>{notice || active?.notice || (path ? 'Opening the file' : review ? 'All changes reviewed' : 'Select a file')}</p></div>}
          </div></div>}
  </aside>;
}
