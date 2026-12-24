import { Monitor, Moon, Plus, Sun, X } from 'lucide-react';

const when = t => {
  const d = new Date(t), today = new Date().toDateString() === d.toDateString();
  return today ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : d.toLocaleDateString([], { month: 'short', day: 'numeric' });
};
const DOT = { running: 'Running', waiting: 'Waiting for your answer', approval: 'Waiting for your approval', warming: 'Warming up', done: 'Done',
  ended: 'Ended', error: 'Error', idle: 'Ready', ready: 'Workspace open' };

export default function Sidebar({ chats, activeId, onSelect, onNew, canNew, newHint, theme, open, onClose, home, note }) {
  const ThemeIcon = theme.pref === 'dark' ? Moon : theme.pref === 'light' ? Sun : Monitor;
  return <aside className={'sidebar' + (open ? ' open' : '')} aria-label="Chats">
    <div className="sideTop"><span className="brand"><i aria-hidden="true"/>Local Coder</span>
      <button type="button" className="iconBtn onlyPhone" aria-label="Close the chat list" onClick={onClose}><X size={16}/></button></div>
    {home}
    <button type="button" className="newChat" disabled={!canNew} title={canNew ? 'Start a new chat' : newHint} onClick={onNew}><Plus size={15}/>New chat</button>
    <div className="label">Chats</div>{note && <p className="sideNote">{note}</p>}
    <nav className="chatList">{!chats.length && <p className="muted small">Chats are kept in this browser.</p>}
      {chats.map(c => <button type="button" key={c.id} className="chatItem" aria-current={c.id === activeId ? 'page' : undefined} onClick={() => onSelect(c.id)}>
        <span className="chatTitle">{c.title || 'New chat'}</span>
        <span className="chatMeta"><i className={'dot ' + (c.status || 'idle')} title={DOT[c.status] || ''}/>{DOT[c.status] || 'Ready'} · {when(c.updated || c.created)}</span></button>)}</nav>
    <div className="sideFoot"><button type="button" className="themeBtn" onClick={theme.cycle} aria-label={'Theme: ' + theme.pref + '. Change the theme'}><ThemeIcon size={14}/>Theme: {theme.pref === 'system' ? 'system' : theme.pref}</button></div>
  </aside>;
}
