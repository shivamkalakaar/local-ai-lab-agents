import { useEffect, useRef, useState } from 'react';
import { ArrowUp, Check, ChevronDown, Cpu, FolderGit2, Square, X } from 'lucide-react';

export function ModelPicker({ models, value, onChange, locked }) {
  const [open, setOpen] = useState(false), box = useRef(null);
  useEffect(() => {
    if (!open) return;
    const close = e => { if (e.key === 'Escape' || (e.type === 'pointerdown' && !box.current?.contains(e.target))) setOpen(false); };
    document.addEventListener('pointerdown', close); document.addEventListener('keydown', close);
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', close); };
  }, [open]);
  const current = models.find(m => m.id === value);
  const measured = models.filter(m => m.score);
  return <div className="picker" ref={box}>
    <button type="button" className="pickerButton" aria-haspopup="listbox" aria-expanded={open} disabled={locked || !models.length}
      title={locked ? 'The model is fixed once a chat starts.' : 'Choose a model'} onClick={() => setOpen(!open)}>
      <Cpu size={13}/><span>{current?.name || 'Model'}</span>{!locked && <ChevronDown size={13}/>}</button>
    {open && <div className="pickerMenu" role="listbox" aria-label="Models">
      {models.map(m => { const available = m.status === 'available'; return <button type="button" role="option" key={m.id} aria-selected={m.id === value} disabled={!available}
        onClick={() => { onChange(m.id); setOpen(false); }}>
        <span className="pmName"><b>{m.name}</b><small>{m.maker} · {m.size} · {m.license}</small></span>
        <span className="pmScore">{!available ? <em>Coming soon</em> : m.score ? <><b>{m.score.value}</b><small>{m.score.benchmark}</small></> : <small>Not yet measured</small>}</span>
        <span className="pmCheck">{m.id === value && <Check size={14}/>}</span></button>; })}
      {!!measured.length && <p className="pmNote">Scores are our own measurements. {measured.map(m => <span key={m.id}>{m.name}: {m.score.source}. {m.score.url && <a href={m.score.url} target="_blank" rel="noopener noreferrer">Method</a>}</span>)}</p>}
    </div>}
  </div>;
}

export default function Composer({ value, setValue, onSubmit, busy, disabled, placeholder, models, model, setModel, modelLocked,
  source, clearSource, onStop, extra, inputRef }) {
  const own = useRef(null), input = inputRef || own;
  useEffect(() => {
    const el = input.current; if (!el) return;
    el.style.height = 'auto'; el.style.height = Math.min(el.scrollHeight, 200) + 'px';
  }, [value, input]);
  const submit = () => { if (value.trim() && !disabled) onSubmit(); };
  return <form className="composer" onSubmit={e => { e.preventDefault(); submit(); }}>
    {source && <div className="sourceChip"><FolderGit2 size={13}/><span>{source}</span>{clearSource && <button type="button" aria-label="Use an empty workspace instead" onClick={clearSource}><X size={12}/></button>}</div>}
    <textarea ref={input} rows={1} aria-label="Message" value={value} placeholder={placeholder} disabled={disabled && !busy}
      onChange={e => setValue(e.target.value)}
      onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit(); } }}/>
    <div className="composerBar"><ModelPicker models={models} value={model} onChange={setModel} locked={modelLocked}/>{extra}<span className="grow"/>
      {busy && <button type="button" className="btn stop" onClick={onStop}><Square size={10}/>Stop</button>}
      <button className="send" aria-label={busy ? 'Send a message to the running agent' : 'Send'} disabled={disabled || !value.trim()}><ArrowUp size={16}/></button></div>
  </form>;
}
