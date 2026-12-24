import { useRef, useState } from 'react';
import { BookOpen, FileArchive, Github, KeyRound } from 'lucide-react';

const GITHUB = /^https:\/\/github\.com\/[A-Za-z0-9_.-]{1,100}\/[A-Za-z0-9_.-]{1,100}?(\.git)?\/?$/;

// Start options for a new hosted chat. The typed task is the composer; these choose the workspace.
export default function Start({ gallery, source, setSource, setTask, code, setCode, testCommand, setTestCommand, setNotice }) {
  const [open, setOpen] = useState(''), [url, setUrl] = useState(''), file = useRef(null);
  const toggle = name => setOpen(open === name ? '' : name);
  function useRepository(e) {
    e.preventDefault();
    const value = url.trim();
    if (!GITHUB.test(value)) return setNotice('Enter an address of the form https://github.com/owner/repository.');
    setNotice(''); setSource({ kind: 'github', url: value });
  }
  function pickArchive(e) {
    const archive = e.target.files?.[0];
    e.target.value = '';
    if (!archive) return;
    if (archive.size > 10 * 2 ** 20) return setNotice('The archive exceeds 10 MB.');
    setNotice(''); setSource({ kind: 'zip', file: archive }); setOpen('zip');
  }
  const needsTests = source.kind === 'github' || source.kind === 'zip';
  return <div className="start">
    <div className="options" role="group" aria-label="Start from">
      <button type="button" className="option" aria-pressed={source.kind === 'zip'} onClick={() => file.current?.click()}><FileArchive size={15}/>Upload a zip</button>
      <button type="button" className="option" aria-expanded={open === 'github'} aria-pressed={source.kind === 'github'} onClick={() => toggle('github')}><Github size={15}/>GitHub repository</button>
      <button type="button" className="option" aria-expanded={open === 'examples'} aria-pressed={source.kind === 'gallery'} onClick={() => toggle('examples')}><BookOpen size={15}/>Example tasks</button>
      <input ref={file} type="file" accept=".zip,application/zip" hidden onChange={pickArchive}/>
    </div>
    {open === 'github' && <form className="panel" onSubmit={useRepository}><label htmlFor="repo">Public repository address</label>
      <div className="row"><input id="repo" type="url" inputMode="url" spellCheck="false" placeholder="https://github.com/owner/repository" value={url} onChange={e => setUrl(e.target.value)}/><button className="btn">Use</button></div>
      <small>The default branch is cloned: at most 20,000 files and 200 MB.</small></form>}
    {open === 'examples' && <div className="panel examples">{gallery.challenges?.map(c => <button type="button" key={c.slug} className="example" aria-pressed={source.slug === c.slug}
      onClick={() => { setSource({ kind: 'gallery', slug: c.slug, title: c.title }); setTask(c.task); setOpen(''); }}>
      <span className="exTop"><b>{c.title}</b><small>{c.language} · {c.kind}</small></span><span className="exText">{c.summary}</span>
      {c.measured && <small className="exRate">Solved in {c.measured.solved} of {c.measured.runs} measured runs</small>}</button>)}
      {gallery.source && <small className="exSource">{gallery.source}</small>}</div>}
    {needsTests && <div className="panel"><label htmlFor="tests">Test command (optional)</label>
      <input id="tests" maxLength={300} spellCheck="false" placeholder="go test ./..." value={testCommand} onChange={e => setTestCommand(e.target.value)}/>
      <small>When empty, a command is inferred from the build files.</small></div>}
    <div className="codeRow"><KeyRound size={14}/><label htmlFor="code">Invite code</label>
      <input id="code" autoComplete="off" spellCheck="false" placeholder="ABCD-EFGH-JKLM" value={code} onChange={e => setCode(e.target.value)}/></div>
  </div>;
}
