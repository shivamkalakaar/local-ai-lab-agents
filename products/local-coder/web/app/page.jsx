'use client';
import { useEffect, useState } from 'react';
import { Activity, BookOpen, Check, ChevronDown, ChevronRight, Code2, Cpu, Download, Files, FolderGit2, GitCompareArrows, ListTree, PanelLeft, Shield, ShieldCheck, Terminal, Workflow, X, Zap } from 'lucide-react';
import Agent from '../components/Agent';
import Editor from '../components/Editor';
import Explorer, { FileIcon } from '../components/Explorer';
import { api, downloadProject, useSession } from '../lib/session';

const EMPTY = {files:[],changes:{}};
const base = path => path.split('/').pop();
function TerminalPane({commands}) {
  const [expanded,setExpanded] = useState(true);
  const last=commands.at(-1);
  return <section className={'terminal '+(expanded?'expanded':'')}><button className="termHead" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}><span><Terminal size={14}/>Terminal</span><span>{commands.length || ''}<ChevronDown size={13}/></span></button>
    {expanded && <div className="termBody">{!last ? <span className="subtle">Command output will appear here.</span> : commands.map(s=><div key={s.id}><strong><em>❯</em> {s.event.args.cmd || s.event.command}</strong>
      {s.result && <pre>{s.result.content}</pre>}</div>)}</div>}</section>;
}
export default function Page() {
  const {session,view,connection,post,error,setError}=useSession();
  const [tree,setTree]=useState(EMPTY),[selected,setSelected]=useState(''),[tabs,setTabs]=useState([]),[mode,setMode]=useState('editor');
  const [data,setData]=useState(null),[notice,setNotice]=useState(''),[mobile,setMobile]=useState('agent'),[sidebar,setSidebar]=useState(true);
  const id=session?.session_id, changes=Object.keys(tree.changes).sort(), busy=view.busy || !!session?.busy;
  const path=mode==='review'?(tree.changes[selected]?selected:changes[0]):selected;
  const metrics={...session,...view.metrics};
  useEffect(()=>{
    if(!id)return;
    const ctl=new AbortController();
    api('tree',{session_id:id},undefined,ctl.signal).then(t=>{
      setTree({...t,revision:view.revision});
      setTabs(prev=>prev.filter(p=>t.files.includes(p)));
      setSelected(prev=>prev&&t.files.includes(prev)?prev:t.files.find(p=>p==='pacekit/pace.py') || t.files.find(p=>/^readme\.md$/i.test(p)) || t.files[0] || '');
    }).catch(e=>{if(!ctl.signal.aborted)setError(e.message);});
    return ()=>ctl.abort();
  },[id,view.revision,setError]);
  useEffect(()=>{if(selected)setTabs(prev=>prev.includes(selected)?prev:[...prev,selected]);},[selected]);
  useEffect(()=>{
    setNotice('');
    if(!id||!path)return;
    const ctl=new AbortController();
    api(mode==='review'?'diff':'file',{session_id:id,path},undefined,ctl.signal).then(d=>setData({...d,mode})).catch(e=>{if(!ctl.signal.aborted){setData(null);setNotice(e.message);}});
    return ()=>ctl.abort();
  },[id,mode,path,tree.revision]);
  function open(p,review=false){setSelected(p);setMode(review?'review':'editor');setMobile('editor');}
  function close(p){const next=tabs.filter(t=>t!==p);setTabs(next);if(p===selected)setSelected(next.at(-1)||'');}
  function showReview(){setMode('review');setMobile('editor');}
  const activeData=data?.path===path&&data.mode===mode?data:null;
  const tokens=metrics.tokens || 0, limit=metrics.n_ctx || 0;
  return <main className={'studio mobile-'+mobile+(sidebar?'':' hideSide')}>
    <header className="top"><div className="brand"><span className="mark"><Code2 size={20}/></span><b>Local Coder</b></div><span className="separator"/>
      <div className="modeSwitch">{['agent','plan'].map(m=><button key={m} aria-pressed={session?.mode===m} disabled={busy||!id} onClick={()=>post('mode',{mode:m})}>{m==='agent'?<Workflow size={13}/>:<BookOpen size={13}/>} {m==='agent'?'Agent':'Plan'}</button>)}</div>
      <button className="auto" aria-pressed={!!session?.auto} disabled={busy||!id} title="Run permitted commands without asking" onClick={()=>post('mode',{auto:!session.auto})}><i/>Auto</button>
      <div className="runtime"><Cpu size={15}/><span>{session?.model?.replace('thinkingmachines/inkling-2-mini','Inkling 2 Mini') || 'Connecting'}</span>
      {session?.gpu && <small>{session.gpu}</small>}{session?.quant && <small>{session.quant}</small>}
      <span className="speed" title="Last generation speed"><Zap size={12}/>{metrics.tokens_per_second?.toFixed(1) ?? '—'} tok/s</span>
      <span className="ctx" title={tokens+' of '+limit+' context tokens'}>Context <meter min="0" max={limit||1} value={tokens}/>{Math.round(100*tokens/(limit||1))}%</span>{session?.cost!=null && <small>${session.cost.toFixed(4)}</small>}</div>
    </header>
    <nav className="mobileNav">{['files','editor','agent'].map(n=><button aria-pressed={mobile===n} key={n} onClick={()=>setMobile(n)}>{n}</button>)}</nav>
    <div className="body"><aside className="side pane"><div className="paneHead"><span><ListTree size={15}/>Explorer</span><small>{tree.files.length} files</small></div>
      <div className="repo"><FolderGit2 size={17}/><strong>{session?.workspace||'Workspace'}</strong><button className="quiet download" disabled={!id} title="Download the project as a zip file" aria-label="Download the project as a zip file" onClick={()=>downloadProject().catch(e=>alert(e.message))}><Download size={13}/></button></div>
      <Explorer files={tree.files} changes={tree.changes} selected={path} open={open}/>
      <div className="changes"><div className="label"><GitCompareArrows size={14}/>Changes <small>{changes.length}</small></div>{!changes.length?<p className="subtle">No pending changes</p>:changes.map(p=><button key={p} title={p} onClick={()=>open(p,true)}><FileIcon path={p}/><span>{base(p)}</span><b className={'badge '+tree.changes[p]}>{tree.changes[p]}</b></button>)}</div>
      <button className="trust" disabled={busy||!id} title="Allow Local Coder to read repository instructions" aria-pressed={!!session?.trusted} onClick={()=>post('trust',{trusted:!session.trusted})}>{session?.trusted?<ShieldCheck size={14}/>:<Shield size={14}/>} {session?.trusted?'Repository trusted':'Trust repository'}</button></aside>
      <section className="work pane"><div className="paneHead editorHead"><span><button className="iconButton sideToggle" aria-label="Toggle explorer" onClick={()=>setSidebar(!sidebar)}><PanelLeft size={15}/></button>Workspace</span>
        <div className="views"><button aria-pressed={mode==='editor'} onClick={()=>setMode('editor')}><Code2 size={13}/>Editor</button><button aria-pressed={mode==='review'} onClick={showReview}><GitCompareArrows size={13}/>Review <b>{changes.length}</b></button></div></div>
        <div className="tabs">{(mode==='review'?changes:tabs).map(p=><div className={'tab '+(p===path?'active':'')} key={p}><button title={p} onClick={()=>open(p,mode==='review')}><FileIcon path={p}/>{base(p)}</button>{mode==='editor'&&<button aria-label={'Close '+p} onClick={()=>close(p)}><X size={11}/></button>}</div>)}</div>
        {path && <div className="crumb"><span>{session?.workspace}<ChevronRight size={12}/>{path}</span><small>{mode==='review'?'Diff':'Read-only'}</small></div>}
        {mode==='review' && path && <div className="diffBar"><span><GitCompareArrows size={15}/>File changes</span><div><button disabled={busy||!activeData} onClick={()=>post('reject',{path,version:activeData.version})}><X size={13}/>Reject</button><button className="primary" disabled={busy||!activeData} onClick={()=>post('accept',{path,version:activeData.version})}><Check size={13}/>Accept</button></div></div>}
        {activeData && !activeData.notice ? <Editor path={path} text={mode==='review'?activeData.modified:activeData.text} original={mode==='review'?activeData.original:undefined}/>
        : <div className="editorEmpty"><Files size={23}/><p>{notice||activeData?.notice||(path?'Opening file…':mode==='review'?'All changes reviewed':'Select a file')}</p></div>}
        <TerminalPane commands={view.terminal}/></section>
      <Agent view={view} session={session} busy={busy} post={post} error={error} reviewCount={changes.length} showReview={showReview}/>
    </div><footer><span><i className="dot"/>{id && <>Connected<i className="footSep"/></>}{connection}</span><span><Activity size={12}/>{busy?'Request running':'Idle'}</span></footer>
  </main>;
}
