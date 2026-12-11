import { useEffect, useRef, useState } from 'react';
import { ArrowUp, Bot, Check, ChevronRight, Circle, CornerDownLeft, History, ListChecks, MessageSquare, ShieldCheck, Square, Workflow } from 'lucide-react';

export const demoPrompt = 'Fix the pace calculation for zero or negative distances, update the usage note, and run the tests.';
const labels = {read_file:'Read file',list_dir:'List folder',todo:'Update plan',edit:'Edit file',write_file:'Write file',run:'Run command',run_tests:'Run tests',ask_user:'Ask a question',grep:'Search files'};

function Message({text}) {
  return <div className="answer">{text.split(/(```[\s\S]*?```)/g).map((part,i) => part.startsWith('```')
    ? <pre key={i}>{part.replace(/^```[^\n]*\n?/, '').replace(/```$/, '')}</pre>
    : <span key={i}>{part.split(/(\*\*[^*]+\*\*|`[^`\n]+`)/g).map((t,j) => t.startsWith('**') ? <strong key={j}>{t.slice(2,-2)}</strong> : t.startsWith('`') ? <code key={j}>{t.slice(1,-1)}</code> : t)}</span>)}</div>;
}
function Step({step}) {
  const {kind,event:e,result} = step;
  if (kind === 'note') return <div className="stepNote">{step.text}</div>;
  if (kind === 'prompt') return <div className="stepNote"><ShieldCheck size={13}/>{step.reply === undefined ? 'Awaiting reply' : e.type === 'permission' ? (step.reply ? 'Command approved' : 'Command declined') : 'Question answered'}</div>;
  const tool = kind === 'tool';
  return <details className="step"><summary><ChevronRight size={13}/><span>{tool ? (labels[e.name] || e.name) : 'Thinking'}</span>
    {tool && <small>{e.args.path || e.args.cmd || e.command || ''}</small>}
    {tool && result && <b className={result.status === 'ok' ? 'ok' : 'warn'}>{result.status === 'ok' ? <Check size={12}/> : result.status}</b>}</summary>
    <pre>{tool ? [JSON.stringify(e.args,null,2), result?.content].filter(Boolean).join('\n\n') : step.text}</pre></details>;
}
function Request({event, post}) {
  const [answer, setAnswer] = useState('');
  const command = event.type === 'permission';
  return <section className="approval" data-testid="approval"><div className="cardHeading"><ShieldCheck size={16}/>{command ? 'Command approval' : 'Question from the agent'}</div>
    {command ? <><pre>{event.cmd}</pre><div className="actions"><button onClick={() => post('approve',{request:event.seq,approved:false})}>Decline</button>
    <button className="primary" onClick={() => post('approve',{request:event.seq,approved:true})}><Check size={13}/>Approve</button></div></>
    : <form onSubmit={e=>{e.preventDefault();post('answer',{request:event.seq,text:answer});}}><p>{event.question}</p><input aria-label="Your answer" value={answer} onChange={e=>setAnswer(e.target.value)}/><button disabled={!answer.trim()}>Answer</button></form>}</section>;
}
export default function Agent({view, session, post, error, busy, reviewCount, showReview}) {
  const [draft,setDraft] = useState(''), [sending,setSending] = useState(false), [confirmation,setConfirmation] = useState(null);
  const scroll = useRef(null), follow = useRef(true), input = useRef(null);
  useEffect(() => {
    let task = new URLSearchParams(location.hash.slice(1)).get('task');
    try { task = task || sessionStorage.getItem('local-coder-task'); sessionStorage.removeItem('local-coder-task'); } catch {}
    if (task) setDraft(task.slice(0, 4000));
  }, []);
  useEffect(() => { if (follow.current && scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight; }, [view]);
  async function submit() {
    if (!draft.trim() || sending) return;
    setSending(true);
    if (await post(busy ? 'steer' : 'send', busy ? {text:draft} : {message:draft})) { setDraft(''); follow.current=true; }
    setSending(false);
  }
  return <section className="agent pane" aria-label="Agent conversation">
    <div className="paneHead"><span><Bot size={16}/>Agent</span><small><i className={'dot '+(busy?'working':'')}/>{busy?'Working':'Ready'}</small></div>
    <div className="chatScroll" ref={scroll} onScroll={e=>{const n=e.currentTarget;follow.current=n.scrollHeight-n.clientHeight-n.scrollTop<60;}}>
      {!view.turns.length && <div className="emptyChat"><div className="agentGlyph"><Workflow size={24}/></div><h2>Start a request</h2><p>Ask about a file, plan a change, or run the project tests.</p>
      {session?.model === 'Scripted model' && <button onClick={()=>{setDraft(demoPrompt);input.current?.focus();}}><FileTask/>Fix the pace calculation<ChevronRight size={13}/></button>}</div>}
      {view.turns.map(t=><article className="turn" key={t.id}><div className="msgHeader"><span><MessageSquare size={13}/>You</span><time>{new Date(t.ts*1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}</time></div>
        <div className="userMsg">{t.text}</div>{t.text!=='Request failed' && <button className="quiet restore" disabled={busy} onClick={()=>setConfirmation(t.id)}><History size={12}/>Restore</button>}
        {confirmation===t.id && <div className="confirm"><p>Restore files to the start of this request? Your conversation stays here.</p><button onClick={()=>setConfirmation(null)}>Cancel</button> <button onClick={async()=>{if(await post('restore',{turn:t.id}))setConfirmation(null);}}>Restore files</button></div>}
        <div className="msgHeader local"><span><Workflow size={14}/>Local Coder</span>{t.status && <small>{t.status}</small>}</div>
        {!!t.steps.length && <details className="steps" open={!t.status || undefined}><summary><ChevronRight size={13}/>{t.steps.length} steps</summary>{t.steps.map(s=><Step key={s.id} step={s}/>)}</details>}
        <Message text={t.answer}/></article>)}
      {!!view.todo.length && <div className="todo"><div className="label"><ListChecks size={14}/>Plan</div>{view.todo.map((item,i)=><div key={i}><Circle size={8}/>{item}</div>)}</div>}
      {!!reviewCount && <button className="reviewLink" onClick={showReview}>Review {reviewCount} changed {reviewCount===1?'file':'files'}<ChevronRight size={14}/></button>}
    </div>
    {view.prompt && <Request key={view.prompt.seq} event={view.prompt} post={post}/>}
    {error && <p className="error" role="alert">{error}</p>}
    <form className="composer" onSubmit={e=>{e.preventDefault();submit();}}><textarea ref={input} aria-label="Message" value={draft} placeholder={busy?'Steer this request…':'Ask Local Coder…'} onChange={e=>setDraft(e.target.value)}
      onKeyDown={e=>{if(e.key==='Enter' && !e.shiftKey && !e.nativeEvent.isComposing){e.preventDefault();submit();}}}/>
      <div><small><CornerDownLeft size={12}/>{busy?'Steer':'Send'}</small><span>{busy && <button className="stop" type="button" onClick={()=>post('stop')}><Square size={11}/>Stop</button>}
      <button className="send" aria-label={busy?'Send steering':'Send request'} disabled={!session||sending||!draft.trim()}><ArrowUp size={16}/></button></span></div></form>
  </section>;
}
function FileTask(){return <ListChecks size={14}/>;}
