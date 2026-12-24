import { useEffect, useState } from 'react';
import { AlertCircle, Check, ChevronRight, CircleDot, Download, FileDiff, FlaskConical, History, Loader2, MessageCircleQuestion, PanelRight, ShieldCheck, TerminalSquare, X } from 'lucide-react';

const VERB = {read_file:'Read',list_dir:'Listed',glob:'Found files',grep:'Searched',edit:'Edited',write_file:'Wrote',run:'Ran',
  run_tests:'Ran the tests',todo:'Updated the plan',ask_user:'Asked',explore:'Explored',remember:'Saved a preference',recall:'Looked up a preference'};
const RESULT = {tool_error:'error',denied:'blocked',skipped:'skipped',repeated:'repeated',invalid_args:'invalid',unknown_tool:'unknown tool'};
export const END = {done:['Done','ok'],unverified:['Done, changes not tested','warn'],tests_failed:['Tests failed','bad'],stopped:['Stopped','muted'],
  max_calls:['Stopped at the step limit','warn'],context_full:['Context full','bad'],cost_cap:['Spending limit reached','bad'],
  model_error:['Model error','bad'],stream_error:['Model connection lost','bad'],error:['Error','bad']};
const STAGES = [['scheduling','Allocating a GPU'],['loading','Loading the model'],['preparing','Preparing the workspace'],['starting-ui','Starting the workspace']];
const STAGE_INDEX = {starting:-1,uploading:-1,scheduling:0,loading:1,'model-ready':2,preparing:2,'starting-ui':3,ready:4};

export const duration = s => s < 60 ? Math.round(s) + ' s' : Math.floor(s / 60) + ' min ' + String(Math.round(s % 60)).padStart(2, '0') + ' s';
const clock = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');

export function Message({ text }) {
  if (!text) return null;
  return <div className="answer">{text.split(/(```[\s\S]*?```)/g).map((part, i) => part.startsWith('```')
    ? <pre key={i}>{part.replace(/^```[^\n]*\n?/, '').replace(/```$/, '')}</pre>
    : <span key={i}>{part.split(/(\*\*[^*]+\*\*|`[^`\n]+`)/g).map((t, j) => t.startsWith('**') ? <strong key={j}>{t.slice(2, -2)}</strong> : t.startsWith('`') ? <code key={j}>{t.slice(1, -1)}</code> : t)}</span>)}</div>;
}

function DiffLines({ text }) {
  const lines = text.split('\n'), start = lines.findIndex(l => l.startsWith('--- ') || l.startsWith('@@'));
  const body = start < 0 ? lines : lines.slice(start).filter(l => !l.startsWith('--- ') && !l.startsWith('+++ '));
  return <pre className="diffText">{body.map((l, i) => <span key={i} className={l.startsWith('@@') ? 'hunk' : l.startsWith('+') ? 'add' : l.startsWith('-') ? 'del' : ''}>{l || ' '}{'\n'}</span>)}</pre>;
}
export function diffCounts(text = '') {
  let add = 0, del = 0;
  for (const l of text.split('\n')) { if (l.startsWith('+') && !l.startsWith('+++')) add++; else if (l.startsWith('-') && !l.startsWith('---')) del++; }
  return { add, del };
}

function DiffCard({ path, diff, onOpen }) {
  const { add, del } = diffCounts(diff);
  return <details className="card diffCard" open><summary><ChevronRight size={13}/><FileDiff size={14}/><span className="target">{path}</span>
    <span className="counts"><b className="plus">+{add}</b> <b className="minus">−{del}</b></span></summary>
    <DiffLines text={diff}/>{onOpen && <button type="button" className="link" onClick={() => onOpen(path)}>Open in the workspace</button>}</details>;
}

function TestLine({ step }) {
  const o = step.outcome, running = !step.result;
  const label = running ? 'Running the tests' : o?.passed ? 'Tests passed' : o?.passed === false ? 'Tests failed' : 'Tests ran';
  return <details className={'testLine ' + (running ? 'running' : o?.passed ? 'pass' : o?.passed === false ? 'fail' : '')}>
    <summary>{running ? <Loader2 size={14} className="spin"/> : o?.passed ? <Check size={14}/> : o?.passed === false ? <X size={14}/> : <FlaskConical size={14}/>}
      <span>{label}</span>{o?.summary && <small>{o.summary}</small>}</summary>
    <pre>{[step.event.args?.cmd || step.event.command, step.result?.content].filter(Boolean).join('\n\n')}</pre></details>;
}

// Files a command changed (they have no diff event). Each opens its diff in the workspace's Changes tab.
function ChangedFiles({ paths, openFile }) {
  return <div className="changedFiles"><FileDiff size={13}/><span>Changed {paths.length === 1 ? '1 file' : paths.length + ' files'}:</span>
    {paths.map(p => openFile ? <button type="button" key={p} className="link" onClick={() => openFile(p)}>{p}</button> : <code key={p}>{p}</code>)}</div>;
}

function Step({ step, openFile }) {
  const body = <StepLine step={step} openFile={openFile}/>;
  return step.changed?.length ? <>{body}<ChangedFiles paths={step.changed} openFile={openFile}/></> : body;
}

function StepLine({ step, openFile }) {
  const { kind, event: e, result } = step;
  if (kind === 'note') return <div className="note">{step.text}</div>;
  if (kind === 'diff') return <DiffCard path={step.path} diff={step.diff} onOpen={openFile}/>;
  if (kind === 'prompt') {
    if (step.reply === undefined) return null; // the open question is shown as a card below the turn
    return <div className="note"><ShieldCheck size={13}/>{e.type === 'permission' ? (step.reply ? 'Command approved' : 'Command declined') : 'Answered: ' + step.reply}</div>;
  }
  if (kind === 'thinking') return <details className="step"><summary><ChevronRight size={13}/><span className="verb">Thinking</span></summary><pre>{step.text}</pre></details>;
  if (step.test) return <TestLine step={step}/>;
  if (step.diff) return <DiffCard path={e.args.path} diff={step.diff} onOpen={openFile}/>;
  const target = e.args?.path || e.args?.cmd || e.args?.query || e.args?.pattern || e.args?.question || e.command || '';
  return <details className="step"><summary><ChevronRight size={13}/><span className="verb">{VERB[e.name] || e.name}</span>
    {target && <span className="target">{target}</span>}
    {!result ? <Loader2 size={12} className="spin state"/> : result.status === 'ok' ? <Check size={12} className="state ok"/> : <b className="state warn">{RESULT[result.status] || result.status}</b>}</summary>
    <pre>{[Object.keys(e.args || {}).length ? JSON.stringify(e.args, null, 2) : '', result?.content].filter(Boolean).join('\n\n')}</pre></details>;
}

function PromptCard({ event, post }) {
  const [answer, setAnswer] = useState('');
  const command = event.type === 'permission';
  return <section className="card promptCard" data-testid="prompt"><div className="cardTitle">{command ? <ShieldCheck size={15}/> : <MessageCircleQuestion size={15}/>}{command ? 'The agent asks to run a command' : 'The agent has a question'}</div>
    {command ? <><pre>{event.cmd}</pre><div className="row end"><button type="button" className="btn" onClick={() => post('approve', { request: event.seq, approved: false })}>Decline</button>
      <button type="button" className="btn primary" onClick={() => post('approve', { request: event.seq, approved: true })}><Check size={13}/>Approve</button></div></>
      : <form onSubmit={e => { e.preventDefault(); if (answer.trim()) post('answer', { request: event.seq, text: answer.trim() }); }}><p>{event.question}</p>
        <div className="row"><input aria-label="Your answer" value={answer} onChange={e => setAnswer(e.target.value)} placeholder="Type your answer"/><button className="btn primary" disabled={!answer.trim()}>Answer</button></div></form>}</section>;
}

export function Warming({ warm, modelName }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t); }, []);
  const index = STAGE_INDEX[warm.state] ?? 0;
  const current = warm.state === 'uploading' ? 'Uploading the archive' : warm.state === 'starting' ? 'Requesting a session'
    : warm.state === 'loading' ? 'Loading ' + modelName + ' onto the GPU' : (STAGES[index]?.[1] || 'Starting');
  return <section className="card warmCard" role="status" aria-live="polite"><div className="cardTitle"><Loader2 size={15} className="spin"/>Warming up<span className="elapsed">{clock((now - warm.started) / 1000)}</span></div>
    <p>{current}{warm.eta > 0 ? <> · about {duration(warm.eta)} left</> : warm.eta === 0 ? <> · almost ready</> : null}</p>
    <ol className="stages">{STAGES.map(([key, label], i) => <li key={key} className={i < index ? 'done' : i === index ? 'now' : ''}><i/>{label}</li>)}</ol></section>;
}

function TurnFooter({ turn, live, busy, post, openPanel, download }) {
  const [confirm, setConfirm] = useState(false);
  if (!turn.status) return null;
  const [label, tone] = END[turn.status] || [turn.status, 'muted'];
  const files = turn.files.size;
  return <div className="turnFoot"><span className={'status ' + tone}><CircleDot size={11}/>{label}</span>
    {turn.end && turn.ts && <span className="meta">{duration(turn.end - turn.ts)}</span>}
    {!!files && <span className="meta">{files} {files === 1 ? 'file' : 'files'} changed</span>}
    {live && <span className="actions">{!!files && <button type="button" className="link" onClick={() => openPanel('changes')}><PanelRight size={13}/>Review changes</button>}
      <button type="button" className="link" onClick={download}><Download size={13}/>Download .zip</button>
      {turn.text && <button type="button" className="link" disabled={busy} onClick={() => setConfirm(true)}><History size={13}/>Restore files</button>}</span>}
    {confirm && <div className="confirm"><p>Restore the files to how they were before this request? The conversation stays.</p>
      <button type="button" className="btn" onClick={() => setConfirm(false)}>Cancel</button> <button type="button" className="btn primary" onClick={async () => { if (await post('restore', { turn: turn.id })) setConfirm(false); }}>Restore files</button></div>}</div>;
}

export default function Chat({ view, live, busy, post, pendingText, warm, failure, onRetry, modelName, openFile, openPanel, download }) {
  const turns = view.turns;
  return <>
    {!turns.length && pendingText && <article className="turn"><div className="you">{pendingText}</div></article>}
    {turns.map((t, i) => <article className="turn" key={t.id}>
      {t.text && <div className="you">{t.text}</div>}
      <div className="agentSide">
        {t.steps.map(s => <Step key={s.id} step={s} openFile={live ? openFile : null}/>)}
        {!t.status && i === turns.length - 1 && busy && !view.prompt && <div className="note working"><Loader2 size={13} className="spin"/>Working</div>}
        <Message text={t.answer}/>
        <TurnFooter turn={t} live={live} busy={busy} post={post} openPanel={openPanel} download={download}/>
      </div></article>)}
    {view.prompt && live && <PromptCard key={view.prompt.seq} event={view.prompt} post={post}/>}
    {warm && !warm.error && <Warming warm={warm} modelName={modelName}/>}
    {failure && <section className="card failCard" role="alert"><div className="cardTitle"><AlertCircle size={15}/>{failure.title}</div><p>{failure.text}</p>
      {onRetry && <button type="button" className="btn" onClick={onRetry}>Edit and try again</button>}</section>}
    {!!view.todo.length && busy && <section className="card todoCard"><div className="cardTitle"><TerminalSquare size={14}/>Plan</div><ol>{view.todo.map((item, i) => <li key={i}>{item}</li>)}</ol></section>}
  </>;
}
