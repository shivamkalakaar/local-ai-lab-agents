'use client';

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ChevronLeft, ChevronRight, FileText } from 'lucide-react';
import { formatSource, request } from '../lib/api';

const WINDOW = 12000;
const BLOCK = 560;
const ESTIMATE = 130;

// All public offsets count Unicode code points. Slice an array of code points so
// supplementary characters do not shift any following citation by one.
function blocks(page, marks, selected) {
  const points = Array.from(page.text);
  const end = page.offset + points.length;
  const boundaries = new Set([page.offset, end]);
  const spans = marks.filter(s => s.start < end && s.end > page.offset);
  for (const s of spans) {
    boundaries.add(Math.max(s.start, page.offset));
    boundaries.add(Math.min(s.end, end));
  }
  const edges = [...boundaries].sort((a, b) => a - b);
  const result = [];
  for (let i = 1; i < edges.length; i++) {
    let start = edges[i - 1];
    const right = edges[i];
    const mark = spans.find(s => s.sid === selected && s.start <= start && s.end >= right)
      || spans.find(s => s.start <= start && s.end >= right);
    while (start < right) {
      let stop = right;
      if (right - start > 2 * BLOCK) {
        stop = Math.min(start + BLOCK, right);
        while (stop < right && stop < start + 2 * BLOCK && !/\s/u.test(points[stop - page.offset - 1])) stop++;
      }
      const value = points.slice(start - page.offset, stop - page.offset).join('');
      const previous = result.at(-1);
      if (previous && previous.end - previous.start + stop - start < 2 * BLOCK) {
        previous.segments.push({ start, value, mark });
        previous.end = stop;
      } else {
        result.push({ start, end: stop, segments: [{ start, value, mark }] });
      }
      start = stop;
    }
  }
  return result;
}

function VirtualText({ page, marks, selected, focus }) {
  const rows = useMemo(() => blocks(page, marks, selected), [page, marks, selected]);
  const viewport = useRef(null);
  const mounted = useRef(new Map());
  const [heights, setHeights] = useState({});
  const [scroll, setScroll] = useState(0);
  const [height, setHeight] = useState(600);
  const followCitation = useRef(true);
  const positions = [0];
  for (const row of rows) positions.push(positions.at(-1) + (heights[row.start] ?? ESTIMATE));
  const first = Math.max(0, positions.findIndex(p => p >= scroll - height) - 1);
  const last = positions.findIndex(p => p > scroll + 2 * height);
  const targetRow = rows.findIndex(row => row.start <= focus && row.end > focus);

  useLayoutEffect(() => {
    if (!followCitation.current || targetRow < 0 || !selected) return;
    const node = viewport.current;
    const target = node.querySelector('mark[data-start="' + focus + '"][data-selected="true"]');
    if (target) {
      node.scrollTop += target.getBoundingClientRect().top - node.getBoundingClientRect().top - Math.min(96, height / 4);
    } else {
      node.scrollTop = Math.max(0, positions[targetRow] - height / 3);
    }
    setScroll(node.scrollTop);
  }, [targetRow, height, heights, first, last, focus, selected]);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(entries => {
      setHeights(previous => {
        const updated = { ...previous };
        let changed = false;
        for (const entry of entries) {
          const key = entry.target.dataset.start;
          const h = entry.target.getBoundingClientRect().height;
          if (h !== previous[key]) { updated[key] = h; changed = true; }
        }
        return changed ? updated : previous;
      });
    });
    mounted.current.forEach(node => observer.observe(node));
    const outer = new ResizeObserver(() => setHeight(viewport.current.clientHeight));
    outer.observe(viewport.current);
    return () => { observer.disconnect(); outer.disconnect(); };
  }, [first, last, rows]);

  return <div ref={viewport} className="reader-scroll" tabIndex={0} aria-label="Document text"
    onWheel={() => { followCitation.current = false; }} onTouchStart={() => { followCitation.current = false; }}
    onPointerDown={() => { followCitation.current = false; }} onKeyDown={() => { followCitation.current = false; }}
    onScroll={e => setScroll(e.currentTarget.scrollTop)}>
    <div className="virtual-sheet" style={{ height: positions.at(-1) }}>
      {rows.slice(first, last < 0 ? undefined : last).map((row, i) =>
        <div className="text-block" key={row.start} data-start={row.start} style={{ top: positions[first + i] }}
          ref={node => { if (node) mounted.current.set(row.start, node); else mounted.current.delete(row.start); }}>
          {row.segments.map(({ start, value, mark }) => mark
            ? <mark key={start} data-start={start} data-sid={mark.sid} data-selected={mark.sid === selected}>{value}</mark>
            : <span key={start}>{value}</span>)}
        </div>)}
    </div>
  </div>;
}

export default function Reader({ selection, mobileOpen, onBack }) {
  const [page, setPage] = useState(null);
  const [offset, setOffset] = useState(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const start = offset ?? Math.max(0, (selection?.start || 0) - 1200);
  const marks = useMemo(() => selection?.marks || [], [selection]);
  useEffect(() => {
    if (!selection) return;
    const ctl = new AbortController();
    setPage(null);
    setError('');
    (async () => {
      // An unusually long cited sentence can straddle several response windows.
      const stop = offset === null ? Math.max(start + WINDOW, selection.end || 0) : start + WINDOW;
      let cursor = start;
      let combined;
      while (cursor < stop) {
        const params = new URLSearchParams({ doc_id: selection.doc_id, start: cursor, end: Math.min(stop, cursor + WINDOW) });
        const piece = await (await request('/api/doc?' + params, { signal: ctl.signal })).json();
        if (piece.doc_id !== selection.doc_id || piece.offset !== cursor) throw Error('The source window did not match the request.');
        const count = Array.from(piece.text).length;
        if (!count && cursor < piece.length) throw Error('The source window was empty.');
        if (!combined) combined = { ...piece, text: '' };
        combined.text += piece.text;
        cursor += count;
        if (cursor >= piece.length) break;
      }
      if (!ctl.signal.aborted) setPage({ ...combined, end: cursor });
    })().catch(e => { if (!ctl.signal.aborted) setError(e.message); });
    return () => ctl.abort();
  }, [selection, start, offset, attempt]);

  return <section className={'reader panel' + (mobileOpen ? ' mobile-open' : '')} aria-label="Source document">
    <header className="panel-bar"><div><FileText size={17}/><h2>Source document</h2></div>
      <button type="button" className="back link" onClick={onBack}><ArrowLeft size={15}/> Results</button>
    </header>
    {!selection ? <div className="reader-empty"><FileText size={38} strokeWidth={1}/><h3>Select a document</h3>
      <p>Open a document or a citation to read the source.</p></div> : <>
      <div className="document-title"><span className="source">{formatSource(page?.source || selection.source)}{page?.license && ' · ' + page.license}</span>
        <h3>{page?.title || selection.title}</h3></div>
      {error ? <p className="notice" role="alert">{error} <button className="link" onClick={() => setAttempt(x => x + 1)}>Retry</button></p>
        : !page ? <p className="notice" role="status">Loading document…</p>
        : <><VirtualText key={page.offset + ':' + page.end} page={page} marks={marks} selected={selection.sid}
          focus={offset === null ? selection.start : page.offset}/>
          <footer className="window-nav"><span>Characters {page.offset.toLocaleString()}–{page.end.toLocaleString()} of {page.length.toLocaleString()}</span>
            <div><button title="Previous window" aria-label="Previous window" disabled={!page.offset}
              onClick={() => setOffset(Math.max(0, page.offset - WINDOW))}><ChevronLeft size={17}/></button>
            <button title="Next window" aria-label="Next window" disabled={page.end >= page.length}
              onClick={() => setOffset(page.end)}><ChevronRight size={17}/></button></div></footer></>}
    </>}
  </section>;
}
