import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export const evidence = 'The receiving party shall return or destroy all confidential material within thirty days of written notice.';
const introduction = [
  'ARTICLE VII. RETURN OF MATERIALS',
  '',
  '7.1  Written notice',
  '',
  'A notice requesting the return of materials shall identify the information to which the request applies. The notice shall be sent to the address in Schedule A.',
  '',
  '7.2  Return and destruction',
  '',
  'The following procedure applies to records marked “confidential” and to copies retained in the project archive 📁.',
  evidence,
  'A responsible officer shall certify completion to the disclosing party in writing.',
  '',
  '7.3  Retention',
  '',
  'One archival copy may be retained solely for the purpose of demonstrating compliance. The retained copy remains subject to the obligations of this agreement.',
  '',
  'ARTICLE VIII. GENERAL PROVISIONS',
  '',
  '8.1  Notices',
  '',
  'Each party shall designate a contact for notices arising under this agreement.',
].join('\n');
const appendix = Array.from({ length: 4600 }, (_, i) => 'Schedule A · Record ' + (i + 1) + ' · Materials received under the agreement.').join('\n');
const source = appendix + '\n\n' + introduction + '\n\n' + appendix;
const points = Array.from(source);
const start = Array.from(source.slice(0, source.indexOf(evidence))).length;
const second = 'A responsible officer shall certify completion to the disclosing party in writing.';
const docs = [
  { doc_id: 'fixture/mutual.txt', title: 'Mutual Confidentiality Agreement', source: 'Fixture', license: 'Test fixture', length: points.length },
  { doc_id: 'fixture/services.txt', title: 'Professional Services Agreement', source: 'Fixture', license: 'Test fixture', length: 1 },
];
const s1 = { sid: 'S302', start, end: start + Array.from(evidence).length };
const s2 = { sid: 'S303', start: s1.end + 1, end: s1.end + 1 + second.length };
const resultStart = start - Array.from('The following procedure applies to records marked “confidential” and to copies retained in the project archive 📁.\n').length;
const search = { route: { doc_id: docs[0].doc_id, title: docs[0].title, score: 1 }, results: [{
  doc_id: docs[0].doc_id, title: docs[0].title, source: docs[0].source, chunk_id: 'C80',
  start: resultStart, end: s2.end, text: points.slice(resultStart, s2.end).join(''), score: 1,
  sentences: [{ ...s1, hit: true }, { ...s2, hit: false }],
}], seconds: .02 };
const root = fileURLToPath(new URL('../out/', import.meta.url));
const types = { '.html':'text/html', '.css':'text/css', '.js':'application/javascript', '.json':'application/json', '.txt':'text/plain', '.woff2':'font/woff2' };
export function mock() {
  const windows = [];
  const state = { release: null, answerMode: null };
  const server = createServer(async (req, res) => {
    function json(value) { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(value)); }
    try {
      const url = new URL(req.url, 'http://localhost');
      const q = url.searchParams;
      if (url.pathname === '/api/health') return json({ search_ready: true, model_ready: true, corpus: 'Verification corpus', documents: 2, sentences: 9250 });
      if (url.pathname === '/api/docs') return json({ documents: docs.filter(d => d.title.toLowerCase().includes((q.get('q') || '').toLowerCase())) });
      if (url.pathname === '/api/doc') {
        assert.equal(q.get('doc_id'), docs[0].doc_id);
        const left = Number(q.get('start')), right = Number(q.get('end'));
        assert.ok(right > left && right - left <= 20000);
        windows.push([left, right]);
        return json({ ...docs[0], offset:left, text:points.slice(left, right).join(''), sentences:[s1,s2].filter(s=>s.end>left && s.start<right) });
      }
      if (url.pathname === '/api/search' || url.pathname === '/api/answer') {
        let body = '';
        for await (const chunk of req) body += chunk;
        const args = JSON.parse(body);
        assert.equal(req.method, 'POST');
        assert.ok(args.query.length);
        if (url.pathname === '/api/search') { assert.equal(args.k,10); return json(search); }
        state.answerMode = args.mode;
        const event = value => 'data: ' + JSON.stringify(value) + '\r\n\r\n';
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(event({ type:'step', tool:'search', arguments:{query:args.query}, summary:'Retrieved one passage.' }));
        await new Promise(resolve => { state.release = resolve; });
        const answer = event({ type:'answer', claims:[
          { text:'Written notice starts a thirty-day period for return or destruction.', sids:[s1.sid], supported:true, score:.98 },
          { text:'The notice must be delivered by registered post.', sids:[s2.sid], supported:false, score:.12 }],
          citations:{ [s1.sid]:{ ...docs[0], start:s1.start, end:s1.end, text:evidence }, [s2.sid]:{ ...docs[0], start:s2.start, end:s2.end, text:second } } });
        res.write(answer.slice(0,-1));
        setTimeout(() => res.end(answer.slice(-1) + event({ type:'done', seconds:.42, model_calls:2, prompt_tokens:99, output_tokens:31 })),40);
        return;
      }
      const path = resolve(root, '.' + (url.pathname === '/' ? '/index.html' : url.pathname));
      if (!path.startsWith(resolve(root) + sep)) throw Error('Invalid static path.');
      const data = await readFile(path);
      res.writeHead(200, { 'Content-Type': types[extname(path)] || 'application/octet-stream' });
      res.end(data);
    } catch (e) { res.writeHead(404); res.end(e.message); }
  });
  return { server, windows, state };
}
