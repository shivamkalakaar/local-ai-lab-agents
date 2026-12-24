import { useEffect, useRef, useState } from 'react';

const languages = {py:'python',js:'javascript',mjs:'javascript',jsx:'javascript',ts:'typescript',tsx:'typescript',
 md:'markdown',json:'json',css:'css',html:'html',rs:'rust',go:'go',java:'java',cpp:'cpp',h:'cpp',sh:'shell',
 yml:'yaml',yaml:'yaml',toml:'ini',sql:'sql',rb:'ruby'};
let library;
// Monaco (script and stylesheet) loads only when the workspace panel first shows a file.
function loadEditor() {
  if (!document.querySelector('link[data-monaco]')) {
    document.head.append(Object.assign(document.createElement('link'), { rel: 'stylesheet', href: '/editor/studio.css' }));
    document.head.lastChild.dataset.monaco = '';
  }
  library ??= import(/* webpackIgnore: true */ '/editor/studio.js').catch(e => { library = null; throw e; });
  return library;
}
export default function Editor({ path, text, original, dark }) {
  const host = useRef(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true, instance;
    const models = [];
    setError('');
    loadEditor().then(({ monaco }) => {
      if (!active) return;
      const language = languages[path.split('.').pop()] || 'plaintext';
      const model = value => { const m = monaco.editor.createModel(value, language); models.push(m); return m; };
      const options = {theme:dark?'local-coder':'local-coder-light',readOnly:true,domReadOnly:true,automaticLayout:true,minimap:{enabled:false},
        scrollBeyondLastLine:false,fontFamily:'"JetBrains Mono", ui-monospace, Menlo, monospace',fontSize:13,lineHeight:21,
        padding:{top:12},lineNumbersMinChars:3,glyphMargin:false,folding:false,renderLineHighlight:'none',
        overviewRulerBorder:false,scrollbar:{verticalScrollbarSize:7,horizontalScrollbarSize:7},stickyScroll:{enabled:false},wordWrap:'on'};
      if (original !== undefined) {
        instance = monaco.editor.createDiffEditor(host.current, {...options,originalEditable:false,renderSideBySide:false,renderOverviewRuler:false,diffWordWrap:'on'});
        instance.setModel({original:model(original),modified:model(text)});
      } else instance = monaco.editor.create(host.current, {...options,model:model(text)});
    }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; instance?.dispose(); models.forEach(m => m.dispose()); };
  }, [path, original, text, dark]);
  return <div className="editorCanvas">{error && <p role="alert">{error}</p>}<div className="monacoHost" ref={host} /></div>;
}
