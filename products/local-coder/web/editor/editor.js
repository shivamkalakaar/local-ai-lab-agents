import * as monaco from 'monaco-editor/esm/vs/editor/editor.api.js';
import 'monaco-editor/esm/vs/editor/editor.all.js';
import 'monaco-editor/esm/vs/basic-languages/monaco.contribution.js';

self.MonacoEnvironment = { getWorker: () => new Worker('/editor/worker.js', { type: 'module' }) };
monaco.editor.defineTheme('local-coder', {
  base: 'vs-dark', inherit: true, rules: [],
  colors: {
    'editor.background': '#10161c', 'editorLineNumber.foreground': '#687781',
    'editor.lineHighlightBackground': '#141d24', 'editorGutter.background': '#10161c',
    'diffEditor.insertedLineBackground': '#17493655', 'diffEditor.removedLineBackground': '#69313a44',
  },
});
export { monaco };
