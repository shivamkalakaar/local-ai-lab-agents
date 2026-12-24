import * as monaco from 'monaco-editor/esm/vs/editor/editor.api.js';
import 'monaco-editor/esm/vs/editor/editor.all.js';
import 'monaco-editor/esm/vs/basic-languages/monaco.contribution.js';

self.MonacoEnvironment = { getWorker: () => new Worker('/editor/worker.js', { type: 'module' }) };
// Colors follow the site palette (docs/lab-nav.css): warm neutrals with a muted green accent.
monaco.editor.defineTheme('local-coder', {
  base: 'vs-dark', inherit: true, rules: [],
  colors: {
    'editor.background': '#1a1c19', 'editorGutter.background': '#1a1c19', 'editorLineNumber.foreground': '#6f716a',
    'editor.lineHighlightBackground': '#1f2620',
    'diffEditor.insertedLineBackground': '#2a3a2e88', 'diffEditor.removedLineBackground': '#4a2a2466',
  },
});
monaco.editor.defineTheme('local-coder-light', {
  base: 'vs', inherit: true, rules: [],
  colors: {
    'editor.background': '#ffffff', 'editorGutter.background': '#ffffff', 'editorLineNumber.foreground': '#9a9b94',
    'editor.lineHighlightBackground': '#eef1ea',
    'diffEditor.insertedLineBackground': '#d4e2d499', 'diffEditor.removedLineBackground': '#f3ddd666',
  },
});
export { monaco };
