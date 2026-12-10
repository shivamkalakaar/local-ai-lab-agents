import { build } from 'esbuild';
import { copyFile, rm } from 'node:fs/promises';

const outdir = 'public/editor';
await rm(outdir, { recursive: true, force: true });
await build({
  entryPoints: {
    studio: 'editor/editor.js',
    worker: 'monaco-editor/esm/vs/editor/editor.worker.js',
  },
  bundle: true, splitting: true, format: 'esm', target: 'es2020',
  outdir, minify: true, legalComments: 'linked',
  loader: { '.ttf': 'file' }, chunkNames: 'modules/[name]-[hash]',
});

for (const name of ["LICENSE", "ThirdPartyNotices.txt"]) {
  await copyFile("node_modules/monaco-editor/" + name, outdir + "/" + name);
}
