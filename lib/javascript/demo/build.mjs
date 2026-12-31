// Writes the demo as one HTML file that works without a server or a network: dist/demo.html.
// app/wasm/build.jl has to have compiled the module.
import { readFileSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');
// The modules become one script; their top-level names must differ.
const join = (...paths) =>
  paths.map((path) => read(path).replace(/^(import|export \*) [^;]*;$/gm, '').replace(/^export /gm, '')).join('\n')
    .replaceAll('</script', '<\\/script');
const escape = (text) => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;');

const parts = {
  '/*STYLE*/': read('style.css'),
  '/*SCRIPT*/': join('../src/messages.js', '../src/index.js', 'simulation.js', 'demo.js'),
  // A classic script: Chrome starts no module worker in a page opened from a file.
  '<!--WORKER-->': join('../dist/whisk.mjs', '../src/worker.js').replaceAll('import.meta.url', 'self.location.href'),
  '<!--WASM-->': gzipSync(readFileSync(new URL('../dist/ristretto.wasm', import.meta.url)), { level: 9 }).toString('base64'),
  '<!--LICENSES-->': escape(
    ['LICENSE-PACKAGES.txt', 'LICENSE-Whisk', 'THIRD_PARTY.md', 'LICENSE-LIBRARIES.txt']
      .map((name) => read(`../dist/${name}`)).join('\n\n')),
};
let page = read('index.html');
for (const [place, content] of Object.entries(parts)) page = page.replace(place, () => content);
writeFileSync(new URL('../dist/demo.html', import.meta.url), page);
