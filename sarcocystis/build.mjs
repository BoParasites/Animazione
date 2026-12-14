// Crea un unico file HTML autonomo (three.js incluso), apribile anche da disco.
import { build } from 'esbuild';
import { readFileSync, writeFileSync } from 'node:fs';

const res = await build({
  entryPoints: ['src/main.js'], bundle: true, format: 'iife', minify: true,
  write: false, target: 'es2020', legalComments: 'none',
});
const js = res.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
const html = readFileSync('src/template.html', 'utf8').replace('<script>/*BUNDLE*/</script>', () => `<script>${js}</script>`);
writeFileSync('sarcocystis.html', html);
console.log(`sarcocystis.html: ${(html.length / 1024).toFixed(0)} KB`);
