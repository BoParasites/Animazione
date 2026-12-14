#!/usr/bin/env node
// Esporta l'animazione (index.html) in MP4 1920x1080, fotogramma per fotogramma,
// con Chromium headless (WebGL2 via SwiftShader) e ffmpeg.
//
//   node render_video.mjs                         -> trypanosoma_sem.mp4 (20 s, 60 fps)
//   node render_video.mjs --preview 0,150,420     -> PNG di prova in ./anteprime
//   node render_video.mjs --out altro.mp4 --params "slow=10&rot=180&bar=0"
import { createRequire } from 'module';
import { spawn } from 'child_process';
import { mkdirSync, writeFileSync } from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const out = path.resolve(here, opt('out', 'trypanosoma_sem.mp4'));
const preview = opt('preview', null);
const params = opt('params', '');
const W = 1920, H = 1080;

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
page.on('console', m => console.log('[pagina]', m.text()));
page.on('pageerror', e => { console.error('[errore pagina]', e); process.exit(1); });
const url = 'file://' + path.join(here, 'index.html') + '?capture=1' + (params ? '&' + params : '');
await page.goto(url);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 120000 });
const info = await page.evaluate(() => window.__info);
console.log('info', JSON.stringify(info));

const grab = async i => { await page.evaluate(i => window.__renderFrame(i), i); return page.screenshot({ type: 'png' }); };

if (preview) {
  const dir = path.resolve(here, opt('outdir', 'anteprime'));
  mkdirSync(dir, { recursive: true });
  for (const f of preview.split(',').map(Number)) {
    const t0 = Date.now(); const png = await grab(f);
    writeFileSync(path.join(dir, `f${String(f).padStart(4, '0')}.png`), png);
    console.log(`fotogramma ${f}: ${Date.now() - t0} ms`);
  }
} else {
  const n = info.frames;
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(info.fps), '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out],
    { stdio: ['pipe', 'inherit', 'inherit'] });
  const t0 = Date.now();
  for (let i = 0; i < n; i++) {
    const png = await grab(i);
    if (!ff.stdin.write(png)) await new Promise(r => ff.stdin.once('drain', r));
    if (i % 30 === 0) console.log(`${i}/${n}  ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
  ff.stdin.end();
  await new Promise(r => ff.on('close', r));
  console.log('scritto', out);
}
await browser.close();
