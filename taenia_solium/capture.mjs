// Esporta l'animazione in MP4 fotogramma per fotogramma.
//
//   node capture.mjs [--out taenia_solium.mp4] [--fps 30] [--seconds 30]
//                    [--width 1920] [--height 1080] [--crf 16]
//                    [--from 0] [--to 30] [--nohud]
//
// Richiede Playwright con Chromium (npm i -D playwright && npx playwright install chromium)
// e ffmpeg nel PATH. Il WebGL gira anche in software (SwiftShader), solo più lento.

import { createRequire } from 'module';
import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright')); } catch {
  console.error('Playwright non trovato: npm i -D playwright && npx playwright install chromium');
  process.exit(1);
}

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : true]);
  return acc;
}, []));
const here = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(args.out || path.join(here, 'taenia_solium.mp4'));
const FPS = +(args.fps || 30);
const W = +(args.width || 1920), H = +(args.height || 1080);
const CRF = String(args.crf || 16);

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width: W, height: H } });
page.on('pageerror', (e) => console.error('[pagina]', e.message));
const url = 'file://' + path.join(here, 'index.html') + `?capture&w=${W}&h=${H}` + (args.nohud ? '&nohud' : '');
await page.goto(url);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 300000 });
const DURATION = +(args.seconds || await page.evaluate(() => window.__duration));
const t0 = +(args.from || 0), t1 = Math.min(DURATION, +(args.to || DURATION));
const first = Math.round(t0 * FPS), last = Math.round(t1 * FPS);   // [first, last)
console.log(`fotogrammi ${first}..${last - 1} a ${FPS} fps, ${W}x${H} -> ${OUT}`);

const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-',
  '-c:v', 'libx264', '-preset', 'slow', '-crf', CRF, '-pix_fmt', 'yuv420p', '-tune', 'film',
  '-movflags', '+faststart', OUT], { stdio: ['pipe', 'inherit', 'inherit'] });
const ffDone = new Promise((res, rej) => ff.on('close', (c) => (c === 0 ? res() : rej(new Error('ffmpeg ' + c)))));

const start = Date.now();
for (let f = first; f < last; f++) {
  await page.evaluate((t) => window.__render(t), f / FPS);
  const png = await page.screenshot({ type: 'png' });
  if (!ff.stdin.write(png)) await new Promise((r) => ff.stdin.once('drain', r));
  if ((f - first) % 30 === 0) {
    const done = f - first + 1, el = (Date.now() - start) / 1000;
    console.log(`  ${done}/${last - first}  ${(el / done).toFixed(2)} s/fotogramma`);
  }
}
ff.stdin.end();
await ffDone;
await browser.close();
console.log(`fatto in ${((Date.now() - start) / 60000).toFixed(1)} min`);
