// Esporta l'animazione in MP4 fotogramma per fotogramma.
//
//   node capture.mjs [--out taenia_solium.mp4] [--fps 30] [--seconds 30]
//                    [--width 1920] [--height 1080] [--crf 16]
//                    [--from 0] [--to 30] [--nohud]
//                    [--mb 6.8:12.2:4] [--shutter 0.5] [--nomb]
//
// Sfocatura di movimento: nei fotogrammi dentro la finestra (per default quella
// indicata dalla pagina, cioè lo zoom veloce) si rendono N sotto-fotogrammi
// distribuiti su `shutter` frazioni di fotogramma e se ne fa la media con ffmpeg.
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

// finestra della sfocatura di movimento
let mb = await page.evaluate(() => window.__motionBlur || null);
if (typeof args.mb === 'string') {
  const [from, to, samples] = args.mb.split(':').map(Number);
  mb = { from, to, samples, shutter: 0.5 };
}
if (args.nomb) mb = null;
const SHUTTER = +(args.shutter || (mb && mb.shutter) || 0.5);
const samplesAt = (t) => (mb && t >= mb.from && t <= mb.to ? Math.max(1, mb.samples | 0) : 1);
if (mb) console.log(`sfocatura di movimento: ${mb.samples} campioni fra ${mb.from} e ${mb.to} s, otturatore ${SHUTTER}`);

async function grab(t) {
  await page.evaluate((tt) => window.__render(tt), t);
  return page.screenshot({ type: 'png' });
}

// media di più PNG (stessa dimensione) -> un PNG
function mixPngs(pngs) {
  return new Promise((res, rej) => {
    const n = pngs.length;
    const p = spawn('ffmpeg', ['-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'png', '-i', '-',
      '-vf', `tmix=frames=${n},select=eq(n\\,${n - 1})`, '-frames:v', '1',
      '-f', 'image2pipe', '-c:v', 'png', '-'], { stdio: ['pipe', 'pipe', 'inherit'] });
    const chunks = [];
    p.stdout.on('data', (c) => chunks.push(c));
    p.on('close', (c) => (c === 0 && chunks.length ? res(Buffer.concat(chunks)) : rej(new Error('ffmpeg (media) ' + c))));
    for (const b of pngs) p.stdin.write(b);
    p.stdin.end();
  });
}

const start = Date.now();
let renders = 0;
for (let f = first; f < last; f++) {
  const t = f / FPS;
  const n = samplesAt(t);
  let png;
  if (n === 1) { png = await grab(t); renders++; }
  else {
    const subs = [];
    for (let k = 0; k < n; k++) subs.push(await grab(t + ((k + 0.5) / n - 0.5) * SHUTTER / FPS));
    renders += n;
    png = await mixPngs(subs);
  }
  if (!ff.stdin.write(png)) await new Promise((r) => ff.stdin.once('drain', r));
  if ((f - first) % 30 === 0) {
    const done = f - first + 1, el = (Date.now() - start) / 1000;
    console.log(`  ${done}/${last - first}  ${(el / done).toFixed(2)} s/fotogramma  (${renders} rendering)`);
  }
}
ff.stdin.end();
await ffDone;
await browser.close();
console.log(`fatto in ${((Date.now() - start) / 60000).toFixed(1)} min`);
