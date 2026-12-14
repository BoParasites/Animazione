// Render del video: node render.mjs [--workers 2] [--fps 30] [--out sarcocystis_bradizoite.mp4]
// I frame vanno in frames/ (riprende da dove si era fermato), poi ffmpeg li codifica in H.264.
import { createRequire } from 'node:module';
import { mkdirSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
const { chromium } = createRequire(import.meta.url)('playwright');

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const FPS = +arg('fps', 30), WORKERS = +arg('workers', 2), OUT = arg('out', 'sarcocystis_bradizoite.mp4');
const W = +arg('w', 1920), H = +arg('h', 1080);
const DIR = resolve(arg('frames', 'frames'));
mkdirSync(DIR, { recursive: true });
const DURATION = 57.0;
const N = Math.round(DURATION * FPS);
const name = (i) => `${DIR}/f${String(i).padStart(5, '0')}.png`;

async function worker(k) {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log(`[w${k}] pageerror`, e.message));
  await page.goto('file://' + resolve('sarcocystis.html') + `?capture&w=${W}&h=${H}`);
  await page.waitForFunction(() => window.__ready === true, null, { timeout: 600000 });
  const todo = [];
  for (let i = k; i < N; i += WORKERS) todo.push(i); // frame alternati: carico bilanciato
  const t0 = Date.now(); let done = 0;
  for (const i of todo) {
    if (existsSync(name(i))) continue;
    await page.evaluate(([t, f]) => window.__renderAt(t, f), [i / FPS, i]);
    await page.screenshot({ path: name(i) });
    done++;
    if (done % 50 === 0) console.log(`[w${k}] frame ${i}  ${((Date.now() - t0) / done / 1000).toFixed(2)} s/frame`);
  }
  await browser.close();
}

await Promise.all(Array.from({ length: WORKERS }, (_, k) => worker(k)));
const r = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', `${DIR}/f%05d.png`,
  '-c:v', 'libx264', '-preset', 'slow', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', OUT], { stdio: 'inherit' });
console.log(r.status === 0 ? `scritto ${OUT}` : 'ffmpeg non riuscito');
