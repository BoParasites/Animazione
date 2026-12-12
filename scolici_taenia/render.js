#!/usr/bin/env node
/*
 * Esporta l'animazione in MP4 (1920x1080) catturando index.html fotogramma
 * per fotogramma con Chromium headless (Playwright) e passando i PNG a ffmpeg.
 *
 * Uso:
 *   node render.js --preview 3,11,15,20,23.5,28.5,32,38 --outdir anteprime
 *   node render.js --out scolici_taenia.mp4               (con testi)
 *   node render.js --out scolici_taenia_senza_testi.mp4 --labels 0
 * Opzioni: --fps 30  --from 0  --to 43  --crf 16
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { chromium } = require('playwright');

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : '1']);
  return acc;
}, []));
const ROOT = __dirname;
const FPS = parseFloat(args.fps || '30');
const LABELS = args.labels === '0' ? '0' : '1';
const LOOK = args.look === 'tessuto' ? 'tessuto' : 'sem';

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.woff2': 'font/woff2', '.json': 'application/json' };
function serve() {
  return new Promise(res => {
    const srv = http.createServer((req, rsp) => {
      const p = path.join(ROOT, decodeURIComponent(new URL(req.url, 'http://x').pathname));
      if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { rsp.writeHead(404); rsp.end(); return; }
      rsp.writeHead(200, { 'Content-Type': MIME[path.extname(p)] || 'application/octet-stream' });
      fs.createReadStream(p).pipe(rsp);
    }).listen(0, '127.0.0.1', () => res(srv));
  });
}

(async () => {
  const srv = await serve();
  const port = srv.address().port;
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.error('[pagina]', m.text()); });
  page.on('pageerror', e => console.error('[pagina] errore:', e.message));
  await page.goto(`http://127.0.0.1:${port}/index.html?capture&labels=${LABELS}&look=${LOOK}${args.debug ? '&debug=' + args.debug : ''}`);
  await page.waitForFunction(() => window.sceneReady, null, { timeout: 180000 });
  const info = await page.evaluate(() => window.sceneReady);
  const clip = { x: 0, y: 0, width: 1920, height: 1080 };

  if (args.preview) {
    const outdir = path.resolve(args.outdir || 'anteprime');
    fs.mkdirSync(outdir, { recursive: true });
    for (const ts of args.preview.split(',').map(Number)) {
      await page.evaluate(t => window.renderFrame(t), ts);
      const f = path.join(outdir, `t${ts.toFixed(1).padStart(5, '0')}${LABELS === '0' ? '_nolab' : ''}_${LOOK}.png`);
      await page.screenshot({ path: f, clip });
      console.log(f);
    }
  } else {
    const out = path.resolve(args.out || 'scolici_taenia.mp4');
    const t0 = parseFloat(args.from || '0'), t1 = parseFloat(args.to || String(info.duration));
    const n = Math.round((t1 - t0) * FPS);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-',
      '-c:v', 'libx264', '-preset', 'slow', '-crf', args.crf || '16', '-pix_fmt', 'yuv420p', '-tune', 'film',
      '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
    const started = Date.now();
    for (let i = 0; i < n; i++) {
      await page.evaluate(t => window.renderFrame(t), t0 + i / FPS);
      const buf = await page.screenshot({ type: 'png', clip });
      if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
      if (i % 30 === 0) {
        const el = (Date.now() - started) / 1000;
        console.log(`fotogramma ${i}/${n}  ${el.toFixed(0)} s, restano ~${(el / (i + 1) * (n - i - 1) / 60).toFixed(1)} min`);
      }
    }
    ff.stdin.end();
    await new Promise(r => ff.on('close', r));
    console.log('scritto', out);
  }
  await browser.close();
  srv.close();
})().catch(e => { console.error(e); process.exit(1); });
