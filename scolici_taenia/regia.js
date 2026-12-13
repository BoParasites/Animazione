#!/usr/bin/env node
/*
 * Regia per la versione Blender: apre index.html?regia e ne esporta
 *   --dati file.json     camera e posa degli scolici per ogni fotogramma (per blender/anima.py)
 *   --testi cartella     i testi di ogni fotogramma su fondo trasparente (PNG)
 *   --labels 0           testi spenti (per la versione senza testi basta non sovrapporli)
 * Opzioni: --fps 30
 */
const http = require('http');
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith('--') ? arr[i + 1] : '1']);
  return acc;
}, []));
const ROOT = __dirname;
const FPS = parseFloat(args.fps || '30');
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
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  page.on('pageerror', e => console.error('[pagina] errore:', e.message));
  await page.goto(`http://127.0.0.1:${srv.address().port}/index.html?capture&regia&labels=${args.labels === '0' ? 0 : 1}`);
  await page.waitForFunction(() => window.sceneReady, null, { timeout: 180000 });
  const { duration } = await page.evaluate(() => window.sceneReady);
  const n = Math.round(duration * FPS);

  if (args.dati) {
    const frames = [];
    for (let i = 0; i < n; i++) frames.push(await page.evaluate(t => window.frameData(t), i / FPS));
    fs.writeFileSync(args.dati, JSON.stringify({ fps: FPS, frames }));
    console.log(`${n} fotogrammi -> ${args.dati}`);
  }
  if (args.testi) {
    fs.mkdirSync(args.testi, { recursive: true });
    for (let i = 0; i < n; i++) {
      const url = await page.evaluate(t => window.overlayAt(t), i / FPS);
      fs.writeFileSync(path.join(args.testi, `t${String(i).padStart(4, '0')}.png`), Buffer.from(url.split(',')[1], 'base64'));
      if (i % 100 === 0) process.stdout.write(`\r${i}/${n}`);
    }
    console.log(`\rtesti: ${n} PNG -> ${args.testi}`);
  }
  await browser.close();
  srv.close();
})();
