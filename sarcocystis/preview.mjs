// Anteprime: node preview.mjs outdir t1 t2 ...  (opz. W=960 H=540)
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
const [outdir, ...ts] = process.argv.slice(2);
const w = +(process.env.W || 1920), h = +(process.env.H || 1080);
mkdirSync(outdir, { recursive: true });
const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
page.on('console', (m) => console.log('[console]', m.type(), m.text().slice(0, 400)));
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
const t0 = Date.now();
await page.goto('file://' + resolve('sarcocystis.html') + `?capture&w=${w}&h=${h}${process.env.Q || ''}`);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 600000 });
console.log('ready in', (Date.now() - t0) / 1000, 's');
for (const t of ts) {
  const a = Date.now();
  await page.evaluate((t) => window.__renderAt(+t, 0), t);
  const b = Date.now();
  await page.screenshot({ path: `${outdir}/t${String(t).padStart(5, '0')}.png` });
  console.log(`t=${t} render ${(b - a) / 1000}s shot ${(Date.now() - b) / 1000}s`);
}
await browser.close();
