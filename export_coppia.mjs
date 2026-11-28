#!/usr/bin/env node
// Esporta la geometria di schistosoma_coppia.html fotogramma per fotogramma, per il render con
// Blender Cycles (render_cycles.py). Scrive static.json, le texture PNG e un file .bin per fotogramma.
//
//   npm i three@0.160.0
//   node export_coppia.mjs --outdir frames --seconds 20 --fps 30 [--t0 0]
import { chromium } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => {
  if (v.startsWith('--')) a.push([v.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : true]);
  return a;
}, []));
const FPS = +(args.fps || 30), SECONDS = +(args.seconds || 20), T0 = +(args.t0 || 0);
const outdir = args.outdir || 'frames';
const threeDir = args.three || process.env.THREE_DIR || path.join(process.cwd(), 'node_modules', 'three');
fs.mkdirSync(outdir, { recursive: true });

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
page.on('pageerror', e => console.error('[page]', e.message));
await page.route('https://cdn.jsdelivr.net/npm/three@0.160.0/**', r => r.fulfill({
  path: path.join(threeDir, new URL(r.request().url()).pathname.replace('/npm/three@0.160.0/', '')),
  contentType: 'application/javascript' }));
const extra = args.query ? '&' + args.query : '';
await page.goto(pathToFileURL(path.join(here, 'schistosoma_coppia.html')).href + `?capture&export&w=1920&h=1080${extra}`);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 120000 });

const st = await page.evaluate(() => window.__exportStatic());
for (const k of ['texMaleBump', 'texMaleCol', 'texFem']) {
  fs.writeFileSync(path.join(outdir, k + '.png'), Buffer.from(st[k].split(',')[1], 'base64'));
  delete st[k];
}
fs.writeFileSync(path.join(outdir, 'static.json'), JSON.stringify(st));

const frames = args.frames ? String(args.frames).split(',').map(Number) : Array.from({ length: Math.round(SECONDS * FPS) }, (_, i) => i);
for (const i of frames) {
  const f = await page.evaluate((t) => window.__exportFrame(t), T0 + i / FPS);
  const male = Buffer.from(f.male, 'base64'), fem = Buffer.from(f.fem, 'base64');
  const head = Buffer.from(new Float32Array([...f.ventral, ...f.camPos, ...f.camQuat, f.fov, f.aspect, f.rigY]).buffer);
  fs.writeFileSync(path.join(outdir, `f${String(i).padStart(4, '0')}.bin`), Buffer.concat([head, male, fem]));
}
console.log('esportati', frames.length, 'fotogrammi in', outdir);
await browser.close();
