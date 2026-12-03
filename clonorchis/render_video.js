#!/usr/bin/env node
/*
 * Rendering headless della scena (Chromium + WebGL2 software) verso PNG o MP4.
 *
 *   node render_video.js --preview 0,6,12 --outdir anteprime [--internal 720] [--out 1080]
 *   node render_video.js --video clonorchis.mp4 --seconds 20 --fps 30 [--sub 2]
 *   node render_video.js --video parte1.mp4 --from 0 --to 300   (intervallo di fotogrammi)
 *   node render_video.js --video clonorchis.mp4 --jobs 4           (processi paralleli, poi concatena)
 *   node render_video.js --page orbita.html --video orbita.mp4 --out 1920x1080 --internal 1280x720
 *
 * Il WebGL software di Chromium usa un solo core per processo: con --jobs N
 * i fotogrammi vengono divisi tra N browser e i pezzi uniti senza ricodifica.
 *
 * Richiede playwright (PLAYWRIGHT_PATH per un percorso non standard) e ffmpeg.
 */
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

let pw;
try { pw = require(process.env.PLAYWRIGHT_PATH || 'playwright'); }
catch (e) { pw = require('/opt/node-tools/node_modules/playwright'); }

const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const k = process.argv[i];
  if (k.startsWith('--')) {
    const v = process.argv[i + 1];
    if (v === undefined || v.startsWith('--')) args[k.slice(2)] = true; else { args[k.slice(2)] = v; i++; }
  }
}
const PAGE = args.page || 'index.html';
const ORB = PAGE !== 'index.html';
const OUT_S = String(args.out || (ORB ? '1920x1080' : '1080'));
const IN_S = String(args.internal || (ORB ? '1280x720' : '720'));
const [OUTW, OUTH] = OUT_S.includes('x') ? OUT_S.split('x').map(Number) : [+OUT_S, +OUT_S];
const FPS = +(args.fps || 30), SECONDS = +(args.seconds || 20);
const SUB = +(args.sub || 1), SHUTTER = +(args.shutter || (ORB ? 1 / 60 : 1 / 50));

function ffmpegPng(file) {
  return spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${OUTW}x${OUTH}`,
    '-i', '-', '-vf', 'vflip', '-frames:v', '1', file], { stdio: ['pipe', 'inherit', 'inherit'] });
}

async function parallel() {
  const N = +args.jobs, total = Math.round(FPS * SECONDS);
  const tmp = args.video + '.parti';
  fs.mkdirSync(tmp, { recursive: true });
  const parts = [];
  const pass = process.argv.slice(2).filter((a, i, arr) => {
    const prev = arr[i - 1];
    return !['--jobs', '--video', '--from', '--to'].includes(a) && !['--jobs', '--video', '--from', '--to'].includes(prev);
  });
  await Promise.all(Array.from({ length: N }, (_, j) => {
    const from = Math.floor(total * j / N), to = Math.floor(total * (j + 1) / N);
    const file = path.join(tmp, `parte_${j}.mp4`);
    parts.push(file);
    return new Promise((res, rej) => {
      const ch = spawn(process.execPath, [__filename, ...pass, '--video', file, '--from', String(from), '--to', String(to)],
        { stdio: ['ignore', 'pipe', 'inherit'] });
      ch.stdout.on('data', (d) => process.stdout.write(`[${j}] ` + d));
      ch.on('close', (c) => (c === 0 ? res() : rej(new Error('job ' + j + ' uscito con ' + c))));
    });
  }));
  const list = path.join(tmp, 'lista.txt');
  fs.writeFileSync(list, parts.map((p) => `file '${path.resolve(p)}'`).join('\n'));
  await new Promise((res, rej) => {
    const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', list, '-c', 'copy',
      '-movflags', '+faststart', args.video], { stdio: 'inherit' });
    ff.on('close', (c) => (c === 0 ? res() : rej(new Error('concat fallito'))));
  });
  fs.rmSync(tmp, { recursive: true, force: true });
  console.log('scritto', args.video);
}

(async () => {
  if (args.jobs && args.video && !args.from && !args.to) return parallel();
  const browser = await pw.chromium.launch({ args: ['--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage();
  page.on('console', (m) => { if (m.type() === 'error') console.error('[pagina]', m.text()); });
  page.on('pageerror', (e) => console.error('[pagina]', e.message));
  let url = 'file://' + path.join(__dirname, PAGE) + `?auto&internal=${IN_S}&out=${OUT_S}`;
  if (args.debugcam) url += '&debugcam=' + encodeURIComponent(args.debugcam);
  if (args.expo) url += '&expo=' + args.expo;
  if (args.aper) url += '&aper=' + args.aper;
  if (args.cam) url += '&cam=' + args.cam;
  if (args.lato) url += '&lato=' + args.lato;
  if (args.avanza) url += '&avanza=1';
  await page.goto(url);
  await page.waitForFunction(() => window.ready === true, null, { timeout: 120000 });

  async function frame(t) {
    await page.evaluate(([t, s, sh]) => window.renderFrame(t, s, sh), [t, SUB, SHUTTER]);
    const b64 = await page.evaluate(() => window.frameB64());
    return Buffer.from(b64, 'base64');
  }

  if (args.preview) {
    const outdir = args.outdir || 'anteprime';
    fs.mkdirSync(outdir, { recursive: true });
    for (const ts of String(args.preview).split(',')) {
      const t = +ts, t0 = Date.now();
      const buf = await frame(t);
      const ff = ffmpegPng(path.join(outdir, `f_${t.toFixed(2).padStart(6, '0')}.png`));
      ff.stdin.end(buf);
      await new Promise((r) => ff.on('close', r));
      console.log(`t=${t}s  ${(Date.now() - t0) / 1000}s`);
    }
  }

  if (args.video) {
    const total = Math.round(FPS * SECONDS);
    const from = +(args.from || 0), to = Math.min(+(args.to || total), total);
    const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${OUTW}x${OUTH}`,
      '-r', String(FPS), '-i', '-', '-vf', 'vflip', '-c:v', 'libx264', '-preset', 'slow', '-crf', String(args.crf || 17),
      '-pix_fmt', 'yuv420p', '-movflags', '+faststart', args.video], { stdio: ['pipe', 'inherit', 'inherit'] });
    const tStart = Date.now();
    for (let f = from; f < to; f++) {
      const buf = await frame(f / FPS);
      if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
      if ((f - from) % 10 === 0) {
        const el = (Date.now() - tStart) / 1000, done = f - from + 1;
        console.log(`fotogramma ${f + 1}/${to}  ${(el / done).toFixed(2)} s/fot  restano ~${((to - f - 1) * el / done / 60).toFixed(1)} min`);
      }
    }
    ff.stdin.end();
    await new Promise((r) => ff.on('close', r));
    console.log('scritto', args.video);
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
