// Uso: node render_video.js [secondi=60] [fps=30] [out=nurse_cell.mp4]  |  node render_video.js preview 0,15,30
const { chromium } = require('playwright');
const http = require('http'), fs = require('fs'), path = require('path'), { spawn } = require('child_process');
const root = __dirname;
const srv = http.createServer((q, r) => {
  const f = path.join(root, decodeURIComponent(q.url.split('?')[0]).replace(/^\/$/, '/index.html'));
  fs.readFile(f, (e, d) => { if (e) { r.writeHead(404); return r.end(); }
    r.writeHead(200, { 'Content-Type': f.endsWith('.js') ? 'text/javascript' : 'text/html' }); r.end(d); });
}).listen(0);
(async () => {
  const port = srv.address().port;
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const pg = await b.newPage({ viewport: { width: +(process.env.W || 1920), height: +(process.env.H || 1080) } });
  pg.on('console', m => console.log('page:', m.text())); pg.on('pageerror', e => console.log('ERR', e.message));
  await pg.goto(`http://localhost:${port}/${process.env.PAGE || 'index.html'}?capture&t=0&w=${process.env.W || 1920}&h=${process.env.H || 1080}`); await pg.waitForFunction('window.READY');
  const shot = async t => { await pg.evaluate(t => renderAt(t), t); return pg.screenshot({ type: 'png' }); };
  if (process.argv[2] === 'preview') {
    for (const t of process.argv[3].split(',').map(Number)) fs.writeFileSync(`preview_${t}.png`, await shot(t));
  } else {
    const secs = +(process.argv[2] || 60), fps = +(process.argv[3] || 30), out = process.argv[4] || 'nurse_cell.mp4';
    const ff = spawn('ffmpeg', ['-y', '-f', 'image2pipe', '-framerate', String(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'slow', out], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let i = 0; i < secs * fps; i++) { ff.stdin.write(await shot(i / fps)); if (i % 60 === 0) console.log('frame', i); }
    ff.stdin.end(); await new Promise(r => ff.on('close', r));
  }
  await b.close(); srv.close();
})();
