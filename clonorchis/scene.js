/*
 * Clonorchis sinensis in un dotto biliare intraepatico, vista colangioscopica.
 *
 * Scena 3D renderizzata in ray marching (WebGL2):
 *   - dotto principale con pieghe circolari che si divide in due rami (carena),
 *     più un piccolo dotto laterale;
 *   - tre trematodi piatti e lanceolati, ognuno descritto da una "spina" di
 *     NS nodi. La cinematica (JS) parte da un percorso a riposo appoggiato
 *     alla parete, poi solleva e fa oscillare la parte anteriore, applica
 *     onde peristaltiche, allungamento, torsione, e risolve lunghezze e
 *     collisioni con la parete. Nello shader il corpo è una sezione
 *     lenticolare spazzata lungo la spina, con ventosa orale e ventrale e
 *     organi interni visti per trasparenza (utero con uova bruno-ambrate,
 *     testicoli ramificati, ciechi intestinali, vitellari);
 *   - luce dalla punta dello strumento (due guide di luce ai lati
 *     dell'obiettivo), caduta 1/d², assorbimento del liquido (soluzione
 *     fisiologica vicino alla punta, bile più a monte), occlusione ambientale,
 *     ombre portate dei vermi;
 *   - obiettivo grandangolare a distorsione a barile, maschera ottagonale,
 *     elaborazione video da endoscopio (nitidezza con alone, rumore).
 *
 * Misure in mm. Dimensioni dei vermi (10-15 x 2,4-3,4 mm) nell'intervallo
 * riportato per l'adulto (10-25 x 3-5 mm); spessore, colori e ritmo dei
 * movimenti sono stimati dal video di riferimento, non misurati.
 */
(function (global) {
  'use strict';

  const NF = 3;    // vermi
  const NS = 16;   // nodi per spina
  const NP = 40;   // particelle sospese

  // ------------------------------------------------------------ vettori
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const len = (a) => Math.hypot(a[0], a[1], a[2]);
  const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const lerp = (a, b, t) => a + (b - a) * t;
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
  function rot(v, k, ang) { // Rodrigues, k unitario
    const c = Math.cos(ang), s = Math.sin(ang), kv = cross(k, v), kd = dot(k, v) * (1 - c);
    return [v[0] * c + kv[0] * s + k[0] * kd, v[1] * c + kv[1] * s + k[1] * kd, v[2] * c + kv[2] * s + k[2] * kd];
  }
  const ortho = (n, t) => norm(sub(n, mul(t, dot(n, t))));

  // rumore 1D liscio e deterministico
  function hash1(n) { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
  function noise1(t, seed) {
    const i = Math.floor(t), f = t - i;
    const a = hash1(i + seed * 57.31), b = hash1(i + 1 + seed * 57.31);
    const u = f * f * f * (f * (f * 6 - 15) + 10);
    return (a + (b - a) * u) * 2 - 1;
  }
  const fbm1 = (t, s) => 0.62 * noise1(t, s) + 0.28 * noise1(t * 2.13 + 5.3, s + 1.7) + 0.1 * noise1(t * 4.37 + 1.1, s + 3.1);

  // ------------------------------------------------------------ geometria del dotto
  const G = {
    mA: [0, 0, -25], mB: [0, 0, 9.6], mR0: 3.45, mR1: 2.75, mZ0: -2.0, mZ1: 9.6,
    lA: [-1.05, 0.35, 7.6], lB: [-4.4, 0.95, 15.6], lC: [-13.5, 2.6, 25.0], lR: 2.0,
    rA: [1.15, -0.25, 7.9], rB: [3.4, -0.75, 16.8], rC: [11.5, -3.2, 27.5], rR: 2.2,
    sA: [-0.7, -1.9, 7.0], sB: [-4.9, -9.6, 17.9], sR: 1.75,     // terzo dotto, a basso angolo
    kM: 0.8, kB: 0.4, kS: 0.45, ringP: 1.45, ringA: 0.09,
  };
  const dirL = norm(sub(G.lB, G.lA)), dirR = norm(sub(G.rB, G.rA)), dirS = norm(sub(G.sB, G.sA));

  function segDist(p, a, b) {
    const pa = sub(p, a), ba = sub(b, a);
    const h = clamp(dot(pa, ba) / dot(ba, ba), 0, 1);
    return len(sub(pa, mul(ba, h)));
  }
  function smin(a, b, k) { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; }
  // distanza con segno dal lume (negativa dentro), uguale allo shader senza micro-rilievo
  function lumen(p) {
    const rm = lerp(G.mR0, G.mR1, smooth(G.mZ0, G.mZ1, p[2]));
    const dM = segDist(p, G.mA, G.mB) - rm;
    const dL = Math.min(segDist(p, G.lA, G.lB), segDist(p, G.lB, G.lC)) - G.lR;
    const dR = Math.min(segDist(p, G.rA, G.rB), segDist(p, G.rB, G.rC)) - G.rR;
    const dS = segDist(p, G.sA, G.sB) - G.sR;
    const dBr = smin(dL, dR, G.kB);
    const wM = clamp(0.5 + (dBr - dM) / 1.6, 0, 1);
    let l = smin(smin(dM, dBr, G.kM), dS, G.kS);
    const ang = Math.atan2(p[1], p[0]);
    const ph = p[2] / G.ringP + 0.18 * Math.sin(ang * 2 + p[2] * 0.4) + 0.1 * Math.sin(ang * 5 - p[2]);
    let rg = 0.5 + 0.5 * Math.cos(6.2831853 * ph); rg = rg * rg * rg;
    const amp = G.ringA * (0.6 + 0.4 * Math.sin(ang * 3 + 1.7 + p[2] * 0.7));
    l += rg * amp * wM;
    return l;
  }
  function lumenGrad(p) {
    const e = 0.02;
    return norm([
      lumen([p[0] + e, p[1], p[2]]) - lumen([p[0] - e, p[1], p[2]]),
      lumen([p[0], p[1] + e, p[2]]) - lumen([p[0], p[1] - e, p[2]]),
      lumen([p[0], p[1], p[2] + e]) - lumen([p[0], p[1], p[2] - e]),
    ]);
  }
  // porta un punto a distanza "clr" dalla parete (dentro il lume)
  function ontoWall(p, clr) {
    for (let i = 0; i < 8; i++) { const l = lumen(p); p = sub(p, mul(lumenGrad(p), l + clr)); }
    return p;
  }

  // ------------------------------------------------------------ percorsi a riposo
  function catmull(pts, perSeg) {
    const out = [];
    const P = [sub(mul(pts[0], 2), pts[1]), ...pts, sub(mul(pts[pts.length - 1], 2), pts[pts.length - 2])];
    for (let i = 1; i < P.length - 2; i++) {
      for (let k = 0; k < perSeg; k++) {
        const t = k / perSeg, t2 = t * t, t3 = t2 * t;
        const p = [0, 1, 2].map((j) => 0.5 * ((2 * P[i][j]) + (-P[i - 1][j] + P[i + 1][j]) * t +
          (2 * P[i - 1][j] - 5 * P[i][j] + 4 * P[i + 1][j] - P[i + 2][j]) * t2 +
          (-P[i - 1][j] + 3 * P[i][j] - 3 * P[i + 1][j] + P[i + 2][j]) * t3));
        out.push(p);
      }
    }
    out.push(pts[pts.length - 1]);
    const cum = [0];
    for (let i = 1; i < out.length; i++) cum.push(cum[i - 1] + len(sub(out[i], out[i - 1])));
    return { pts: out, cum, L: cum[cum.length - 1] };
  }
  function pathAt(path, s) {
    const { pts, cum, L } = path;
    if (s <= 0) { const t = norm(sub(pts[1], pts[0])); return { p: add(pts[0], mul(t, s)), t }; }
    if (s >= L) { const n = pts.length; const t = norm(sub(pts[n - 1], pts[n - 2])); return { p: add(pts[n - 1], mul(t, s - L)), t }; }
    let lo = 0, hi = cum.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cum[m] <= s) lo = m; else hi = m; }
    const f = (s - cum[lo]) / (cum[hi] - cum[lo]);
    return { p: add(pts[lo], mul(sub(pts[hi], pts[lo]), f)), t: norm(sub(pts[hi], pts[lo])) };
  }

  // ------------------------------------------------------------ vermi
  // profilo (u = 0 estremità anteriore, 1 posteriore), come nello shader
  const profW = (u) => { u = clamp(u, 0, 1); return Math.sqrt(Math.pow(Math.pow(u, 0.85) * Math.pow(1 - u + 0.002, 0.45) / 0.432, 2) + 0.028); };

  // punto sulla parete: dal centro "c" verso la direzione "d", a distanza "clr" dalla parete
  function wallAt(c, d, clr) {
    d = norm(d);
    let p = c;
    for (let i = 0; i < 60 && lumen(p) < -clr; i++) p = add(p, mul(d, 0.1));
    return ontoWall(p, clr);
  }
  function flukeDefs() {
    const W = (p, c) => ontoWall(p, c);
    const Lw = (s, d, clr) => wallAt(add(G.lA, mul(dirL, s)), d, clr);
    const Rw = (s, d, clr) => wallAt(add(G.rA, mul(dirR, s)), d, clr);
    const Sw = (s, d, clr) => wallAt(add(G.sA, mul(dirS, s)), d, clr);
    return [
      { // A: grigio-lilla, attivo: esce dal ramo sinistro e scende lungo la parete sinistra
        name: 'A', W: 1.45, T: 0.23, gravid: 0.55, cup: 0.09, cupPost: 0.2, seed: 1.3, freq: 1.0, tint: 0,
        ctrl: [add(G.lB, mul(norm(sub(G.lC, G.lB)), 2.2)), Lw(6.0, [-1, -0.3, 0], 0.7), Lw(3.0, [-1, -0.4, 0], 0.5),
               Lw(0.6, [-1, -0.4, 0], 0.45), wallAt([0, 0, 6.9], [-1, -0.15, 0], 0.4), wallAt([0, 0, 5.9], [-1, -0.45, 0], 0.45)],
        free: 0.62, lift: 0.55, sway: 0.6, roll: 0.45, ext: 0.09,
      },
      { // B: grande, gravido (utero bruno): sporge dal ramo destro e sonda il lume
        name: 'B', W: 1.55, T: 0.26, gravid: 1.0, cup: 0.09, cupPost: 0.22, seed: 4.7, freq: 0.7, tint: 1,
        ctrl: [add(G.rB, mul(norm(sub(G.rC, G.rB)), 2.5)), add(G.rA, mul(dirR, 7.5)), Rw(4.5, [0.5, 1, 0], 0.55), Rw(1.8, [0.5, 1, 0], 0.45),
               wallAt([1.1, 0, 8.7], [0.35, 1, 0], 0.45), wallAt([0.0, 0, 8.3], [-0.25, 1, 0], 0.5)],
        free: 0.6, lift: 0.45, sway: 0.65, roll: 0.35, ext: 0.08,
      },
      { // C: più piccolo e chiaro: esce dal terzo dotto e ricade oltre il bordo verso lo strumento
        name: 'C', W: 1.05, T: 0.2, gravid: 0.3, cup: 0.1, cupPost: 0.24, seed: 8.2, freq: 0.9, tint: 2,
        ctrl: [add(G.sA, mul(dirS, 11.0)), Sw(7.0, [0.3, -1, 0], 0.5), Sw(3.0, [0.3, -1, 0], 0.45),
               wallAt([0, 0, 6.9], [0.0, -1, 0], 0.45), wallAt([0, 0, 6.5], [0.8, -1, 0], 0.5)],
        free: 0.6, lift: 0.45, sway: 0.6, roll: 0.4, ext: 0.1,
      },
    ].map((F) => {
      F.path = catmull(F.ctrl, 24);
      F.L0 = F.path.L;             // il verme copre esattamente il suo percorso a riposo
      return F;
    });
  }
  const FLUKES = flukeDefs();

  // cinematica: nessuno stato tra un fotogramma e l'altro (tutto funzione di t)
  function flukePose(F, t) {
    const s = F.seed, tf = t * F.freq;
    const path = F.path;
    const ext = F.ext * fbm1(tf * 0.2, s + 11);
    const wsc = [], tsc = [], segL = [0];
    for (let i = 0; i < NS; i++) {
      const a = i / (NS - 1);
      // onda peristaltica (contrazione che corre lungo il corpo) + estensione anteriore
      const st = 1 + 0.08 * Math.sin(6.2832 * (1.2 * a + 0.28 * tf + s)) + ext * smooth(0.3, 0.95, a);
      wsc.push(1 / Math.sqrt(st)); tsc.push(1 / Math.pow(st, 0.3));
      if (i > 0) segL.push(F.L0 / (NS - 1) * st);
    }
    // nodi sul percorso a riposo (ancorato all'estremità posteriore)
    const s0 = path.L - F.L0;
    const rp = [], Tr = [], nin = [], latW = [], wW = [];
    let acc = 0;
    for (let i = 0; i < NS; i++) {
      acc += segL[i];
      const r = pathAt(path, s0 + acc);
      const ni = mul(lumenGrad(r.p), -1);                  // verso il centro del lume
      rp.push(r.p); Tr.push(r.t); nin.push(ni);
      latW.push(norm(cross(ni, r.t)));
      wW.push(smooth(-1.1, -0.45, lumen(r.p)));            // quanto ci si può fidare della parete
    }
    // asse della larghezza continuo: si parte dal nodo più vicino alla parete e si
    // trasporta lungo il corpo, riallineandosi alla parete dove questa è vicina
    let seed = 0;
    for (let i = 1; i < NS; i++) if (wW[i] > wW[seed]) seed = i;
    const lat = new Array(NS);
    lat[seed] = latW[seed];
    for (const dir of [1, -1]) {
      for (let i = seed + dir; i >= 0 && i < NS; i += dir) {
        const pt = ortho(lat[i - dir], Tr[i]);
        let lw = latW[i];
        if (dot(lw, pt) < 0) lw = mul(lw, -1);
        lat[i] = norm(add(mul(pt, 1 - wW[i]), mul(lw, wW[i])));
      }
    }
    const pos = [];
    for (let i = 0; i < NS; i++) {
      const ni = nin[i], l = lat[i];
      const r = { p: rp[i] };
      const a = i / (NS - 1);
      const env = smooth(F.free - 0.2, 1.0, a);           // parte anteriore libera
      const env2 = env * env;
      // sollevamento intermittente della testa e oscillazione laterale
      const lift = F.lift * env2 * Math.max(0, 0.35 + fbm1(tf * 0.23, s + 40)) * 1.4
                 + 0.12 * env * Math.sin(6.2832 * (0.9 * a - 0.3 * tf + s));
      const sway = F.sway * env * (fbm1(tf * 0.3, s) + 0.45 * Math.sin(6.2832 * (0.8 * a - 0.24 * tf)))
                 + 0.08 * Math.sin(6.2832 * (0.5 * a + 0.15 * tf + s * 2));
      pos.push(add(r.p, add(mul(ni, lift), mul(l, sway))));
    }
    const hw = (i) => F.W * profW(1 - i / (NS - 1)) * wsc[i];
    const ht = (i) => F.T * tsc[i];
    // vincoli: lunghezze (dal posteriore) e non compenetrazione con la parete
    for (let it = 0; it < 4; it++) {
      for (let i = 1; i < NS; i++) {
        const d = sub(pos[i], pos[i - 1]), l = len(d) || 1;
        pos[i] = add(pos[i - 1], mul(d, segL[i] / l));
      }
      for (let i = 1; i < NS; i++) {
        let p = pos[i];
        const T = norm(sub(pos[Math.min(NS - 1, i + 1)], pos[i - 1]));
        const N = ortho(lat[i], T), Bd = cross(T, N);
        const u = 1 - i / (NS - 1);
        const cup = lerp(F.cup, F.cupPost, smooth(0.3, 0.8, u));
        for (const [sx, clr] of [[0, ht(i) + 0.04], [0.92, 0.06], [-0.92, 0.06]]) {
          const xe = sx * hw(i);
          const q = add(add(p, mul(N, xe)), mul(Bd, cup * xe * xe));
          const l = lumen(q);
          if (l > -clr) p = sub(p, mul(lumenGrad(q), l + clr));
        }
        pos[i] = p;
      }
    }
    // assi: tangente e larghezza; la parte libera si torce attorno al proprio asse
    const Ns = [];
    for (let i = 0; i < NS; i++) {
      const a = i / (NS - 1);
      const T = norm(sub(pos[Math.min(NS - 1, i + 1)], pos[Math.max(0, i - 1)]));
      const env = smooth(F.free - 0.15, 1.0, a);
      const roll = F.roll * env * (0.8 * fbm1(tf * 0.17, s + 7) + 0.25 * Math.sin(6.2832 * (0.6 * a - 0.2 * tf)));
      Ns.push(rot(ortho(lat[i], T), T, roll));
    }
    return { pos, Ns, wsc, tsc, F };
  }

  // separazione semplice tra vermi diversi
  function separate(poses) {
    for (let f = 0; f < poses.length; f++) for (let g = 0; g < poses.length; g++) {
      if (f === g) continue;
      const A = poses[f], B = poses[g];
      for (let i = 2; i < NS; i++) for (let j = 0; j < NS; j++) {
        const d = sub(A.pos[i], B.pos[j]), l = len(d);
        const minD = 0.5 * (A.F.W * A.wsc[i] + B.F.W * B.wsc[j]) + A.F.T + B.F.T;
        if (l < minD && l > 1e-4) A.pos[i] = add(A.pos[i], mul(d, (minD - l) / l * 0.5));
      }
    }
  }

  // ------------------------------------------------------------ camera (punta dello strumento)
  function camera(t) {
    // piccoli avanzamenti e ritiri, deriva lenta, tremolio della mano
    const z = 4.2 + 1.35 * smooth(3.0, 9.0, t) - 1.0 * smooth(12.5, 18.5, t) + 0.3 * fbm1(t * 0.33, 91) + 0.04 * noise1(t * 2.2, 92);
    const x = 0.2 + 0.3 * fbm1(t * 0.21, 93) + 0.03 * noise1(t * 2.3, 94);
    const y = 0.45 + 0.28 * fbm1(t * 0.24, 95) + 0.03 * noise1(t * 2.1, 96);
    const yaw = -0.05 - 0.08 * smooth(3, 9, t) + 0.12 * smooth(10, 16, t) + 0.05 * fbm1(t * 0.3, 97) + 0.006 * noise1(t * 3.1, 98);
    const pitch = -0.06 + 0.05 * fbm1(t * 0.27, 99) + 0.005 * noise1(t * 2.9, 100);
    const roll = 0.1 + 0.15 * fbm1(t * 0.11, 101) + 0.005 * noise1(t * 2.5, 102);
    const f = norm([Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)]);
    let r = norm(cross([0, 1, 0], f));
    let u = cross(f, r);
    r = rot(r, f, roll); u = rot(u, f, roll);
    return { pos: [x, y, z], r, u, f };
  }

  // ------------------------------------------------------------ particelle sospese
  const PART = [];
  (function () {
    let sd = 7;
    const rnd = () => { sd = (sd * 16807) % 2147483647; return sd / 2147483647; };
    for (let i = 0; i < NP; i++) {
      const big = i < 4;
      PART.push({
        r: Math.sqrt(rnd()) * 2.4, a: rnd() * 6.2832, z: rnd() * 12,
        rad: big ? 0.06 + rnd() * 0.06 : 0.01 + rnd() * 0.025,
        v: 0.2 + rnd() * 0.3, ph: rnd() * 100, bright: big ? 0.35 : 0.5 + rnd() * 0.4,
      });
    }
  })();
  function particles(t, cam) {
    const out = [];
    for (const p of PART) {
      // trasportate lentamente dal flusso di irrigazione verso la biforcazione
      const zr = ((p.z + p.v * t) % 12 + 12) % 12;
      const z = cam.pos[2] + 0.4 + zr;
      const a = p.a + 0.15 * noise1(t * 0.2, p.ph);
      const rr = p.r * (z > 8 ? 0.6 : 1);
      const x = rr * Math.cos(a) + 0.12 * noise1(t * 0.4, p.ph + 1);
      const y = rr * Math.sin(a) + 0.12 * noise1(t * 0.4, p.ph + 2);
      const fade = smooth(0, 1.5, zr) * (1 - smooth(9, 12, zr)) * p.bright;
      // raggio e luminosità impacchettati: parte intera = raggio in µm, frazione = luminosità
      out.push([x, y, z, Math.floor(p.rad * 1000) + Math.min(0.999, fade)]);
    }
    return out;
  }

  // ------------------------------------------------------------ shader
  const f3 = (v) => `vec3(${v.map((x) => x.toFixed(4)).join(',')})`;
  const VS = `#version 300 es
in vec2 aPos; void main(){ gl_Position = vec4(aPos,0.,1.); }`;

  const FS_SCENE = `#version 300 es
precision highp float;
precision highp int;
out vec4 outColor;
#define NF ${NF}
#define NS ${NS}
#define NP ${NP}
uniform vec2 uRes;
uniform vec2 uPix;     // spostamento sub-pixel tra i sottofotogrammi (antialiasing)
uniform float uTime;
uniform vec3 uCamPos;
uniform mat3 uCamRot;
uniform float uFov;
uniform vec4 uSp[NF*NS];   // posizione nodo, scala larghezza
uniform vec4 uNw[NF*NS];   // asse della larghezza, scala spessore
uniform vec4 uBnd[NF];     // sfera di ingombro
uniform vec4 uFp[NF];      // semilarghezza max, semispessore max, gravidità, coppa
uniform vec4 uFq[NF];      // lunghezza, seme, tinta, coppa posteriore
uniform vec4 uPart[NP];
uniform vec3 uL0;
uniform vec3 uL1;
uniform vec4 uDeb[2];

const vec3 MA = ${f3(G.mA)}; const vec3 MB = ${f3(G.mB)};
const vec3 LA = ${f3(G.lA)}; const vec3 LB = ${f3(G.lB)}; const vec3 LC = ${f3(G.lC)};
const vec3 RA = ${f3(G.rA)}; const vec3 RB = ${f3(G.rB)}; const vec3 RC = ${f3(G.rC)};
const vec3 SA = ${f3(G.sA)}; const vec3 SB = ${f3(G.sB)};
const float MR0 = ${G.mR0.toFixed(4)}, MR1 = ${G.mR1.toFixed(4)}, MZ0 = ${G.mZ0.toFixed(4)}, MZ1 = ${G.mZ1.toFixed(4)};
const float LR = ${G.lR.toFixed(4)}, RR = ${G.rR.toFixed(4)}, SR = ${G.sR.toFixed(4)};
const float KM = ${G.kM.toFixed(4)}, KB = ${G.kB.toFixed(4)}, KS = ${G.kS.toFixed(4)};
const float RINGP = ${G.ringP.toFixed(4)}, RINGA = ${G.ringA.toFixed(4)};

bool gUse[NF];

float hash3(vec3 p){ p = fract(p*0.3183099 + 0.1); p *= 17.0; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float hash2(vec2 p){ vec3 p3 = fract(vec3(p.xyx)*0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x+p3.y)*p3.z); }
float vnoise(vec3 x){
  vec3 i = floor(x), f = fract(x); f = f*f*(3.0-2.0*f);
  return mix(mix(mix(hash3(i), hash3(i+vec3(1,0,0)), f.x), mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), f.x), f.y),
             mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), f.x), mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), f.x), f.y), f.z);
}
float vnoise2(vec2 x){
  vec2 i = floor(x), f = fract(x); f = f*f*(3.0-2.0*f);
  return mix(mix(hash2(i), hash2(i+vec2(1,0)), f.x), mix(hash2(i+vec2(0,1)), hash2(i+vec2(1,1)), f.x), f.y);
}
float fbm3(vec3 p){ return 0.62*vnoise(p) + 0.38*vnoise(p*2.07 + 3.1); }
float fbm2(vec2 p){ float a = 0.0, w = 0.55; for(int i=0;i<4;i++){ a += w*vnoise2(p); p = p*2.03 + 1.7; w *= 0.5; } return a; }

float sdSeg(vec3 p, vec3 a, vec3 b){ vec3 pa = p-a, ba = b-a; float h = clamp(dot(pa,ba)/dot(ba,ba), 0.0, 1.0); return length(pa - ba*h); }
float smin(float a, float b, float k){ float h = max(k-abs(a-b), 0.0)/k; return min(a,b) - h*h*k*0.25; }

// ---------------------------------------------------------------- parete
uniform float uNoWall;
float wallSDF(vec3 p, bool detail){
  if (uNoWall > 0.5) return 1e3;
  float rm = mix(MR0, MR1, smoothstep(MZ0, MZ1, p.z));
  float dM = sdSeg(p, MA, MB) - rm;
  float dL = min(sdSeg(p, LA, LB), sdSeg(p, LB, LC)) - LR;
  float dR = min(sdSeg(p, RA, RB), sdSeg(p, RB, RC)) - RR;
  float dS = sdSeg(p, SA, SB) - SR;
  float dBr = smin(dL, dR, KB);
  float wM = clamp(0.5 + (dBr - dM)/1.6, 0.0, 1.0);
  float l = smin(smin(dM, dBr, KM), dS, KS);
  float ang = atan(p.y, p.x);
  float ph = p.z/RINGP + 0.18*sin(ang*2.0 + p.z*0.4) + 0.1*sin(ang*5.0 - p.z);
  float rg = 0.5 + 0.5*cos(6.2831853*ph); rg = rg*rg*rg;
  float amp = RINGA*(0.6 + 0.4*sin(ang*3.0 + 1.7 + p.z*0.7));
  l += rg*amp*wM;
  if (detail && abs(l) < 0.4) {
    // ondulazioni morbide e micro-rilievo fibroso, leggermente allungato lungo la circonferenza
    l += (fbm3(p*vec3(1.1, 1.1, 1.8)) - 0.5)*0.07 + (vnoise(p*vec3(4.0, 4.0, 7.0)) - 0.5)*0.004;
  }
  return -l;
}

// ---------------------------------------------------------------- vermi
float gWr = 1.0;   // rughe del tegumento (spente nei raggi d'ombra)
float profW(float u){ u = clamp(u, 0.0, 1.0); return sqrt(pow(pow(u, 0.85)*pow(1.0 - u + 0.002, 0.45)/0.432, 2.0) + 0.028); }
float profT(float u){
  float t = 0.45 + 0.55*smoothstep(0.0, 0.45, u)*(1.0 - 0.5*smoothstep(0.75, 1.0, u));
  t += 0.25*exp(-pow((u - 0.035)/0.04, 2.0));         // ventosa orale
  return t;
}

// spina curva: Catmull-Rom sui nodi, punto più vicino raffinato con Newton
vec3 spP(int base, int i){
  if (i < 0) return 2.0*uSp[base].xyz - uSp[base+1].xyz;
  if (i > NS-1) return 2.0*uSp[base+NS-1].xyz - uSp[base+NS-2].xyz;
  return uSp[base+i].xyz;
}
// info: u (0 ant.), x/semilarghezza, y/semispessore, distanza (mm) dalla ventosa ventrale lungo l'asse
float sdFluke(vec3 p, int f, out vec4 info){
  int base = f*NS;
  float bd = 1e9; int bi = 0; float bh = 0.0;
  for (int i = 0; i < NS-1; i++){
    vec3 a = uSp[base+i].xyz, b = uSp[base+i+1].xyz;
    vec3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa,ba)/dot(ba,ba), 0.0, 1.0);
    vec3 d = pa - ba*h; float dd = dot(d,d);
    if (dd < bd){ bd = dd; bi = i; bh = h; }
  }
  vec3 P0 = spP(base, bi-1), P1 = spP(base, bi), P2 = spP(base, bi+1), P3 = spP(base, bi+2);
  // coefficienti del polinomio cubico C(h) = c0 + c1 h + c2 h^2 + c3 h^3
  vec3 c0 = P1, c1 = 0.5*(P2 - P0), c2 = P0 - 2.5*P1 + 2.0*P2 - 0.5*P3, c3 = 0.5*(P3 - P0) + 1.5*(P1 - P2);
  // Gauss-Newton (sempre stabile) a partire dal parametro del segmento
  float h = bh;
  float hmin = (bi == 0) ? -0.6 : -0.5, hmax = (bi == NS-2) ? 1.6 : 1.5;
  vec3 Cb = c0 + bh*(c1 + bh*(c2 + bh*c3));
  for (int k = 0; k < 3; k++){
    vec3 C = c0 + h*(c1 + h*(c2 + h*c3));
    vec3 D1 = c1 + h*(2.0*c2 + 3.0*h*c3);
    h = clamp(h - dot(C - p, D1)/max(dot(D1, D1), 1e-4), hmin, hmax);
  }
  vec3 Ch = c0 + h*(c1 + h*(c2 + h*c3));
  if (dot(Ch - p, Ch - p) > dot(Cb - p, Cb - p)) h = bh;     // mai peggio del segmento
  // oltre le estremità (da qualunque segmento ci si arrivi): tappo arrotondato
  float over = 0.0;
  vec3 c, T;
  float araw = float(bi) + h;
  if (araw <= 0.0){
    c = uSp[base].xyz; T = normalize(uSp[base+1].xyz - c); over = max(-dot(p - c, T), 0.0); araw = 0.0;
  } else if (araw >= float(NS-1)){
    c = uSp[base+NS-1].xyz; T = normalize(c - uSp[base+NS-2].xyz); over = max(dot(p - c, T), 0.0); araw = float(NS-1);
  } else {
    c = c0 + h*(c1 + h*(c2 + h*c3)); T = normalize(c1 + h*(2.0*c2 + 3.0*h*c3));
  }
  float a = clamp(araw/float(NS-1), 0.0, 1.0);
  int j0 = int(floor(a*float(NS-1))); j0 = min(j0, NS-2);
  float fh = a*float(NS-1) - float(j0);
  vec4 A = uSp[base+j0], Bq = uSp[base+j0+1];
  vec4 NA = uNw[base+j0], NB = uNw[base+j0+1];
  vec3 N = mix(NA.xyz, NB.xyz, fh); N = normalize(N - T*dot(N,T));
  vec3 Bv = cross(T, N);
  vec3 q = p - c;
  float x = dot(q, N), y = dot(q, Bv);
  float u = 1.0 - a;
  float L = uFq[f].x;
  float hw = max(uFp[f].x*profW(u)*mix(A.w, Bq.w, fh), 0.06);
  float ht = uFp[f].y*profT(u)*mix(NA.w, NB.w, fh);
  ht *= 1.0 + gWr*0.05*sin(u*L*8.5 + 2.0*sin(u*L*1.3 + uFq[f].y));   // rughe trasversali del tegumento
  float xn = x/hw;
  // margini incurvati a coppa e appena ondulati (solo entro la larghezza del corpo)
  float xc = clamp(x, -hw, hw), xnc = xc/hw;
  float cup = mix(uFp[f].w, uFq[f].w, smoothstep(0.3, 0.8, u));
  y -= cup*xc*xc + 0.05*xnc*xnc*sin(u*L*1.7 + uTime*0.9 + uFq[f].y*3.0);
  // ventosa ventrale a ~1/5 dall'estremità anteriore, sulla faccia ventrale (y<0)
  float sv = (u - 0.2)*L;
  float vs = exp(-(x*x + sv*sv)/(0.36*0.36));
  float hty = (y < 0.0) ? ht + uFp[f].y*0.6*vs : ht*(1.0 + 0.12*vs);
  vec2 r = vec2(hw, hty);
  vec2 qq = vec2(x, y);
  // sezione ellittica; oltre le estremità un tappo semi-ellissoidale (punta arrotondata)
  vec3 q3 = vec3(x, y, over), r3 = vec3(hw, hty, max(hw, hty)*1.1);
  float k0 = length(q3/r3), k1 = max(length(q3/(r3*r3)), 1e-5);
  float d = k0*(k0 - 1.0)/k1;
  // acetabolo: piccola coppa sulla faccia ventrale
  d = max(d, -(length(vec3(x, sv, y + hty + 0.04)) - 0.16));
  info = vec4(u, xn, y/hty, sv);
  return d;
}

// mappa: distanza, materiale (0 parete, 1..NF vermi, 9 detrito, -1 nessuno)
float map(vec3 p, bool detail, out int mat, out vec4 info){
  float d = wallSDF(p, detail);
  mat = 0; info = vec4(0);
  for (int f = 0; f < NF; f++){
    if (!gUse[f]) continue;
    vec4 bs = uBnd[f];
    float db = length(p - bs.xyz) - bs.w;
    if (db > d) continue;
    if (db > 0.3){ d = db; mat = -1; continue; }
    vec4 inf;
    float df = sdFluke(p, f, inf);
    if (df < d){ d = df; mat = f + 1; info = inf; }
  }
  for (int k = 0; k < 2; k++){
    vec4 s = uDeb[k];
    float dd = length((p - s.xyz)*vec3(1.0, 1.6, 1.0)) - s.w;
    if (dd < d + 0.3){
      dd += (fbm3(p*6.0 + float(k)*7.0) - 0.5)*0.5*s.w;
      if (dd < d){ d = dd; mat = 9; }
    }
  }
  return d;
}
float mapD(vec3 p, bool detail){ int m; vec4 i; return map(p, detail, m, i); }

// solo i vermi (escluso "skip"), per le ombre
float mapFlukes(vec3 p, int skip){
  float d = 1e9;
  for (int f = 0; f < NF; f++){
    if (f == skip) continue;
    vec4 bs = uBnd[f];
    float db = length(p - bs.xyz) - bs.w;
    if (db > 0.3){ d = min(d, db); continue; }
    vec4 inf; d = min(d, sdFluke(p, f, inf));
  }
  return d;
}

vec3 calcNormal(vec3 p, float e){
  const vec2 k = vec2(1, -1);
  return normalize(k.xyy*mapD(p + k.xyy*e, true) + k.yyx*mapD(p + k.yyx*e, true) +
                   k.yxy*mapD(p + k.yxy*e, true) + k.xxx*mapD(p + k.xxx*e, true));
}

bool sphereHit(vec3 ro, vec3 rd, vec4 s, float tmax){
  vec3 oc = ro - s.xyz; float b = dot(oc, rd); float c = dot(oc,oc) - s.w*s.w;
  float h = b*b - c; if (h < 0.0) return false;
  h = sqrt(h); return (-b + h > 0.0) && (-b - h < tmax);
}

float shadow(vec3 p, vec3 lp, int skip, float jit){
  vec3 rd = lp - p; float dist = length(rd); rd /= dist;
  bool any = false;
  for (int f = 0; f < NF; f++) any = any || (f != skip && sphereHit(p, rd, uBnd[f], dist));
  if (!any) return 1.0;
  float res = 1.0, t = 0.03 + 0.06*jit;
  gWr = 0.0;
  for (int i = 0; i < 48; i++){
    float h = mapFlukes(p + rd*t, skip);
    // la distanza dalla sfera di ingombro serve solo per avanzare, non per la penombra
    if (h < 0.3) res = min(res, 14.0*h/t);
    t += clamp(h, 0.02, 0.18);
    if (res < 0.01 || t > dist) break;
  }
  gWr = 1.0;
  res = clamp(res, 0.0, 1.0);
  return res*res*(3.0 - 2.0*res);
}

float ambOcc(vec3 p, vec3 n){
  float o = 0.0, w = 1.0;
  for (int i = 1; i <= 3; i++){
    float h = 0.2*float(i)*float(i);
    o += w*max(h - mapD(p + n*h, false), 0.0);
    w *= 0.6;
  }
  return clamp(1.0 - 1.1*o, 0.0, 1.0);
}

// ---------------------------------------------------------------- materiali
vec3 wallAlbedo(vec3 p){
  vec3 base = vec3(0.82, 0.765, 0.69);
  float n1 = fbm3(p*vec3(0.9, 0.9, 1.8));
  float n2 = vnoise(p*vec3(5.0, 5.0, 10.0));
  base *= 0.95 + 0.07*n1 + 0.03*(n2 - 0.5);
  // zone appena più rosee (mucosa meno fibrotica) verso il basso
  float pink = smoothstep(0.5, 0.8, fbm3(p*0.5 + 4.0))*smoothstep(0.5, -2.0, p.y);
  base = mix(base, base*vec3(1.0, 0.93, 0.93), pink*0.7);
  // capillari sottili, rari
  float cap = 1.0 - smoothstep(0.0, 0.045, abs(fbm3(p*vec3(2.2, 2.2, 1.1) + 9.0) - 0.5));
  base = mix(base, base*vec3(0.97, 0.86, 0.86), cap*0.22*smoothstep(0.55, 0.8, fbm3(p*0.4 + 2.0)));
  // imbibizione biliare giallastra vicino alla carena
  float bile = smoothstep(0.62, 0.85, fbm3(p*0.9 + 11.0))*smoothstep(6.0, 9.0, p.z);
  base = mix(base, base*vec3(1.0, 0.95, 0.82), bile*0.35);
  // sbocchi ghiandolari puntiformi
  vec3 g = p*vec3(5.0, 5.0, 4.0);
  vec3 gi = floor(g), gf = fract(g) - 0.5;
  vec3 off = vec3(hash3(gi + 1.3), hash3(gi + 2.7), hash3(gi + 5.1)) - 0.5;
  float pit = (hash3(gi) > 0.8) ? 1.0 - smoothstep(0.04, 0.1, length(gf - off*0.6)) : 0.0;
  base *= 1.0 - 0.35*pit;
  return base;
}

// colore del verme in base alla posizione sul corpo (organi visti per trasparenza)
vec3 flukeAlbedo(int f, vec4 info, out float thin){
  float u = info.x, xn = clamp(info.y, -1.2, 1.2), sv = info.w;
  float L = uFq[f].x, seed = uFq[f].y, tint = uFq[f].z, grav = uFp[f].z;
  vec2 pm = vec2(u*L, xn);
  float axn = abs(xn);
  vec3 teg = vec3(0.052, 0.042, 0.048);                // bruno-malva traslucido
  if (tint > 0.5 && tint < 1.5) teg = vec3(0.05, 0.037, 0.036);
  if (tint > 1.5) teg = vec3(0.062, 0.052, 0.056);
  // parenchima più spesso al centro: tono più caldo e scuro
  teg = mix(teg, teg*vec3(0.95, 0.8, 0.72), (1.0 - smoothstep(0.2, 0.75, axn))*0.6);
  vec3 col = teg*(0.85 + 0.3*fbm2(pm*vec2(1.4, 2.2) + seed));
  // ciechi intestinali: due tubi laterali appena più scuri, dalla biforcazione alla coda
  float cx = 0.58 + 0.05*sin(u*L*1.1 + seed);
  float caeca = (1.0 - smoothstep(0.05, 0.13, abs(axn - cx)))*smoothstep(0.1, 0.18, u)*(1.0 - smoothstep(0.9, 0.97, u));
  col *= 1.0 - 0.14*caeca;
  // vitellari: follicoli fini, laterali, nel terzo medio
  float vreg = smoothstep(0.68, 0.78, axn)*(1.0 - smoothstep(0.9, 0.98, axn))*smoothstep(0.25, 0.33, u)*(1.0 - smoothstep(0.5, 0.58, u));
  float gran = smoothstep(0.55, 0.85, vnoise2(pm*vec2(5.0, 13.0) + seed*3.0));
  col = mix(col, col*1.5 + vec3(0.02, 0.018, 0.008), vreg*gran*0.5);
  // utero: anse trasversali convolute, piene di uova bruno-ambrate, tra acetabolo e ovario
  float uc = (u - 0.21)/0.38;                          // 0..1 nel campo uterino
  float env = sqrt(max(sin(3.14159*clamp(uc, 0.0, 1.0)), 0.0))*0.6;
  float edge = env + 0.08*(fbm2(pm*vec2(2.0, 3.0) + seed*2.3) - 0.5);
  // anse uterine: chiazze irregolari, non strisce regolari
  float coils = fbm2(pm*vec2(1.9, 3.2) + seed*1.7);
  coils = smoothstep(0.3, 0.7, coils + 0.15*(vnoise2(pm*vec2(4.5, 7.0) + seed) - 0.5));
  float ureg = smoothstep(0.0, 0.18, uc)*(1.0 - smoothstep(0.78, 1.0, uc))
             *(1.0 - smoothstep(edge - 0.24 + 0.12*coils, edge + 0.1, axn));
  float eggs = 0.8 + 0.4*vnoise2(pm*vec2(14.0, 22.0));
  vec3 ucol = mix(vec3(0.17, 0.075, 0.025), vec3(0.32, 0.16, 0.055), vnoise2(pm*vec2(2.2, 3.5) + 2.0))*eggs;
  col = mix(col, mix(col, ucol, 0.5 + 0.4*coils), ureg*grav);
  // ovario e ricettacolo seminale, chiari
  float ov = 1.0 - smoothstep(0.1, 0.2, length(vec2((u - 0.585)*L*0.55, xn*0.9 + 0.05)) + 0.05*sin(atan(xn, u - 0.585)*5.0));
  col = mix(col, col*1.4 + vec3(0.01), ov*0.5);
  float sr = 1.0 - smoothstep(0.12, 0.24, length(vec2((u - 0.625)*L*0.5, xn - 0.2)));
  col = mix(col, col*1.3 + vec3(0.012), sr*0.4);
  // testicoli: due masse profondamente ramificate, in tandem nel terzo posteriore
  for (int k = 0; k < 2; k++){
    float uk = (k == 0) ? 0.71 : 0.85;
    vec2 d = vec2((u - uk)*L*0.42, xn);
    float ang = atan(d.y, d.x);
    float rad = length(d);
    float br = 0.5 + 0.5*sin(ang*6.0 + fbm2(d*2.5 + seed + float(k))*7.0 + rad*5.0);
    float lobe = (1.0 - smoothstep(0.25, 0.8, rad + 0.25*fbm2(d*4.0 + seed)))*smoothstep(0.3, 0.9, br);
    col = mix(col, col*1.3 + vec3(0.012), lobe*0.5);
  }
  // vescica escretrice nella parte posteriore
  float exb = (1.0 - smoothstep(0.03, 0.08, abs(xn - 0.12*sin(u*L*1.8))))*smoothstep(0.86, 0.93, u);
  col = mix(col, col*1.3, exb*0.3);
  // ventosa orale e acetabolo: muscolo più opaco, apertura più scura
  float os = length(vec2((u - 0.025)*L, xn*0.25));
  col = mix(col, col*1.3 + vec3(0.012), (1.0 - smoothstep(0.15, 0.3, os))*0.6);
  col *= 1.0 - 0.3*(1.0 - smoothstep(0.03, 0.08, os));
  float vsr = length(vec2(sv, xn*uFp[f].x*profW(u)));
  col = mix(col, col*1.3 + vec3(0.012), (1.0 - smoothstep(0.15, 0.32, vsr))*0.6);
  col *= 1.0 - 0.25*(1.0 - smoothstep(0.04, 0.11, vsr));
  // margini sottili e traslucidi, più chiari
  thin = smoothstep(0.6, 1.0, axn);
  col = mix(col, col*1.6 + vec3(0.02), thin*0.5);
  return col;
}

void main(){
  vec2 ndc = ((gl_FragCoord.xy + uPix)/uRes)*2.0 - 1.0;
  // fuori dalla maschera ottagonale: nero
  if (abs(ndc.x) + abs(ndc.y) > 1.78){ outColor = vec4(0,0,0,1); return; }
  float rr = length(ndc);
  float th = rr*uFov;                                  // proiezione equidistante (fisheye)
  vec2 dir2 = rr > 1e-6 ? ndc/rr : vec2(0.0);
  vec3 rdc = vec3(sin(th)*dir2, cos(th));
  vec3 rd = normalize(uCamRot*rdc);
  vec3 ro = uCamPos;

  for (int f = 0; f < NF; f++) gUse[f] = sphereHit(ro, rd, uBnd[f], 60.0);

  float t = 0.05; int mat = 0; vec4 info = vec4(0); bool hit = false; float dLast = 1e3;
  for (int i = 0; i < 180; i++){
    vec3 p = ro + rd*t;
    float d = mapD(p, true);
    dLast = d;
    float eps = 0.0012 + 0.0008*t;
    if (d < eps){ hit = true; break; }
    t += d*0.75;
    if (t > 60.0) break;
  }
  // raggi radenti che esauriscono i passi a ridosso della superficie: contano come colpiti
  if (!hit && t < 60.0 && dLast < 0.04 + 0.004*t) hit = true;
  vec3 col = vec3(0.0);
  // assorbimento: soluzione fisiologica limpida vicino alla punta, bile più a monte dei rami
  vec3 sigC = vec3(0.008, 0.009, 0.016);
  vec3 sigB = vec3(0.075, 0.08, 0.19);
  vec3 p = ro + rd*t;
  float bileRay = max(0.0, p.z - 13.0)/max(rd.z, 0.35);
  if (hit){
    map(p, true, mat, info);
    vec3 n = calcNormal(p, 0.004 + 0.0006*t);
    vec3 alb; float spec = 0.02, rough = 0.4, wrap = 0.3, thin = 0.0;
    if (mat == 0) { alb = wallAlbedo(p); spec = 0.015; rough = 0.32; }
    else if (mat == 9) { alb = vec3(0.62, 0.57, 0.46)*(0.75 + 0.5*fbm3(p*9.0)); wrap = 0.6; }
    else if (mat > 0) { alb = flukeAlbedo(mat - 1, info, thin); spec = 0.03; rough = 0.3; wrap = 0.45; }
    else { alb = vec3(0.5); }
    float ao = ambOcc(p, n);
    float jit = hash2(gl_FragCoord.xy + fract(uTime*13.7)*vec2(57.0, 91.0));
    vec3 V = -rd;
    float fres = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    vec3 acc = vec3(0.0);
    for (int k = 0; k < 2; k++){
      vec3 lp = (k == 0) ? uL0 : uL1;
      vec3 Lv = lp - p; float d2 = dot(Lv, Lv); float dl = sqrt(d2); Lv /= dl;
      float ndl = dot(n, Lv);
      float diff = max((ndl + wrap)/(1.0 + wrap), 0.0);
      // diffusione sottosuperficiale: oltre il terminatore la luce si arrossa un poco
      vec3 sss = vec3(1.0, 0.8, 0.72)*max(0.0, wrap - abs(ndl))*0.3;
      float sh = (mat >= 0) ? shadow(p + n*0.03, lp, (mat > 0 && mat < 9) ? mat - 1 : -1, jit) : 1.0;
      vec3 H = normalize(Lv + V);
      float nh = max(dot(n, H), 0.0);
      float a2 = rough*rough*rough*rough;
      float dn = nh*nh*(a2 - 1.0) + 1.0;
      float D = a2/(3.14159*dn*dn);
      vec3 radi = vec3(1.0)/(d2 + 0.3)*exp(-sigC*(dl + t) - sigB*2.0*bileRay);
      acc += radi*sh*(alb*(diff + sss) + vec3(spec*D*max(ndl, 0.0)));
      // margini sottili dei vermi: luce trasmessa e lieve lucentezza radente
      if (mat > 0) acc += radi*sh*(alb*thin*0.35 + vec3(0.01)*fres)*vec3(1.0, 0.98, 0.97);
    }
    // luce rimbalzata dalle pareti chiare del dotto
    float dlc = length(p - ro);
    vec3 amb = alb*vec3(1.0, 0.93, 0.85)*0.16/(dlc*dlc*0.5 + 2.0)*exp(-sigC*2.0*dlc - sigB*2.0*bileRay);
    col = acc*mix(0.5, 1.0, ao) + amb*ao;
    if (uNoWall > 0.5) col = (alb*0.8 + 0.1)*(0.25 + 0.75*max(dot(n, -rd), 0.0))*0.03;   // debug: luce piatta
  }
  // velo di retrodiffusione del liquido
  col += vec3(0.0009, 0.00085, 0.0005)*(1.0 - exp(-0.15*t));

  // particelle in sospensione (sfocate se vicine all'obiettivo)
  for (int i = 0; i < NP; i++){
    vec4 pp = uPart[i];
    float prad = floor(pp.w)*0.001, pb = fract(pp.w);
    if (pb < 0.01) continue;
    vec3 rel = pp.xyz - ro;
    float tp = dot(rel, rd);
    if (tp < 0.2 || tp > t) continue;
    float dperp = length(rel - rd*tp);
    float coc = 0.08*abs(1.0/tp - 1.0/6.0);
    float ang = dperp/tp;
    float rad = sqrt(pow(prad/tp, 2.0) + coc*coc + 0.0025*0.0025);
    float e = exp(-0.5*ang*ang/(rad*rad))*pow(prad/tp, 2.0)/(rad*rad);
    vec3 pc = vec3(0.85, 0.82, 0.74)*pb/(tp*tp + 0.3)*exp(-sigC*2.0*tp);
    col += pc*e*0.3;
  }
  outColor = vec4(col, 1.0);
}`;

  const FS_POST = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D uHdr;
uniform vec2 uOut;
uniform vec2 uIn;
uniform float uInvN;
uniform float uExpo;
uniform float uTime;
uniform float uSharp;

float hash2(vec2 p){ vec3 p3 = fract(vec3(p.xyx)*0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x+p3.y)*p3.z); }
vec3 tone(vec3 c){
  c *= uExpo;
  c = vec3(1.0) - exp(-c);           // spalla morbida: le pareti vicine non bruciano di colpo
  c = pow(c, vec3(1.0/2.2));
  c = mix(c, c*c*(3.0 - 2.0*c), 0.45);
  c *= vec3(0.925, 0.89, 0.855);     // bianco del processore video, leggermente caldo
  return c;
}
vec3 samp(vec2 uv){
  vec2 c = uv - 0.5;
  float r2 = dot(c, c);
  vec3 s;                             // lieve aberrazione cromatica laterale verso i bordi
  s.r = texture(uHdr, 0.5 + c*(1.0 + 0.016*r2)).r;
  s.g = texture(uHdr, uv).g;
  s.b = texture(uHdr, 0.5 + c*(1.0 - 0.02*r2)).b;
  return tone(s*uInvN);
}
void main(){
  vec2 uv = gl_FragCoord.xy/uOut;
  vec2 ndc = uv*2.0 - 1.0;
  float oct = abs(ndc.x) + abs(ndc.y);
  float px = 2.0/uOut.x;
  float mask = (1.0 - smoothstep(1.735 - px, 1.735 + px, oct))
             * (1.0 - smoothstep(0.995 - px, 0.995 + px, abs(ndc.x)))
             * (1.0 - smoothstep(0.995 - px, 0.995 + px, abs(ndc.y)));
  if (mask <= 0.0){ outColor = vec4(0,0,0,1); return; }
  vec2 tx = 1.0/uIn;
  vec3 c = samp(uv);
  // esaltazione dei contorni del processore video (unsharp mask con alone)
  vec3 b = vec3(0.0);
  b += samp(uv + vec2( 1.7, 0.0)*tx); b += samp(uv + vec2(-1.7, 0.0)*tx);
  b += samp(uv + vec2(0.0,  1.7)*tx); b += samp(uv + vec2(0.0, -1.7)*tx);
  b += samp(uv + vec2( 1.2,  1.2)*tx); b += samp(uv + vec2(-1.2, 1.2)*tx);
  b += samp(uv + vec2( 1.2, -1.2)*tx); b += samp(uv + vec2(-1.2,-1.2)*tx);
  b /= 8.0;
  float lc = dot(c, vec3(0.3, 0.55, 0.15)), lb = dot(b, vec3(0.3, 0.55, 0.15));
  c += (lc - lb)*uSharp;
  // rumore del sensore, soprattutto in luminanza e nelle ombre
  float nz = hash2(floor(gl_FragCoord.xy/1.5) + fract(uTime*7.31)*vec2(311.0, 173.0)) - 0.5;
  float nc = hash2(floor(gl_FragCoord.xy/3.0) + fract(uTime*3.17)*vec2(97.0, 41.0)) - 0.5;
  c += nz*0.02*(1.0 - 0.6*lc) + vec3(nc, -nc*0.5, nc*0.3)*0.008;
  c *= 1.0 - 0.08*smoothstep(0.9, 1.7, oct);
  outColor = vec4(clamp(c, 0.0, 1.0)*mask, 1.0);
}`;

  // ------------------------------------------------------------ WebGL
  function compile(gl, type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(s);
      throw new Error('Shader: ' + log);
    }
    return s;
  }
  function program(gl, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.bindAttribLocation(p, 0, 'aPos');
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const U = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i);
      U[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name);
    }
    return { p, U };
  }

  function sceneState(t) {
    const cam = camera(t);
    const poses = FLUKES.map((F) => flukePose(F, t));
    separate(poses);
    return { cam, poses };
  }

  function create(canvas, opts) {
    const given = {};
    for (const [k, v] of Object.entries(opts || {})) if (v !== undefined && v !== null) given[k] = v;
    opts = Object.assign({ internal: 720, out: 1080, exposure: 80, sharp: 0.8, fov: 1.0 }, given);
    canvas.width = opts.out; canvas.height = opts.out;
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, alpha: false });
    if (!gl) throw new Error('WebGL2 non disponibile');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float mancante');
    const scene = program(gl, FS_SCENE), post = program(gl, FS_POST);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    let tex = null, fbo = null, inSize = 0;
    function alloc(n) {
      if (tex) { gl.deleteTexture(tex); gl.deleteFramebuffer(fbo); }
      inSize = n; opts.internal = n;
      tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, n, n, 0, gl.RGBA, gl.HALF_FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    }
    alloc(opts.internal);

    const spArr = new Float32Array(NF * NS * 4), nwArr = new Float32Array(NF * NS * 4);
    const bnd = new Float32Array(NF * 4), fp = new Float32Array(NF * 4), fq = new Float32Array(NF * 4);
    const partArr = new Float32Array(NP * 4);
    // fango biliare fioccoso: sul fondo del ramo destro e allo sbocco del dotto laterale
    const deb = new Float32Array([
      ...ontoWall(add(G.rA, add(mul(dirR, 5.0), [0.6, -1.0, 0])), 0.1), 0.38,
      ...ontoWall(add(G.sA, add(mul(dirS, 0.5), [0.6, 0.0, 0.6])), 0.05), 0.22,
    ]);

    function drawScene(t, pix) {
      const st = sceneState(t);
      const poses = st.poses;
      let cam = st.cam;
      if (opts.debugCam) {
        // camera libera per controllare la geometria: {pos, target}
        const f = norm(sub(opts.debugCam.target, opts.debugCam.pos));
        const r = norm(cross([0, 1, 0], f));
        cam = { pos: opts.debugCam.pos, f, r, u: cross(f, r) };
      }
      const U = scene.U;
      for (let f = 0; f < NF; f++) {
        const P = poses[f], F = P.F;
        let c = [0, 0, 0];
        for (let i = 0; i < NS; i++) {
          const k = (f * NS + i) * 4;
          spArr.set([...P.pos[i], P.wsc[i]], k);
          nwArr.set([...P.Ns[i], P.tsc[i]], k);
          c = add(c, P.pos[i]);
        }
        c = mul(c, 1 / NS);
        let R = 0;
        for (let i = 0; i < NS; i++) R = Math.max(R, len(sub(P.pos[i], c)));
        bnd.set([...c, R + F.W * 1.05 + F.T * 2 + 0.25], f * 4);
        fp.set([F.W, F.T, F.gravid, F.cup], f * 4);
        fq.set([F.L0, F.seed, F.tint, F.cupPost], f * 4);
      }
      const parts = particles(t, cam);
      for (let i = 0; i < NP; i++) partArr.set(parts[i], i * 4);
      // guide di luce ai lati dell'obiettivo
      const L0 = add(cam.pos, add(mul(cam.r, -0.9), mul(cam.u, -0.3)));
      const L1 = add(cam.pos, add(mul(cam.r, 0.9), mul(cam.u, -0.3)));
      gl.useProgram(scene.p);
      gl.uniform2f(U.uRes, inSize, inSize);
      gl.uniform2f(U.uPix, pix ? pix[0] : 0, pix ? pix[1] : 0);
      gl.uniform1f(U.uTime, t);
      gl.uniform3fv(U.uCamPos, cam.pos);
      gl.uniformMatrix3fv(U.uCamRot, false, [...cam.r, ...cam.u, ...cam.f]);
      gl.uniform1f(U.uFov, opts.fov);
      gl.uniform4fv(U.uSp, spArr); gl.uniform4fv(U.uNw, nwArr);
      gl.uniform4fv(U.uBnd, bnd); gl.uniform4fv(U.uFp, fp); gl.uniform4fv(U.uFq, fq);
      gl.uniform4fv(U.uPart, partArr);
      gl.uniform3fv(U.uL0, L0); gl.uniform3fv(U.uL1, L1);
      gl.uniform4fv(U.uDeb, deb);
      gl.uniform1f(U.uNoWall, opts.debugCam && opts.debugCam.nowall ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // t: secondi; sub: sottofotogrammi per il mosso; shutter: durata otturatore (s)
    function render(t, sub, shutter) {
      sub = sub || 1; shutter = shutter || 1 / 50;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, inSize, inSize);
      gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
      if (sub > 1) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); } else gl.disable(gl.BLEND);
      for (let s = 0; s < sub; s++) {
        // sottofotogrammi: istanti diversi (mosso) e campioni sub-pixel diversi (bordi meno scalettati)
        const PX = sub === 2 ? [[-0.25, 0.25], [0.25, -0.25]] : [[-0.125, -0.375], [0.375, -0.125], [0.125, 0.375], [-0.375, 0.125]];
        const pix = sub > 1 ? PX[s % PX.length] : null;
        drawScene(t + (sub > 1 ? (s / (sub - 1) - 0.5) * shutter : 0), pix);
      }
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, opts.out, opts.out);
      gl.useProgram(post.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(post.U.uHdr, 0);
      gl.uniform2f(post.U.uOut, opts.out, opts.out);
      gl.uniform2f(post.U.uIn, inSize, inSize);
      gl.uniform1f(post.U.uInvN, 1 / sub);
      gl.uniform1f(post.U.uExpo, opts.exposure);
      gl.uniform1f(post.U.uTime, t);
      gl.uniform1f(post.U.uSharp, opts.sharp);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    function readRGB() {
      const n = opts.out, px = new Uint8Array(n * n * 4);
      gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, px);
      const rgb = new Uint8Array(n * n * 3);
      for (let i = 0, j = 0; i < px.length; i += 4, j += 3) { rgb[j] = px[i]; rgb[j + 1] = px[i + 1]; rgb[j + 2] = px[i + 2]; }
      return rgb;
    }
    function finish() { gl.finish(); }

    return { gl, render, readRGB, finish, setInternal: alloc, opts };
  }

  global.Clonorchis = { create, sceneState, NF, NS, NP, G, FLUKES, lumen };
})(typeof window !== 'undefined' ? window : globalThis);
