'use strict';
/*
 * Genera le mesh dei tre scolici e le salva in mesh/ (da rifare solo se cambia la forma).
 *
 *   node costruisci_mesh.js            tutte e tre le specie
 *   node costruisci_mesh.js solium     una sola
 *
 * Ogni scolice è un campo di distanza con segno: testa, quattro ventose a coppa,
 * apice (rostello armato, rostello inerme o apice piatto) e collo appiattito si
 * fondono con unioni morbide, come tessuto. La superficie si estrae con le
 * "surface nets"; poi si calcolano l'occlusione ambientale (raggi lanciati nel
 * campo: le cavità diventano davvero scure) e un indice di spigolo, che lo
 * shader usa per imitare il microscopio elettronico a scansione.
 *
 * Proporzioni prese dalle immagini SEM di riferimento: testa poco più larga del
 * collo, ventose sporgenti che disegnano il contorno della testa, collo largo,
 * appiattito e con pieghe trasversali profonde, uncini spessi e ricurvi che
 * sporgono dal margine del rostello.
 */
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const lerp = (a, b, t) => a + (b - a) * t;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const smin = (a, b, k) => { const h = clamp(0.5 + 0.5 * (b - a) / k, 0, 1); return lerp(b, a, h) - k * h * (1 - h); };
const smax = (a, b, k) => -smin(-a, -b, k);

function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNoise(seed) {
  const S = Math.imul(seed | 0, 2246822519 | 0);
  const h = (x, y, z) => {
    let n = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 1440662683) + S) | 0;
    n = Math.imul(n ^ (n >>> 13), 1274126177); n ^= n >>> 16;
    return (n >>> 0) / 4294967296;
  };
  const vn = (x, y, z) => {
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
    let u = x - xi, v = y - yi, w = z - zi;
    u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w);
    const a = h(xi, yi, zi), b = h(xi + 1, yi, zi), c = h(xi, yi + 1, zi), d = h(xi + 1, yi + 1, zi);
    const e = h(xi, yi, zi + 1), f = h(xi + 1, yi, zi + 1), g = h(xi, yi + 1, zi + 1), k = h(xi + 1, yi + 1, zi + 1);
    return lerp(lerp(lerp(a, b, u), lerp(c, d, u), v), lerp(lerp(e, f, u), lerp(g, k, u), v), w);
  };
  const fbm = (x, y, z, o = 4) => {
    let a = 0.5, s = 0, n = 0;
    for (let i = 0; i < o; i++) {
      s += a * vn(x, y, z); n += a;
      const X = 0.80 * y + 0.60 * z, Y = -0.80 * x + 0.36 * y - 0.48 * z, Z = -0.60 * x - 0.48 * y + 0.64 * z;
      x = X * 2.03 + 17.1; y = Y * 2.03 + 5.3; z = Z * 2.03 + 9.7; a *= 0.5;
    }
    return s / n;
  };
  return { vn, fbm };
}

// ellissoide (distanza approssimata, buona vicino alla superficie)
function sdEll(x, y, z, rx, ry, rz) {
  const k0 = Math.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2);
  const k1 = Math.sqrt((x / (rx * rx)) ** 2 + (y / (ry * ry)) ** 2 + (z / (rz * rz)) ** 2);
  return k0 * (k0 - 1) / (k1 + 1e-9);
}
function sdEll2(x, z, a, b) {
  const k0 = Math.sqrt((x / a) ** 2 + (z / b) ** 2);
  const k1 = Math.sqrt((x / (a * a)) ** 2 + (z / (b * b)) ** 2);
  return k0 * (k0 - 1) / (k1 + 1e-9);
}
const norm3 = v => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// ------------------------------------------------------------ le tre specie
// Stessa taglia per tutte (le misure reali variano e qui sono indicative).
// open: apertura di ciascuna ventosa (0 = contratta, a fessura; 1 = coppa aperta)
const CFG = {
  solium: {
    seed: 11, apex: 'armato', core: [0.32, 0.30, 0.29], coreY: 0.03,
    suck: { y: 0.04, R: 0.200, dist: 0.255, tilt: 0.32 }, open: [0.30, 0.16, 0.45, 0.22], ecc: [0.30, 0.50, 0.15, 0.40],
    neck: { w: 0.31, t: 0.17, yJ: -0.27 }, bend: [0.05, -0.03, 0.04], twist: 0.45,
    foldA: 0.020, foldL: 0.072, rug: 0.012,
  },
  asiatica: {
    seed: 23, apex: 'inerme', core: [0.32, 0.30, 0.29], coreY: 0.03,
    suck: { y: 0.04, R: 0.205, dist: 0.255, tilt: 0.30 }, open: [0.42, 0.25, 0.35, 0.55], ecc: [0.30, 0.20, 0.45, 0.15],
    neck: { w: 0.30, t: 0.17, yJ: -0.27 }, bend: [-0.05, 0.04, -0.05], twist: -0.40,
    foldA: 0.018, foldL: 0.080, rug: 0.012,
  },
  saginata: {
    seed: 37, apex: 'piatto', core: [0.33, 0.29, 0.31], coreY: 0.03,
    suck: { y: 0.05, R: 0.212, dist: 0.255, tilt: 0.34 }, open: [0.55, 0.70, 0.40, 0.62], ecc: [0.20, 0.30, 0.25, 0.30],
    neck: { w: 0.30, t: 0.16, yJ: -0.27 }, bend: [0.035, 0.055, 0.04], twist: 0.30,
    foldA: 0.016, foldL: 0.085, rug: 0.014,
  },
};
const ROST = { cy: 0.315, rx: 0.225, ry: 0.135 };   // rostello armato

function makeScolex(species) {
  const c = CFG[species];
  const nz = makeNoise(c.seed);
  const J = (a, b, d) => nz.vn(a, b, d) - 0.5;

  // ventose: posizione, taglia, orientamento e apertura un po' diversi
  const S = [];
  for (let k = 0; k < 4; k++) {
    const phi = Math.PI / 4 + k * Math.PI / 2 + J(k * 3.1 + 0.5, 1.2, 0.7) * 0.20;
    const R = c.suck.R * (1 + 0.10 * J(k * 1.9 + 0.3, 9.3, 4.4));
    const dist = c.suck.dist * (1 + 0.06 * J(k * 2.2, 3.3, 6.1));
    const y = c.suck.y + J(k * 2.7, 5.1, 2.2) * 0.05;
    const tilt = c.suck.tilt + J(k * 4.4, 2.2, 1.1) * 0.30;
    const ph2 = phi + J(k * 5.5, 7.7, 3.3) * 0.30;
    const A = [Math.cos(tilt) * Math.cos(ph2), Math.sin(tilt), Math.cos(tilt) * Math.sin(ph2)];
    let U = norm3([-A[0] * A[1], 1 - A[1] * A[1], -A[2] * A[1]]);
    let W = cross(A, U);
    const ea = J(k * 6.6, 1.1, 9.9) * 2.4, ce = Math.cos(ea), se = Math.sin(ea);
    const U2 = [U[0] * ce + W[0] * se, U[1] * ce + W[1] * se, U[2] * ce + W[2] * se];
    W = cross(A, U2); U = U2;
    const open = c.open[k], ecc = c.ecc[k];
    const ru = 0.60 * R, ra = 0.42 * R, rho = R * lerp(0.13, 0.48, open);   // coppa: più larga che profonda, bordo che rientra
    const s = R - ra * Math.sqrt(1 - (rho / ru) ** 2);
    S.push({ C: [dist * Math.cos(phi), y, dist * Math.sin(phi)], A, U, W, R, ru, rw: ru * (1 - ecc), ra, s, phi, rho, ecc,
      nf: 11 + Math.floor(nz.vn(k * 5.3, 3.3, 3.3) * 6), pucker: 0.0080 * (1 - open) + 0.0015, k });
  }
  const yJ = c.neck.yJ;

  // trasformazione del collo (piegato e ritorto, fisso)
  const neckFrame = (x, y, z) => {
    const t = Math.max(0, yJ - y);
    const cx = c.bend[0] * t * t + c.bend[2] * Math.sin(1.6 * t) * t, cz = c.bend[1] * t * t;
    const tw = c.twist * t * 0.5, ca = Math.cos(tw), sa = Math.sin(tw);
    const dx = x - cx, dz = z - cz;
    return [dx * ca + dz * sa, -dx * sa + dz * ca, t];
  };

  function sdf(x, y, z) {
    // testa: nucleo + quattro lobi muscolari delle ventose
    let d = sdEll(x, y - c.coreY, z, c.core[0], c.core[1], c.core[2]);
    for (let k = 0; k < 4; k++) {
      const s = S[k];
      d = smin(d, Math.hypot(x - s.C[0], y - s.C[1], z - s.C[2]) - s.R, 0.075);
    }
    // apice
    if (c.apex === 'armato') d = smin(d, sdEll(x, y - ROST.cy, z, ROST.rx, ROST.ry, ROST.rx), 0.022);
    else if (c.apex === 'inerme') d = smin(d, sdEll(x, y - 0.300, z, 0.135, 0.105, 0.135), 0.05);
    else {
      d = smax(d, -sdEll(x, y - 0.355, z, 0.090, 0.045, 0.090), 0.030);
      // qualche piega che converge nella depressione apicale
      const rr = Math.hypot(x, z), pa = Math.atan2(z, x);
      if (y > 0.24 && rr < 0.22) d += 0.006 * Math.max(Math.cos(4 * pa + 0.6 + 1.4 * J(rr * 20, 1, 1)), 0) ** 6
                                         * sstep(0.03, 0.07, rr) * (1 - sstep(0.12, 0.21, rr));
    }

    // collo: nastro appiattito che sotto la testa torna quasi tondo
    if (y < 0.05) {
      const [qx, qz] = neckFrame(x, y, z);
      const fl = sstep(yJ + 0.05, yJ - 0.40, y);
      const wv = 1 + 0.08 * (nz.fbm(y * 2.2, 8.8, 2.2, 2) - 0.5);
      const top = 1 - 0.35 * sstep(yJ - 0.02, yJ + 0.24, y);
      const a = lerp(c.neck.w * 0.95, c.neck.w, fl) * wv * top;
      const b = lerp(c.neck.w * 0.82, c.neck.t, fl) * wv * top;
      d = smin(d, Math.max(sdEll2(qx, qz, a, b), y + 0.02), 0.12);
    }

    // cavità delle ventose
    for (let k = 0; k < 4; k++) {
      const s = S[k];
      const px = x - s.C[0], py = y - s.C[1], pz = z - s.C[2];
      const ax = px * s.A[0] + py * s.A[1] + pz * s.A[2] - s.s;
      if (ax < -0.6 * s.R) continue;
      const u = px * s.U[0] + py * s.U[1] + pz * s.U[2], w = px * s.W[0] + py * s.W[1] + pz * s.W[2];
      const dc = sdEll(u, ax, w, s.ru, s.ra, s.rw);
      d = smax(d, -dc, 0.024);
      const along = ax + s.s;
      if (along > 0.5 * s.R && dc > 0.008) {
        const rr = Math.hypot(u, w / (1 - 0.6 * s.ecc)), th = Math.atan2(w, u);
        // le pieghe convergono verso l'orifizio ma il bordo resta liscio (niente profilo seghettato)
        const m = Math.exp(-(((rr - s.rho * 1.6) / (s.rho * 0.9 + 0.03)) ** 2))
                * sstep(0.5 * s.R, 0.85 * s.R, along) * sstep(0.008, 0.035, dc);
        const f = 0.5 + 0.5 * Math.cos(s.nf * th + 2.5 * J(s.k * 3.7, Math.cos(th) * 1.5, Math.sin(th) * 1.5));
        if (!process.env.NOPUCK) d += s.pucker * m * f * f;
      }
    }

    // solchi tra le ventose (sulla testa)
    const rho = Math.hypot(x, z), ph = Math.atan2(z, x);
    const gEnv = sstep(yJ - 0.05, yJ + 0.12, y) * (1 - sstep(0.18, 0.30, y));
    if (gEnv > 0) for (let g = 0; g < 4; g++) {
      let dp = ph - g * Math.PI / 2 + 0.18 * J(g * 3.1, y * 6, 2.7);
      dp = Math.atan2(Math.sin(dp), Math.cos(dp));
      d += 0.011 * (0.5 + 0.8 * nz.vn(g * 7.7, y * 4, 9)) * Math.exp(-(((rho * dp) / 0.028) ** 2)) * gEnv;
    }

    // collo: pieghe trasversali (strette e profonde, non parallele) e solchi longitudinali
    if (y < yJ + 0.03) {
      const nm = sstep(yJ + 0.03, yJ - 0.12, y);
      const [qx, qz] = neckFrame(x, y, z);
      // pieghe che si interrompono, si fondono e corrono un po' oblique: non anelli da fisarmonica
      const sp = c.foldL * (1 + 0.45 * (nz.vn(3.7, y * 2.6, 1.3) - 0.5));
      const u = (yJ - y) / sp + 5.0 * nz.fbm(x * 1.6 + 3, y * 0.9, z * 1.6, 3) + 1.1 * nz.fbm(x * 5.0, y * 3.0 + 4, z * 5.0, 2);
      const sn = Math.sin(Math.PI * u);
      const patch = sstep(0.32, 0.68, nz.fbm(x * 3.6 + 7, y * 2.8, z * 3.6, 2));
      const wid = 0.06 + 0.10 * nz.vn(x * 4 + 1, y * 3, z * 4);
      const depth = 0.55 + 0.45 * Math.exp(-(yJ - y) / 0.45);
      d += nm * c.foldA * depth * Math.exp(-(sn * sn) / wid) * (0.15 + 0.85 * patch);
      const l1 = qx - 0.07 - 0.03 * J(3.3, y * 2.5, 1.1), l2 = qx + 0.11 - 0.03 * J(5.5, y * 2.5, 4.4);
      d += nm * 0.007 * (Math.exp(-((l1 / 0.022) ** 2)) + 0.7 * Math.exp(-((l2 / 0.022) ** 2)));
    }

    // tegumento irregolare (non sull'apice, che è il carattere da confrontare)
    const apexMask = c.apex === 'piatto' ? 1 - 0.6 * sstep(0.25, 0.33, y) : 1 - sstep(0.25, 0.32, y);
    d += c.rug * (nz.fbm(x * 6.5 + 1, y * 6.5, z * 6.5, 3) - 0.5) * apexMask;

    // rostello armato: lievi solchi radiali tra gli uncini
    if (c.apex === 'armato' && y > 0.33 && rho < 0.23) d += 0.003 * Math.max(Math.cos(13 * ph + 0.4), 0) ** 2 * sstep(0.05, 0.14, rho);
    return d;
  }

  // rilievo fine applicato ai vertici: piccole bozze del tegumento, soprattutto sul collo
  function fine(x, y, z) {
    const neck = sstep(yJ + 0.02, yJ - 0.15, y);
    const apexMask = c.apex === 'piatto' ? 1 : 1 - sstep(0.27, 0.33, y);
    let d = 0.0055 * sstep(0.66, 0.88, nz.vn(x * 24 + 3, y * 24, z * 24)) * neck;
    d += 0.0030 * (nz.fbm(x * 15, y * 15, z * 15, 3) - 0.5) * apexMask;
    return d;        // positivo = verso l'esterno
  }
  return { sdf, fine, cfg: c };
}

// -------------------------------------------- griglia in banda stretta + surface nets
function buildMesh(species) {
  const t0 = Date.now();
  const { sdf, fine, cfg } = makeScolex(species);
  const H = 0.0062;
  const X0 = -0.80, X1 = 0.80, Y0 = -2.05, Y1 = 0.62, Z0 = -0.80, Z1 = 0.80;
  const NX = Math.ceil((X1 - X0) / H) + 1, NY = Math.ceil((Y1 - Y0) / H) + 1, NZ = Math.ceil((Z1 - Z0) / H) + 1;
  const C = 4;
  const CX = Math.ceil((NX - 1) / C) + 1, CY = Math.ceil((NY - 1) / C) + 1, CZ = Math.ceil((NZ - 1) / C) + 1;
  const coarse = new Float32Array(CX * CY * CZ);
  for (let k = 0; k < CZ; k++) for (let j = 0; j < CY; j++) for (let i = 0; i < CX; i++)
    coarse[i + CX * (j + CY * k)] = sdf(X0 + i * C * H, Y0 + j * C * H, Z0 + k * C * H);
  const G = new Float32Array(NX * NY * NZ);
  const BAND = process.env.NOBAND ? 1e9 : 0.075;
  let exact = 0;
  for (let k = 0; k < NZ; k++) {
    const ck = Math.min(Math.floor(k / C), CZ - 2), fk = k / C - ck;
    for (let j = 0; j < NY; j++) {
      const cj = Math.min(Math.floor(j / C), CY - 2), fj = j / C - cj;
      for (let i = 0; i < NX; i++) {
        const ci = Math.min(Math.floor(i / C), CX - 2), fi = i / C - ci;
        const b = ci + CX * (cj + CY * ck);
        const c00 = lerp(coarse[b], coarse[b + 1], fi), c10 = lerp(coarse[b + CX], coarse[b + CX + 1], fi);
        const c01 = lerp(coarse[b + CX * CY], coarse[b + CX * CY + 1], fi), c11 = lerp(coarse[b + CX * CY + CX], coarse[b + CX * CY + CX + 1], fi);
        const v = lerp(lerp(c00, c10, fj), lerp(c01, c11, fj), fk);
        const n = i + NX * (j + NY * k);
        if (Math.abs(v) > BAND) G[n] = v;
        else { G[n] = sdf(X0 + i * H, Y0 + j * H, Z0 + k * H); exact++; }
      }
    }
  }
  // il collo esce dal fondo della griglia: lo chiudo
  for (let k = 0; k < NZ; k++) for (let i = 0; i < NX; i++) G[i + NX * NY * k] = Math.max(G[i + NX * NY * k], 0.01);
  const t1 = Date.now();

  // vertici: uno per cella attraversata dalla superficie (media degli incroci sugli spigoli)
  const vid = new Int32Array((NX - 1) * (NY - 1) * (NZ - 1)).fill(-1);
  const P = [];
  const corner = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  const val = new Float64Array(8);
  for (let k = 0; k < NZ - 1; k++) for (let j = 0; j < NY - 1; j++) for (let i = 0; i < NX - 1; i++) {
    let mask = 0;
    for (let q = 0; q < 8; q++) {
      const v = G[(i + corner[q][0]) + NX * ((j + corner[q][1]) + NY * (k + corner[q][2]))];
      val[q] = v; if (v < 0) mask |= 1 << q;
    }
    if (mask === 0 || mask === 255) continue;
    let sx = 0, sy = 0, sz = 0, cnt = 0;
    for (const [a, b] of edges) {
      const va = val[a], vb = val[b];
      if ((va < 0) === (vb < 0)) continue;
      const t = va / (va - vb);
      sx += corner[a][0] + t * (corner[b][0] - corner[a][0]);
      sy += corner[a][1] + t * (corner[b][1] - corner[a][1]);
      sz += corner[a][2] + t * (corner[b][2] - corner[a][2]);
      cnt++;
    }
    vid[i + (NX - 1) * (j + (NY - 1) * k)] = P.length / 3;
    P.push(X0 + (i + sx / cnt) * H, Y0 + (j + sy / cnt) * H, Z0 + (k + sz / cnt) * H);
  }
  // facce: un quadrilatero per ogni spigolo di griglia con cambio di segno
  const I = [];
  const cell = (i, j, k) => vid[i + (NX - 1) * (j + (NY - 1) * k)];
  const quad = (a, b, c, d, out) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (!out) { const t = b; b = d; d = t; }
    // diagonale più corta
    const dac = (P[a * 3] - P[c * 3]) ** 2 + (P[a * 3 + 1] - P[c * 3 + 1]) ** 2 + (P[a * 3 + 2] - P[c * 3 + 2]) ** 2;
    const dbd = (P[b * 3] - P[d * 3]) ** 2 + (P[b * 3 + 1] - P[d * 3 + 1]) ** 2 + (P[b * 3 + 2] - P[d * 3 + 2]) ** 2;
    if (dac < dbd) I.push(a, b, c, a, c, d); else I.push(a, b, d, b, c, d);
  };
  for (let k = 1; k < NZ - 1; k++) for (let j = 1; j < NY - 1; j++) for (let i = 1; i < NX - 1; i++) {
    const v0 = G[i + NX * (j + NY * k)] < 0;
    if (i < NX - 1 && v0 !== (G[i + 1 + NX * (j + NY * k)] < 0))
      quad(cell(i, j - 1, k - 1), cell(i, j, k - 1), cell(i, j, k), cell(i, j - 1, k), v0);
    if (j < NY - 1 && v0 !== (G[i + NX * (j + 1 + NY * k)] < 0))
      quad(cell(i - 1, j, k - 1), cell(i - 1, j, k), cell(i, j, k), cell(i, j, k - 1), v0);
    if (k < NZ - 1 && v0 !== (G[i + NX * (j + NY * (k + 1))] < 0))
      quad(cell(i - 1, j - 1, k), cell(i, j - 1, k), cell(i, j, k), cell(i - 1, j, k), v0);
  }
  const nV = P.length / 3;
  const pos = new Float32Array(P);
  const t2 = Date.now();

  // proietto i vertici sulla superficie esatta e calcolo la normale dal gradiente del campo
  const e = 0.0015;
  const grad = (x, y, z) => [
    sdf(x + e, y, z) - sdf(x - e, y, z), sdf(x, y + e, z) - sdf(x, y - e, z), sdf(x, y, z + e) - sdf(x, y, z - e)];
  const nS = new Float32Array(nV * 3);
  for (let v = 0; v < nV; v++) {
    let x = pos[v * 3], y = pos[v * 3 + 1], z = pos[v * 3 + 2];
    const ox = x, oy = y, oz = z;
    let g;
    for (let it = 0; it < 2; it++) {
      const f = sdf(x, y, z); g = grad(x, y, z);
      const gg = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) / (4 * e * e) + 1e-12;
      x -= f * g[0] / (2 * e) / gg; y -= f * g[1] / (2 * e) / gg; z -= f * g[2] / (2 * e) / gg;
    }
    const mv = Math.hypot(x - ox, y - oy, z - oz);
    if (mv > H) { const s = H / mv; x = ox + (x - ox) * s; y = oy + (y - oy) * s; z = oz + (z - oz) * s; }
    if (y < Y0 + 2 * H) { x = ox; y = oy; z = oz; }
    g = norm3(grad(x, y, z));
    pos[v * 3] = x; pos[v * 3 + 1] = y; pos[v * 3 + 2] = z;
    nS[v * 3] = g[0]; nS[v * 3 + 1] = g[1]; nS[v * 3 + 2] = g[2];
  }
  // rilievo fine lungo la normale
  for (let v = 0; v < nV; v++) {
    const d = process.env.NOFINE ? 0 : fine(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]);
    pos[v * 3] += nS[v * 3] * d; pos[v * 3 + 1] += nS[v * 3 + 1] * d; pos[v * 3 + 2] += nS[v * 3 + 2] * d;
  }
  const idx = new Uint32Array(I);
  const nrm = vertexNormals(pos, idx);

  // campione trilineare della griglia (per occlusione e spigoli)
  const Gs = (x, y, z) => {
    const fx = (x - X0) / H, fy = (y - Y0) / H, fz = (z - Z0) / H;
    if (fx < 0 || fy < 0 || fz < 0 || fx >= NX - 1 || fy >= NY - 1 || fz >= NZ - 1) return 0.2;
    const i = fx | 0, j = fy | 0, k = fz | 0, u = fx - i, v = fy - j, w = fz - k;
    const b = i + NX * (j + NY * k), sy = NX, sz = NX * NY;
    return lerp(lerp(lerp(G[b], G[b + 1], u), lerp(G[b + sy], G[b + sy + 1], u), v),
                lerp(lerp(G[b + sz], G[b + sz + 1], u), lerp(G[b + sz + sy], G[b + sz + sy + 1], u), v), w);
  };
  // occlusione ambientale: raggi distribuiti come il coseno, marcia nel campo
  const K = 40, DMAX = 0.32;
  const dirs = [];
  for (let q = 0; q < K; q++) {
    const r = Math.sqrt((q + 0.5) / K), a = q * 2.399963;
    dirs.push([r * Math.cos(a), r * Math.sin(a), Math.sqrt(Math.max(0, 1 - r * r))]);
  }
  const ao = new Uint8Array(nV), edge = new Uint8Array(nV);
  const rnd = mulberry32(7);
  for (let v = 0; v < nV; v++) {
    const px = pos[v * 3], py = pos[v * 3 + 1], pz = pos[v * 3 + 2];
    const n = [nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]];
    let tg = Math.abs(n[1]) < 0.9 ? cross(n, [0, 1, 0]) : cross(n, [1, 0, 0]); tg = norm3(tg);
    const bt = cross(n, tg);
    const rot = rnd() * 2 * Math.PI, cr = Math.cos(rot), sr = Math.sin(rot);
    let occ = 0;
    for (let q = 0; q < K; q++) {
      const lx = dirs[q][0] * cr - dirs[q][1] * sr, ly = dirs[q][0] * sr + dirs[q][1] * cr, lz = dirs[q][2];
      const dx = tg[0] * lx + bt[0] * ly + n[0] * lz, dy = tg[1] * lx + bt[1] * ly + n[1] * lz, dz = tg[2] * lx + bt[2] * ly + n[2] * lz;
      let t = 0.010;
      while (t < DMAX) {
        const d = Gs(px + dx * t, py + dy * t, pz + dz * t);
        if (d < 0.0015) { occ += 1 - t / DMAX; break; }
        t += Math.max(d * 0.9, 0.004);
      }
    }
    ao[v] = Math.round(255 * clamp(1 - occ / K, 0, 1));
    // spigoli e creste: laplaciano del campo (positivo dove la superficie è convessa)
    const hh = 0.034;
    const lap = (Gs(px + hh, py, pz) + Gs(px - hh, py, pz) + Gs(px, py + hh, pz) + Gs(px, py - hh, pz)
               + Gs(px, py, pz + hh) + Gs(px, py, pz - hh) - 6 * Gs(px, py, pz)) / (hh * hh);
    edge[v] = Math.round(255 * clamp((lap - 5) / 30, 0, 1));
  }
  // l'occlusione dentro le coppe è rumorosa (pochi raggi escono): la medio sui vicini
  {
    let a = Float32Array.from(ao, v => v / 255), b = new Float32Array(nV), w = new Float32Array(nV);
    for (let it = 0; it < 3; it++) {
      b.set(a); w.fill(1);
      for (let t = 0; t < idx.length; t += 3) {
        const p = idx[t], q = idx[t + 1], r = idx[t + 2];
        b[p] += a[q] + a[r]; b[q] += a[p] + a[r]; b[r] += a[p] + a[q];
        w[p] += 2; w[q] += 2; w[r] += 2;
      }
      for (let v = 0; v < nV; v++) a[v] = b[v] / w[v];
    }
    for (let v = 0; v < nV; v++) ao[v] = Math.round(255 * clamp(a[v], 0, 1));
  }
  const t3 = Date.now();

  // apice e funzione di quota della superficie (per gli uncini e per le etichette)
  const sdfAt = sdf;
  const ySurfAt = (x, z, yHi = 0.62, yLo = 0.0) => {
    let lo = yLo, hi = yHi;
    for (let it = 0; it < 40; it++) { const m = 0.5 * (lo + hi); if (sdfAt(x, m, z) < 0) lo = m; else hi = m; }
    return 0.5 * (lo + hi);
  };
  const yApex = ySurfAt(0, 0);
  let hooks = null;
  if (cfg.apex === 'armato') hooks = buildHooks(sdfAt, ySurfAt);

  console.log(`${species}: griglia ${NX}x${NY}x${NZ} (${exact} valutazioni esatte) ${((t1 - t0) / 1000).toFixed(1)} s, ` +
    `mesh ${nV} vertici / ${idx.length / 3} triangoli ${((t2 - t1) / 1000).toFixed(1)} s, rifinitura e occlusione ${((t3 - t2) / 1000).toFixed(1)} s`);
  return { pos, nrm, ao, edge, idx, yApex, hooks };
}

function vertexNormals(pos, idx) {
  const n = new Float32Array(pos.length);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const q of [a, b, c]) { n[q] += nx; n[q + 1] += ny; n[q + 2] += nz; }
  }
  for (let v = 0; v < n.length; v += 3) {
    const l = Math.hypot(n[v], n[v + 1], n[v + 2]) || 1;
    n[v] /= l; n[v + 1] /= l; n[v + 2] /= l;
  }
  return n;
}

// ------------------------------------------------------------------ uncini
// Uncino tenide: si vede solo la lama, spessa e ricurva, che esce dal margine del
// rostello verso l'esterno e piega all'indietro adagiandosi sulla testa.
// 13 grandi e 13 piccoli alternati (in genere 22–32 in tutto).
function buildHooks(sdf, ySurfAt) {
  const pos = [], nor = [], idx = [];
  const tips = { large: [], small: [] };
  const rnd = mulberry32(5), J = () => 2 * rnd() - 1;
  const NH = 13, M = 14;
  const addHook = (alpha, rho0, L, r0, turn, a0) => {
    const ca = Math.cos(alpha), sa = Math.sin(alpha);
    const y0 = ySurfAt(rho0 * ca, rho0 * sa) - 0.024;   // la base emerge dal tegumento
    const pts = [];
    let rr = rho0, yy = y0;
    const N = 34, ds = L / N;
    for (let k = 0; k <= N; k++) {
      const f = k / N;
      const r = r0 * (Math.pow(Math.max(0, 1 - f), 0.72) * (1 + 0.12 * Math.sin(Math.PI * Math.min(f / 0.4, 1)))) + 0.0007;   // artiglio: base robusta, punta acuta
      // la lama non entra nella testa: se serve la sollevo
      let x = rr * ca, z = rr * sa;
      if (f > 0.22) for (let it = 0; it < 30 && sdf(x, yy, z) < r * 1.05; it++) yy += 0.0015;
      pts.push([x, yy, z, r]);
      const a = a0 - turn * Math.pow(f, 1.15);
      rr += ds * Math.cos(a); yy += ds * Math.sin(a);
    }
    const start = pos.length / 3;
    const B = [-sa, 0, ca];   // perpendicolare al piano meridiano
    for (let k = 0; k < pts.length; k++) {
      const p = pts[k], pa = pts[Math.max(k - 1, 0)], pb = pts[Math.min(k + 1, pts.length - 1)];
      const T = norm3([pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]]);
      const Nn = norm3(cross(B, T));
      for (let m = 0; m < M; m++) {
        const th = 2 * Math.PI * m / M, cn = Math.cos(th), sn = Math.sin(th);
        const fl = 0.62;   // lama compressa lateralmente
        pos.push(p[0] + (Nn[0] * cn + B[0] * sn * fl) * p[3], p[1] + (Nn[1] * cn + B[1] * sn * fl) * p[3], p[2] + (Nn[2] * cn + B[2] * sn * fl) * p[3]);
        const nn = norm3([Nn[0] * cn + B[0] * sn / fl, Nn[1] * cn + B[1] * sn / fl, Nn[2] * cn + B[2] * sn / fl]);
        nor.push(nn[0], nn[1], nn[2]);
      }
    }
    for (let k = 0; k < pts.length - 1; k++) for (let m = 0; m < M; m++) {
      const a = start + k * M + m, b = start + k * M + (m + 1) % M, c2 = a + M, d = b + M;
      idx.push(a, b, c2, b, d, c2);
    }
    const tp = pts[Math.round(pts.length * 0.8)];
    return [tp[0], tp[1], tp[2]];
  };
  for (let k = 0; k < NH; k++) {
    const aL = 2 * Math.PI * k / NH + 0.02 * J(), aS = aL + Math.PI / NH + 0.02 * J();
    tips.large.push(addHook(aL, 0.198 + 0.004 * J(), 0.140 * (1 + 0.05 * J()), 0.0235, 1.65 + 0.12 * J(), 0.22 + 0.06 * J()));
    tips.small.push(addHook(aS, 0.214 + 0.004 * J(), 0.096 * (1 + 0.06 * J()), 0.0185, 1.55 + 0.12 * J(), 0.16 + 0.06 * J()));
  }
  return { pos: new Float32Array(pos), nrm: new Float32Array(nor), idx: new Uint32Array(idx), tips };
}

// ------------------------------------------------------------------ salvataggio
function save(species, m, outdir) {
  const parts = [];
  let len = 0;
  const add = arr => { parts.push(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength)); len += arr.byteLength; };
  const align = () => { const p = (4 - (len % 4)) % 4; if (p) { parts.push(Buffer.alloc(p)); len += p; } return p; };
  // normali quantizzate a 16 bit
  const q16 = a => Int16Array.from(a, v => Math.round(clamp(v, -1, 1) * 32767));
  add(m.pos); add(q16(m.nrm)); add(m.ao); add(m.edge);
  const pad = align();
  add(m.idx);
  const info = { nV: m.pos.length / 3, nI: m.idx.length, pad, yApex: m.yApex };
  if (m.hooks) {
    add(m.hooks.pos); add(q16(m.hooks.nrm));
    const pad2 = align();
    add(m.hooks.idx);
    Object.assign(info, { hV: m.hooks.pos.length / 3, hI: m.hooks.idx.length, pad2, tips: m.hooks.tips });
  }
  fs.writeFileSync(path.join(outdir, `${species}.bin.gz`), zlib.gzipSync(Buffer.concat(parts), { level: 9 }));
  return info;
}

const outdir = path.join(__dirname, 'mesh');
fs.mkdirSync(outdir, { recursive: true });
const infoFile = path.join(outdir, 'info.json');
const info = fs.existsSync(infoFile) ? JSON.parse(fs.readFileSync(infoFile, 'utf8')) : {};
const list = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(CFG);
for (const sp of list) info[sp] = save(sp, buildMesh(sp), outdir);
fs.writeFileSync(infoFile, JSON.stringify(info));
console.log('scritto', outdir);
