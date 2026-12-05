// Disposizione 3D della linea mediana del verme.
//
//  * tratto anteriore "libero" (collo + proglottidi giovani): sale dal groviglio
//    verso l'alto e termina con lo scolice; la sua forma animata si ottiene
//    ruotando le tangenti e integrando, così la lunghezza resta esatta;
//  * resto dello strobilo: un groviglio appiattito di anse, ottenuto con un
//    cammino casuale persistente rilassato (repulsione fra anse, vincoli di
//    lunghezza, rigidezza a flessione, confinamento in un ellissoide).
// Unità: mm. Asse z verso l'alto.

import { v3, gauss, makeNoise1D, smoothstep, clamp } from './util.js';
import { widthAt } from './table.js';

export const PILE_AXES = [150, 105, 30];
const H_NODE = 3.0;              // passo dei nodi del groviglio (mm)

// ---------------------------------------------------------------- tratto libero
function bezier(p0, p1, p2, p3, t) {
  const u = 1 - t;
  const a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
  return [a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
    a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
    a * p0[2] + b * p1[2] + c * p2[2] + d * p3[2]];
}

// Frame che minimizza la torsione (doppia riflessione, Wang et al. 2008)
function rmfStep(x0, t0, r0, x1, t1) {
  const v1 = v3.sub(x1, x0);
  const c1 = v3.dot(v1, v1);
  if (c1 < 1e-20) return r0;
  const rL = v3.sub(r0, v3.mul(v1, 2 / c1 * v3.dot(v1, r0)));
  const tL = v3.sub(t0, v3.mul(v1, 2 / c1 * v3.dot(v1, t0)));
  const v2 = v3.sub(t1, tL);
  const c2 = v3.dot(v2, v2);
  if (c2 < 1e-20) return v3.norm(rL);
  return v3.norm(v3.sub(rL, v3.mul(v2, 2 / c2 * v3.dot(v2, rL))));
}

export function buildLayout(T, rnd) {
  const S = T.S;

  // --- punti chiave del tratto libero (testa in alto, attacco al groviglio Q)
  const Q = [-6, 8, 24];
  const TQ = v3.norm([0.85, 0.45, -0.18]);     // direzione posteriore all'ingresso nel groviglio
  const Hd = [38, -46, 118];                    // posizione di riposo dello scolice
  const TH = v3.norm([0.18, 0.12, -1]);         // tangente (posteriore) alla testa
  const L0 = v3.len(v3.sub(Hd, Q));
  const P1 = v3.add(Hd, v3.mul(TH, L0 * 0.55));
  const P2 = v3.sub(Q, v3.mul(TQ, L0 * 0.45));

  // campionamento fine e riparametrizzazione per lunghezza d'arco
  const NB = 4000;
  const bp = [], cum = new Float64Array(NB + 1);
  for (let k = 0; k <= NB; k++) bp.push(bezier(Hd, P1, P2, Q, k / NB));
  for (let k = 1; k <= NB; k++) cum[k] = cum[k - 1] + v3.len(v3.sub(bp[k], bp[k - 1]));
  const S_FREE = cum[NB];
  const DSF = 0.25;
  const NF = Math.ceil(S_FREE / DSF) + 1;
  const freeP = [];
  {
    let j = 0;
    for (let k = 0; k < NF; k++) {
      const s = Math.min(S_FREE, k * DSF);
      while (j < NB - 1 && cum[j + 1] < s) j++;
      const t = (s - cum[j]) / Math.max(1e-9, cum[j + 1] - cum[j]);
      freeP.push(v3.lerp(bp[j], bp[j + 1], t));
    }
  }
  const freeT = freeP.map((_, k) => {
    const a = freeP[Math.max(0, k - 1)], b = freeP[Math.min(NF - 1, k + 1)];
    return v3.norm(v3.sub(b, a));
  });

  // --- groviglio: nodi a passo costante da Q in poi
  const M = Math.ceil((S + 25 - S_FREE) / H_NODE) + 1;
  const P = new Float64Array(M * 3);
  const Wn = new Float64Array(M);              // larghezza locale (per la repulsione)
  for (let k = 0; k < M; k++) {
    const s = S_FREE + k * H_NODE;
    Wn[k] = s < S ? widthAt(clamp((s - T.s0[0]) / (S - T.s0[0]), 0, 1)) : 5.5;
  }
  // cammino casuale persistente dentro l'ellissoide appiattito
  {
    let p = Q.slice(), d = TQ.slice();
    const [A, B, C] = PILE_AXES;
    for (let k = 0; k < M; k++) {
      P[3 * k] = p[0]; P[3 * k + 1] = p[1]; P[3 * k + 2] = p[2];
      const r2 = (p[0] / A) ** 2 + (p[1] / B) ** 2 + (p[2] / C) ** 2;
      let nd = [d[0] + 0.30 * gauss(rnd), d[1] + 0.30 * gauss(rnd), d[2] + 0.12 * gauss(rnd)];
      nd[2] -= 0.25 * d[2];                       // tende a restare orizzontale
      if (r2 > 0.55) {                              // rientra verso il centro
        const g = 0.5 * (r2 - 0.55);
        nd = v3.sub(nd, v3.mul([p[0] / (A * A) * A, p[1] / (B * B) * A, p[2] / (C * C) * A], g));
      }
      d = v3.norm(nd);
      if (k < 3) d = TQ.slice();
      p = v3.add(p, v3.mul(d, H_NODE));
    }
  }

  // ostacoli fissi: il tratto libero vicino al groviglio
  const obst = [];
  for (let k = 0; k < NF; k += 8) {
    const s = k * DSF;
    if (s > S_FREE - 90) obst.push(freeP[k]);
  }

  relaxPile(P, Wn, M, obst, rnd);

  // --- frame di riferimento del groviglio: nastro tendenzialmente "disteso"
  //     (larghezza orizzontale) con torsioni lente e qualche mezzo giro
  const Tn = new Float64Array(M * 3), Bn = new Float64Array(M * 3);
  for (let k = 0; k < M; k++) {
    const a = Math.max(0, k - 1), b = Math.min(M - 1, k + 1);
    const t = v3.norm([P[3 * b] - P[3 * a], P[3 * b + 1] - P[3 * a + 1], P[3 * b + 2] - P[3 * a + 2]]);
    Tn[3 * k] = t[0]; Tn[3 * k + 1] = t[1]; Tn[3 * k + 2] = t[2];
  }
  const twistN = makeNoise1D(rnd);
  // posizioni dei mezzi giri lungo il corpo
  const flips = [];
  for (let s = S_FREE + 180; s < S - 100; s += 250 + rnd() * 380) flips.push([s, rnd() < 0.5 ? -1 : 1]);
  const twistAt = (s) => {
    let a = 0.32 * twistN(s / 70);
    for (const [sf, dir] of flips) a += dir * Math.PI * smoothstep(sf - 25, sf + 25, s);
    return a;
  };
  {
    let prev = null;
    for (let k = 0; k < M; k++) {
      const t = [Tn[3 * k], Tn[3 * k + 1], Tn[3 * k + 2]];
      let flat = v3.cross([0, 0, 1], t);
      const fl = v3.len(flat);
      flat = fl > 1e-6 ? v3.mul(flat, 1 / fl) : [1, 0, 0];
      let bb;
      if (prev) {
        const pp = v3.norm(v3.sub(prev, v3.mul(t, v3.dot(prev, t))));
        if (v3.dot(flat, pp) < 0) flat = v3.mul(flat, -1);
        const wgt = 0.35 * smoothstep(0.15, 0.6, fl);
        bb = v3.norm(v3.lerp(pp, flat, wgt));
      } else bb = flat;
      prev = bb;
      Bn[3 * k] = bb[0]; Bn[3 * k + 1] = bb[1]; Bn[3 * k + 2] = bb[2];
    }
    // applica la torsione programmata attorno alla tangente
    for (let k = 0; k < M; k++) {
      const s = S_FREE + k * H_NODE;
      const t = [Tn[3 * k], Tn[3 * k + 1], Tn[3 * k + 2]];
      const bb = v3.rot([Bn[3 * k], Bn[3 * k + 1], Bn[3 * k + 2]], t, twistAt(s));
      Bn[3 * k] = bb[0]; Bn[3 * k + 1] = bb[1]; Bn[3 * k + 2] = bb[2];
    }
  }

  // --- frame di base del tratto libero: RMF da Q verso la testa, poi torsione lenta
  const freeB = new Array(NF), freeN = new Array(NF);
  {
    let r = [Bn[0], Bn[1], Bn[2]];
    // allinea il primo frame alla tangente del tratto libero in Q
    const tq = freeT[NF - 1];
    r = v3.norm(v3.sub(r, v3.mul(tq, v3.dot(r, tq))));
    freeB[NF - 1] = r;
    for (let k = NF - 2; k >= 0; k--) {
      r = rmfStep(freeP[k + 1], freeT[k + 1], r, freeP[k], freeT[k]);
      freeB[k] = r;
    }
    for (let k = 0; k < NF; k++) {
      const s = Math.min(S_FREE, k * DSF);
      const tw = 0.9 * Math.PI * Math.max(0, 1 - s / S_FREE) ** 1.3;   // ~mezzo giro lungo il tratto sottile
      freeB[k] = v3.rot(freeB[k], freeT[k], tw);
      freeN[k] = v3.cross(freeT[k], freeB[k]);
    }
  }

  let cx = 0, cy = 0, cz = 0;
  for (let k = 0; k < M; k++) { cx += P[3 * k]; cy += P[3 * k + 1]; cz += P[3 * k + 2]; }
  const center = [cx / M, cy / M, cz / M];

  return {
    S, S_FREE, Q, TQ, head: Hd,
    free: { P: freeP, T: freeT, B: freeB, N: freeN, ds: DSF, n: NF },
    pile: { P, T: Tn, B: Bn, W: Wn, M, h: H_NODE },
    center,
  };
}

// ---------------------------------------------------------------- rilassamento
function relaxPile(P, Wn, M, obst, rnd) {
  const [A, B, C] = PILE_AXES;
  const MARGIN = 2.6;
  const CELL = 10;
  const ITER = 520;
  const pinned = 3;
  const tmp = new Float64Array(M * 3);
  const head = new Map();
  const next = new Int32Array(M);
  const key = (ix, iy, iz) => ((ix + 512) * 1024 + (iy + 512)) * 1024 + (iz + 512);

  for (let it = 0; it < ITER; it++) {
    const late = it / ITER;
    // 1) repulsione fra anse non adiacenti (griglia spaziale)
    head.clear();
    for (let k = 0; k < M; k++) {
      const kk = key(Math.floor(P[3 * k] / CELL), Math.floor(P[3 * k + 1] / CELL), Math.floor(P[3 * k + 2] / CELL));
      next[k] = head.has(kk) ? head.get(kk) : -1;
      head.set(kk, k);
    }
    for (let j = 0; j < M; j++) {
      const ix = Math.floor(P[3 * j] / CELL), iy = Math.floor(P[3 * j + 1] / CELL), iz = Math.floor(P[3 * j + 2] / CELL);
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
        let k = head.get(key(ix + dx, iy + dy, iz + dz));
        while (k !== undefined && k !== -1) {
          if (k > j) {
            const D = 0.5 * (Wn[j] + Wn[k]) + MARGIN;
            const chain = (k - j) * 3.0;
            if (chain > D * 1.6) {
              let ex = P[3 * k] - P[3 * j], ey = P[3 * k + 1] - P[3 * j + 1], ez = P[3 * k + 2] - P[3 * j + 2];
              let d2 = ex * ex + ey * ey + ez * ez;
              if (d2 < D * D) {
                let d = Math.sqrt(d2);
                if (d < 1e-6) { ex = rnd() - 0.5; ey = rnd() - 0.5; ez = rnd() - 0.5; d = Math.hypot(ex, ey, ez); }
                const push = 0.5 * (D - d) / d * 0.8;
                // le anse si separano preferibilmente in verticale (si sovrappongono)
                const vz = 1.0 + 0.6 * (1 - late);
                if (j >= pinned) { P[3 * j] -= ex * push; P[3 * j + 1] -= ey * push; P[3 * j + 2] -= ez * push * vz; }
                if (k >= pinned) { P[3 * k] += ex * push; P[3 * k + 1] += ey * push; P[3 * k + 2] += ez * push * vz; }
              }
            }
          }
          k = next[k];
        }
      }
    }
    // 2) ostacoli fissi (tratto libero vicino a Q)
    for (let j = pinned; j < M; j++) {
      for (const o of obst) {
        const ex = P[3 * j] - o[0], ey = P[3 * j + 1] - o[1], ez = P[3 * j + 2] - o[2];
        const d2 = ex * ex + ey * ey + ez * ez;
        const D = 0.5 * Wn[j] + 2 + MARGIN;
        if (d2 < D * D && d2 > 1e-9) {
          const d = Math.sqrt(d2), push = (D - d) / d;
          P[3 * j] += ex * push; P[3 * j + 1] += ey * push; P[3 * j + 2] += ez * push;
        }
      }
    }
    // 3) confinamento morbido nell'ellissoide appiattito
    for (let j = pinned; j < M; j++) {
      const x = P[3 * j] / A, y = P[3 * j + 1] / B, z = P[3 * j + 2] / C;
      const r2 = x * x + y * y + z * z;
      if (r2 > 1) {
        const f = 1 - 0.15 * (1 - 1 / Math.sqrt(r2));
        P[3 * j] *= f; P[3 * j + 1] *= f; P[3 * j + 2] *= f;
      }
    }
    // 4) rigidezza a flessione (laplaciano)
    const beta = 0.12;
    tmp.set(P);
    for (let j = Math.max(1, pinned); j < M - 1; j++) {
      for (let c = 0; c < 3; c++) {
        const avg = 0.5 * (tmp[3 * (j - 1) + c] + tmp[3 * (j + 1) + c]);
        P[3 * j + c] += beta * (avg - tmp[3 * j + c]);
      }
    }
    // 5) vincoli di lunghezza
    for (let pass = 0; pass < 4; pass++) {
      for (let j = 0; j < M - 1; j++) {
        const k = j + 1;
        const ex = P[3 * k] - P[3 * j], ey = P[3 * k + 1] - P[3 * j + 1], ez = P[3 * k + 2] - P[3 * j + 2];
        const d = Math.hypot(ex, ey, ez) || 1e-9;
        const corr = (d - H_NODE) / d;
        const wj = j < pinned ? 0 : 0.5, wk = k < pinned ? 0 : 0.5;
        const ws = wj + wk || 1;
        P[3 * j] += ex * corr * wj / ws; P[3 * j + 1] += ey * corr * wj / ws; P[3 * j + 2] += ez * corr * wj / ws;
        P[3 * k] -= ex * corr * wk / ws; P[3 * k + 1] -= ey * corr * wk / ws; P[3 * k + 2] -= ez * corr * wk / ws;
      }
    }
  }
}

// misura la sovrapposizione residua (diagnostica)
export function pileOverlap(L) {
  const { P, W, M } = L.pile;
  let worst = 0, count = 0;
  for (let j = 0; j < M; j++) for (let k = j + 1; k < M; k++) {
    const D = 0.5 * (W[j] + W[k]) + 0.5;
    if ((k - j) * 3.0 <= D * 1.6) continue;
    const d = Math.hypot(P[3 * k] - P[3 * j], P[3 * k + 1] - P[3 * j + 1], P[3 * k + 2] - P[3 * j + 2]);
    if (d < D) { count++; worst = Math.max(worst, D - d); }
  }
  return { count, worst };
}
