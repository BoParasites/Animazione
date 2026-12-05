// Tabella delle proglottidi: dimensioni dal collo all'estremità posteriore.
//
// Valori indicativi per Taenia solium adulta (mm):
//   - lunghezza totale 2–7 m (CDC DPDx); qui ~3,5 m
//   - ~1000 proglottidi o meno; qui 900
//   - immature più larghe che lunghe, mature circa quadrate,
//     gravide più lunghe che larghe (~12 × 5–6 mm)
//   - pori genitali laterali, alternati in modo irregolare
//   - utero delle gravide con 7–13 rami laterali per lato
// Le curve sono interpolazioni morbide fra questi riferimenti, non misure.

import { smoothstep, keyed } from './util.js';

export const N_PROG = 900;
export const NECK_LEN = 3.5;            // collo non segmentato (indicativo)
export const NECK_HW = 0.23;            // semilarghezza del collo
export const NECK_HT = 0.17;            // semispessore del collo

export function widthAt(x) {
  return 0.48 + (6.3 - 0.48) * Math.pow(smoothstep(0.0, 0.66, x), 0.9) - 0.8 * smoothstep(0.74, 1.0, x);
}

export function aspectAt(x) {
  return keyed([[0, 0.10], [0.25, 0.22], [0.5, 0.42], [0.66, 0.75], [0.78, 1.15], [0.88, 1.75], [1.0, 2.2]], x);
}

export function thicknessAt(w, x) {
  // sezione appiattita; le gravide un po' più spesse per l'utero pieno di uova
  return 0.26 + 0.165 * w + 0.12 * smoothstep(0.8, 1.0, x);
}

export function buildTable(rnd) {
  const N = N_PROG;
  const T = {
    N,
    x: new Float64Array(N), l: new Float64Array(N), w: new Float64Array(N), th: new Float64Array(N),
    s0: new Float64Array(N + 1),
    poreSide: new Int8Array(N), poreU: new Float64Array(N), poreAmp: new Float64Array(N),
    groove: new Float64Array(N), seed: new Float64Array(N), nBr: new Uint8Array(N),
  };
  let s = NECK_LEN;
  let side = 1;
  for (let i = 0; i < N; i++) {
    const x = i / (N - 1);
    const w0 = widthAt(x);
    const w = w0 * (1 + 0.035 * (rnd() - 0.5));
    const l = aspectAt(x) * w0 * (1 + 0.10 * (rnd() - 0.5));
    T.x[i] = x; T.w[i] = w; T.l[i] = l; T.th[i] = thicknessAt(w, x);
    T.s0[i] = s; s += l;
    // alternanza irregolare del lato del poro genitale
    if (rnd() < 0.66) side = -side;
    T.poreSide[i] = side;
    T.poreU[i] = 0.5 + (rnd() - 0.5) * 0.07;
    T.poreAmp[i] = smoothstep(0.28, 0.5, x);
    // la segmentazione compare gradualmente dietro al collo (zona germinativa)
    T.groove[i] = smoothstep(0.0, 0.035, x) * (0.45 + 0.55 * smoothstep(0.0, 0.35, x));
    T.seed[i] = rnd();
    T.nBr[i] = 7 + Math.floor(rnd() * 7);   // 7–13 rami uterini laterali per lato
  }
  T.s0[N] = s;
  T.S = s;
  return T;
}

// indice della proglottide che contiene l'ascissa s (ricerca binaria su s0)
export function progAt(T, s) {
  let lo = 0, hi = T.N - 1;
  if (s < T.s0[0]) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (T.s0[mid] <= s) lo = mid; else hi = mid - 1;
  }
  return lo;
}
