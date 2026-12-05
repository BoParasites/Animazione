// Strobilo: collo + proglottidi come un unico nastro deformabile.
//
// Ogni proglottide è campionata con anelli di sezione (superellisse appiattita).
// Profilo longitudinale "craspedoto": il margine posteriore di ogni proglottide
// è più largo e sporge sulla successiva, con un solco alla giunzione.
// Il poro genitale è una piccola papilla sul margine laterale, a metà circa.
// Le posizioni sono ricalcolate a ogni fotogramma sulla CPU.

import * as THREE from 'three';
import { NECK_LEN, NECK_HW, NECK_HT } from './table.js';
import { smoothstep, piecewise } from './util.js';

const K = 32;                        // vertici per anello
const U_RINGS = [0, 0.02, 0.06, 0.13, 0.24, 0.36, 0.45, 0.51, 0.57, 0.65, 0.76, 0.86, 0.925, 0.965, 0.988];
const N_NECK = 52;
const S_NECK0 = -0.30;               // il nastro comincia dentro lo scolice
export const S_STRAIGHT = 1.0;       // primo tratto rigido, allineato allo scolice

// profilo longitudinale (0 = solco della giunzione, 1 = pieno)
const PROFILE = [[0, 0], [0.02, 0.2], [0.06, 0.4], [0.13, 0.56], [0.24, 0.69], [0.36, 0.77], [0.5, 0.84],
  [0.65, 0.9], [0.8, 0.945], [0.9, 0.978], [0.95, 0.993], [0.975, 0.99], [0.99, 0.95], [1.0, 0.0]];

export function createStrobila(T, L) {
  const N = T.N;
  // ------------------------------------------------ anelli statici
  const ringProg = [], ringU = [];
  for (let k = 0; k < N_NECK; k++) { ringProg.push(-1); ringU.push(S_NECK0 + (NECK_LEN - S_NECK0) * k / N_NECK); }
  for (let i = 0; i < N; i++) for (const u of U_RINGS) { ringProg.push(i); ringU.push(u); }
  // estremità posteriore arrotondata
  for (const [u] of [[1.0], [1.006], [1.011], [1.014]]) { ringProg.push(N - 1); ringU.push(u); }
  const R = ringProg.length;
  const capScale = { 1.0: 0.93, 1.006: 0.78, 1.011: 0.48, 1.014: 0.0 };

  const nV = R * K;
  const ux = new Float32Array(nV), uy = new Float32Array(nV);
  const pos = new Float32Array(nV * 3), nor = new Float32Array(nV * 3);
  const aUV = new Float32Array(nV * 2), aInfo = new Float32Array(nV * 4), aExtra = new Float32Array(nV * 3);
  const aRest = new Float32Array(nV * 3);   // coordinate materiali statiche (per la grana)
  const ringHW = new Float32Array(R), ringHT = new Float32Array(R);   // semiassi nominali (senza contrazione)

  for (let r = 0; r < R; r++) {
    const i = ringProg[r], u = ringU[r];
    let e, pw, pt, hw, ht, groove = 0, pore = 0, poreSide = 0, ao = 1;
    if (i < 0) {
      // collo: quasi ellittico; dentro il moncone dello scolice resta un poco più sottile
      const s = u;
      const k = 0.955 + 0.045 * smoothstep(0.75, 1.4, s);
      // allargamento graduale verso la prima proglottide
      const kk = 1 + 0.04 * smoothstep(NECK_LEN - 1.2, NECK_LEN, s);
      e = 2.0; pw = k * kk; pt = k * kk; hw = NECK_HW; ht = NECK_HT;
    } else {
      const x = T.x[i];
      e = 2.0 + 0.22 * smoothstep(0.05, 0.5, x);
      groove = T.groove[i];
      let prof;
      if (u <= 1) prof = piecewise(PROFILE, u);
      else prof = 1;
      pw = 1 - 0.11 * groove * (1 - prof);
      pt = 1 - 0.15 * groove * (1 - prof);
      if (u > 1) { pw = pt = capScale[u]; }
      hw = T.w[i] * 0.5; ht = T.th[i] * 0.5;
      if (u <= 1) {
        pore = T.poreAmp[i] * 0.10 * Math.exp(-(((u - T.poreU[i]) / 0.05) ** 2));
        poreSide = T.poreSide[i];
      }
      ao = 1 - 0.3 * groove * (Math.exp(-u / 0.035) + 0.5 * Math.exp(-Math.max(0, 1 - u) / 0.015));
    }
    ringHW[r] = hw; ringHT[r] = ht;
    for (let j = 0; j < K; j++) {
      const th = (j / K) * Math.PI * 2;
      const c = Math.cos(th), s = Math.sin(th);
      let x = Math.sign(c) * Math.pow(Math.abs(c), 2 / e) * pw;
      const y = Math.sign(s) * Math.pow(Math.abs(s), 2 / e) * pt;
      if (pore > 0 && Math.sign(c) === poreSide) x += Math.sign(c) * pore * Math.pow(Math.abs(c), 6);
      const idx = r * K + j;
      ux[idx] = x; uy[idx] = y;
      aRest[3 * idx] = i < 0 ? u : T.s0[i] + Math.min(u, 1.02) * T.l[i];
      aRest[3 * idx + 1] = x * hw; aRest[3 * idx + 2] = y * ht;
      const v = Math.sign(c) * Math.pow(Math.abs(c), 2 / e);           // -1..1 sulla larghezza
      aUV[2 * idx] = i < 0 ? 0 : Math.min(u, 1); aUV[2 * idx + 1] = v;
      if (i < 0) {
        aInfo[4 * idx] = -0.02; aInfo[4 * idx + 1] = 0; aInfo[4 * idx + 2] = 0; aInfo[4 * idx + 3] = 1;
      } else {
        aInfo[4 * idx] = T.x[i]; aInfo[4 * idx + 1] = T.seed[i]; aInfo[4 * idx + 2] = T.nBr[i];
        aInfo[4 * idx + 3] = T.l[i] / (0.5 * T.w[i]);
      }
      // spessore locale attraversato dalla luce -> traslucenza
      const localT = 2 * ht * pt * Math.pow(Math.max(0, 1 - Math.pow(Math.abs(v), e)), 1 / e);
      aExtra[3 * idx] = Math.exp(-localT / 0.32);
      aExtra[3 * idx + 1] = ao;
      aExtra[3 * idx + 2] = i < 0 ? 0 : T.poreSide[i] * T.poreU[i];
    }
  }

  // ------------------------------------------------ indici
  const index = new Uint32Array((R - 1) * K * 6);
  {
    let q = 0;
    for (let r = 0; r < R - 1; r++) {
      for (let j = 0; j < K; j++) {
        const a = r * K + j, b = r * K + ((j + 1) % K), c = (r + 1) * K + j, d = (r + 1) * K + ((j + 1) % K);
        index[q++] = a; index[q++] = b; index[q++] = c;
        index[q++] = b; index[q++] = d; index[q++] = c;
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage);
  const norAttr = new THREE.BufferAttribute(nor, 3).setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', posAttr);
  geo.setAttribute('normal', norAttr);
  geo.setAttribute('aUV', new THREE.BufferAttribute(aUV, 2));
  geo.setAttribute('aInfo', new THREE.BufferAttribute(aInfo, 4));
  geo.setAttribute('aExtra', new THREE.BufferAttribute(aExtra, 3));
  geo.setAttribute('aRest', new THREE.BufferAttribute(aRest, 3));
  geo.setIndex(new THREE.BufferAttribute(index, 1));

  // ------------------------------------------------ stato dinamico
  const cfac = new Float64Array(N), sStart = new Float64Array(N + 1);
  const ringS = new Float64Array(R);
  const C = new Float64Array(R * 3), Tg = new Float64Array(R * 3), Bf = new Float64Array(R * 3), Nf = new Float64Array(R * 3);
  const ringA = new Float64Array(R), ringB = new Float64Array(R);

  const F = L.free, Pl = L.pile;
  const S_FREE = L.S_FREE;

  // interpolazione dei frame di base del tratto libero
  function freeBase(s, out) {
    const f = Math.min(F.n - 1.000001, Math.max(0, s / F.ds));
    const k = Math.floor(f), t = f - k;
    const T0 = F.T[k], T1 = F.T[k + 1], B0 = F.B[k], B1 = F.B[k + 1], N0 = F.N[k], N1 = F.N[k + 1];
    for (let c = 0; c < 3; c++) {
      out[c] = T0[c] + (T1[c] - T0[c]) * t;
      out[3 + c] = B0[c] + (B1[c] - B0[c]) * t;
      out[6 + c] = N0[c] + (N1[c] - N0[c]) * t;
    }
  }

  // Catmull-Rom sui nodi del groviglio
  function pileAt(s, out) {
    const P = Pl.P, M = Pl.M;
    const f = Math.min(M - 1.000001, Math.max(0, (s - S_FREE) / Pl.h));
    const k = Math.floor(f), t = f - k;
    const i0 = Math.max(0, k - 1), i1 = k, i2 = Math.min(M - 1, k + 1), i3 = Math.min(M - 1, k + 2);
    const t2 = t * t, t3 = t2 * t;
    for (let c = 0; c < 3; c++) {
      let p0 = P[3 * i0 + c];
      const p1 = P[3 * i1 + c], p2 = P[3 * i2 + c], p3 = P[3 * i3 + c];
      if (k === 0) p0 = p1 - L.TQ[c] * Pl.h;
      out[c] = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
      out[3 + c] = Pl.B[3 * i1 + c] + (Pl.B[3 * i2 + c] - Pl.B[3 * i1 + c]) * t;
      out[6 + c] = Pl.T[3 * i1 + c] + (Pl.T[3 * i2 + c] - Pl.T[3 * i1 + c]) * t;
    }
  }

  const tmp9 = new Float64Array(9);
  const head = { pos: new THREE.Vector3(), x: new THREE.Vector3(), y: new THREE.Vector3(), z: new THREE.Vector3() };

  // angoli di flessione del tratto libero (direzione N0 e B0)
  function bendAngles(s, t, out) {
    const a = 0.24 * Math.pow(Math.max(0, 1 - s / S_FREE), 1.2) * smoothstep(0, 28, S_FREE - s);
    const pa = 0.55 * Math.sin(2 * Math.PI * (s / 70 - t / 9.0) + 0.4) + 0.35 * Math.sin(2 * Math.PI * (s / 31 + t / 6.5) + 2.1);
    const pb = 0.5 * Math.sin(2 * Math.PI * (s / 63 - t / 10.5) + 1.7) + 0.3 * Math.sin(2 * Math.PI * (s / 27 + t / 7.3) + 0.3);
    const hz = Math.exp(-Math.max(0, s) / 5.0);
    out[0] = a * pa + 0.20 * hz * Math.sin(2 * Math.PI * t / 5.2 + 0.5);
    out[1] = a * pb + 0.17 * hz * Math.sin(2 * Math.PI * t / 6.7 + 1.9);
  }
  const ang = [0, 0];

  function update(t) {
    // --- contrazioni: onde che percorrono lo strobilo
    let s = NECK_LEN;
    for (let i = 0; i < N; i++) {
      const sm = T.s0[i] + 0.5 * T.l[i];
      const amp = 0.07 * smoothstep(0.05, 0.3, T.x[i]);
      cfac[i] = 1 + amp * Math.sin(2 * Math.PI * (sm / 60 - t / 4.2));
      sStart[i] = s;
      s += T.l[i] * cfac[i];
    }
    sStart[N] = s;
    for (let r = 0; r < R; r++) {
      const i = ringProg[r];
      if (i < 0) { ringS[r] = ringU[r]; ringA[r] = ringHW[r]; ringB[r] = ringHT[r]; continue; }
      ringS[r] = sStart[i] + ringU[r] * T.l[i] * cfac[i];
      const wf = 1 / Math.sqrt(cfac[i]);
      ringA[r] = ringHW[r] * wf; ringB[r] = ringHT[r] * wf;
    }

    // --- tratto libero: integra le tangenti ruotate partendo da Q
    // primo anello con s >= S_FREE
    let rJ = 0;
    while (rJ < R && ringS[rJ] < S_FREE) rJ++;
    let px = L.Q[0], py = L.Q[1], pz = L.Q[2];
    let prevS = S_FREE;
    freeBase(S_FREE, tmp9);
    let ptx = tmp9[0], pty = tmp9[1], ptz = tmp9[2];
    let tStraight = null;
    for (let r = rJ - 1; r >= 0; r--) {
      const sr = Math.max(ringS[r], S_STRAIGHT);
      let tx, ty, tz;
      if (ringS[r] < S_STRAIGHT && tStraight) { tx = tStraight[0]; ty = tStraight[1]; tz = tStraight[2]; }
      else {
        freeBase(sr, tmp9);
        bendAngles(sr, t, ang);
        tx = tmp9[0] + ang[1] * tmp9[3] - ang[0] * tmp9[6];
        ty = tmp9[1] + ang[1] * tmp9[4] - ang[0] * tmp9[7];
        tz = tmp9[2] + ang[1] * tmp9[5] - ang[0] * tmp9[8];
        const il = 1 / Math.hypot(tx, ty, tz); tx *= il; ty *= il; tz *= il;
        if (ringS[r] < S_STRAIGHT) tStraight = [tx, ty, tz];
      }
      const ds = prevS - ringS[r];
      px -= ds * 0.5 * (tx + ptx); py -= ds * 0.5 * (ty + pty); pz -= ds * 0.5 * (tz + ptz);
      C[3 * r] = px; C[3 * r + 1] = py; C[3 * r + 2] = pz;
      Tg[3 * r] = tx; Tg[3 * r + 1] = ty; Tg[3 * r + 2] = tz;
      // frame: B di base ri-ortogonalizzato sulla tangente animata
      let bx = tmp9[3], by = tmp9[4], bz = tmp9[5];
      if (ringS[r] < S_STRAIGHT) { bx = Bf[3 * (r + 1)]; by = Bf[3 * (r + 1) + 1]; bz = Bf[3 * (r + 1) + 2]; }
      const d = bx * tx + by * ty + bz * tz;
      bx -= d * tx; by -= d * ty; bz -= d * tz;
      const bl = 1 / Math.hypot(bx, by, bz); bx *= bl; by *= bl; bz *= bl;
      Bf[3 * r] = bx; Bf[3 * r + 1] = by; Bf[3 * r + 2] = bz;
      Nf[3 * r] = ty * bz - tz * by; Nf[3 * r + 1] = tz * bx - tx * bz; Nf[3 * r + 2] = tx * by - ty * bx;
      ptx = tx; pty = ty; ptz = tz; prevS = ringS[r];
    }

    // --- groviglio: curva di base + piccole ondulazioni
    for (let r = rJ; r < R; r++) {
      const sr = ringS[r];
      pileAt(sr, tmp9);
      const fade = smoothstep(0, 30, sr - S_FREE);
      const d1 = fade * (0.55 * Math.sin(2 * Math.PI * (sr / 55 - t / 7.0)) + 0.3 * Math.sin(2 * Math.PI * (sr / 31 + t / 5.3) + 1.3));
      // normale "di base" approssimata: T x B
      const tx0 = tmp9[6], ty0 = tmp9[7], tz0 = tmp9[8];
      const bx0 = tmp9[3], by0 = tmp9[4], bz0 = tmp9[5];
      const nx0 = ty0 * bz0 - tz0 * by0, ny0 = tz0 * bx0 - tx0 * bz0, nz0 = tx0 * by0 - ty0 * bx0;
      const d2 = fade * (0.6 * Math.sin(2 * Math.PI * (sr / 47 - t / 6.1) + 0.7) + 0.25 * Math.sin(2 * Math.PI * (sr / 23 + t / 4.4)));
      C[3 * r] = tmp9[0] + bx0 * d1 + nx0 * d2;
      C[3 * r + 1] = tmp9[1] + by0 * d1 + ny0 * d2;
      C[3 * r + 2] = tmp9[2] + bz0 * d1 + nz0 * d2;
      Bf[3 * r] = bx0; Bf[3 * r + 1] = by0; Bf[3 * r + 2] = bz0;
    }
    for (let r = rJ; r < R; r++) {
      const a = Math.max(rJ - 1, r - 1), b = Math.min(R - 1, r + 1);
      let tx = C[3 * b] - C[3 * a], ty = C[3 * b + 1] - C[3 * a + 1], tz = C[3 * b + 2] - C[3 * a + 2];
      const il = 1 / (Math.hypot(tx, ty, tz) || 1); tx *= il; ty *= il; tz *= il;
      Tg[3 * r] = tx; Tg[3 * r + 1] = ty; Tg[3 * r + 2] = tz;
      let bx = Bf[3 * r], by = Bf[3 * r + 1], bz = Bf[3 * r + 2];
      const d = bx * tx + by * ty + bz * tz;
      bx -= d * tx; by -= d * ty; bz -= d * tz;
      const bl = 1 / (Math.hypot(bx, by, bz) || 1); bx *= bl; by *= bl; bz *= bl;
      Bf[3 * r] = bx; Bf[3 * r + 1] = by; Bf[3 * r + 2] = bz;
      Nf[3 * r] = ty * bz - tz * by; Nf[3 * r + 1] = tz * bx - tx * bz; Nf[3 * r + 2] = tx * by - ty * bx;
    }

    // --- vertici
    for (let r = 0; r < R; r++) {
      const cx = C[3 * r], cy = C[3 * r + 1], cz = C[3 * r + 2];
      const bx = Bf[3 * r], by = Bf[3 * r + 1], bz = Bf[3 * r + 2];
      const nx = Nf[3 * r], ny = Nf[3 * r + 1], nz = Nf[3 * r + 2];
      const A = ringA[r], B = ringB[r];
      for (let j = 0; j < K; j++) {
        const idx = r * K + j;
        const x = ux[idx] * A, y = uy[idx] * B;
        pos[3 * idx] = cx + bx * x + nx * y;
        pos[3 * idx + 1] = cy + by * x + ny * y;
        pos[3 * idx + 2] = cz + bz * x + nz * y;
      }
    }
    // --- normali per differenze finite sulla griglia (anello x giro)
    for (let r = 0; r < R; r++) {
      const ra = r > 0 ? r - 1 : r, rb = r < R - 1 ? r + 1 : r;
      for (let j = 0; j < K; j++) {
        const jp = (j + 1) % K, jm = (j + K - 1) % K;
        const i0 = 3 * (r * K + jm), i1 = 3 * (r * K + jp), i2 = 3 * (ra * K + j), i3 = 3 * (rb * K + j);
        const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
        let sx = pos[i3] - pos[i2], sy = pos[i3 + 1] - pos[i2 + 1], sz = pos[i3 + 2] - pos[i2 + 2];
        if (sx * sx + sy * sy + sz * sz < 1e-18) { sx = Tg[3 * r]; sy = Tg[3 * r + 1]; sz = Tg[3 * r + 2]; }
        // n = a x s  (verso l'esterno: N x T = B)
        let nx = ay * sz - az * sy, ny = az * sx - ax * sz, nz = ax * sy - ay * sx;
        const il = 1 / (Math.hypot(nx, ny, nz) || 1);
        const o = 3 * (r * K + j);
        nor[o] = nx * il; nor[o + 1] = ny * il; nor[o + 2] = nz * il;
      }
    }
    posAttr.needsUpdate = true;
    norAttr.needsUpdate = true;

    // --- posa dello scolice: origine alla base dello scolice (s = 0),
    // presa sull'ultimo anello del tratto rettilineo
    let rS = 0;
    while (rS < R - 1 && ringS[rS + 1] < S_STRAIGHT) rS++;
    const tx = Tg[3 * rS], ty = Tg[3 * rS + 1], tz = Tg[3 * rS + 2];
    // C(0) = C(rS) - T * s(rS)
    const sR = ringS[rS];
    head.pos.set(C[3 * rS] - tx * sR, C[3 * rS + 1] - ty * sR, C[3 * rS + 2] - tz * sR);
    head.z.set(-tx, -ty, -tz);
    head.x.set(Bf[3 * rS], Bf[3 * rS + 1], Bf[3 * rS + 2]);
    head.y.set(-Nf[3 * rS], -Nf[3 * rS + 1], -Nf[3 * rS + 2]);
    return head;
  }

  geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(...L.center), 400);
  return { geometry: geo, update, head, rings: R, vertices: nV };
}
