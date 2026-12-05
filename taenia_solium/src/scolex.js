// Scolice di Taenia solium: superficie implicita (SDF) poligonizzata con
// "surface nets", più la doppia corona di uncini rostellari.
//
// Riferimenti indicativi (mm): scolice ~1 di diametro; 4 ventose ~0,4–0,5;
// rostello con due file di uncini, di solito 13 grandi e 13 piccoli
// (22–32 in totale), lunghi ~0,16–0,18 e ~0,11–0,13 (CDC DPDx e testi).
// Sistema locale: z verso l'apice, origine alla base dello scolice (inizio del
// collo), x lungo la larghezza del collo, y lungo lo spessore.

import * as THREE from 'three';
import { NECK_HW, NECK_HT } from './table.js';
import { smoothstep } from './util.js';

// ---------------------------------------------------------------- SDF
function smin(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}
function smax(a, b, k) { return -smin(-a, -b, k); }
function sdEll(x, y, z, rx, ry, rz) {
  const k0 = Math.hypot(x / rx, y / ry, z / rz);
  const k1 = Math.hypot(x / (rx * rx), y / (ry * ry), z / (rz * rz));
  return k1 > 1e-12 ? k0 * (k0 - 1) / k1 : -Math.min(rx, ry, rz);
}

export const SUCKERS = [];
{
  const beta = 24 * Math.PI / 180;
  for (let k = 0; k < 4; k++) {
    const phi = Math.PI / 4 + k * Math.PI / 2;
    const r = [Math.cos(phi), Math.sin(phi), 0];
    const a = [r[0] * Math.cos(beta), r[1] * Math.cos(beta), Math.sin(beta)];
    const m = [r[0] * 0.255, r[1] * 0.255, 0.44];
    SUCKERS.push({ phi, a, m });
  }
}
export const ROSTELLUM = { z: 0.72, rx: 0.19, rz: 0.16 };

export function scolexSDF(x, y, z) {
  // corpo
  let d = sdEll(x, y, z - 0.40, 0.33, 0.31, 0.37);
  // moncone del collo (si assottiglia in basso per lasciar emergere il nastro)
  const taper = z > -0.40 ? 1 : 1 - 0.12 * Math.min(1, (-0.40 - z) / 0.55);
  const ax = NECK_HW * 1.02 * taper, ay = NECK_HT * 1.03 * taper;
  let dn = (Math.hypot(x / ax, y / ay) - 1) * Math.min(ax, ay);
  dn = Math.max(dn, Math.max(-0.95 - z, z - 0.25));
  d = smin(d, dn, 0.12);
  // ventose: coppa muscolare, labbro e cavità
  for (let k = 0; k < 4; k++) {
    const S = SUCKERS[k];
    const dx = x - S.m[0], dy = y - S.m[1], dz = z - S.m[2];
    const w = dx * S.a[0] + dy * S.a[1] + dz * S.a[2];
    const px = dx - S.a[0] * w, py = dy - S.a[1] * w, pz = dz - S.a[2] * w;
    const rho = Math.hypot(px, py, pz);
    const dm = sdEll(rho, 0, w, 0.225, 0.225, 0.15);
    d = smin(d, dm, 0.06);
    const dt = Math.hypot(rho - 0.17, w - 0.10) - 0.042;
    d = smin(d, dt, 0.045);
    const dc = Math.hypot(rho, w - 0.20) - 0.17;
    d = smax(d, -dc, 0.04);
  }
  // rostello
  const dr = sdEll(x, y, z - ROSTELLUM.z, ROSTELLUM.rx, ROSTELLUM.rx, ROSTELLUM.rz);
  d = smin(d, dr, 0.08);
  return d;
}

function gradient(f, x, y, z, e, out) {
  out[0] = (f(x + e, y, z) - f(x - e, y, z)) / (2 * e);
  out[1] = (f(x, y + e, z) - f(x, y - e, z)) / (2 * e);
  out[2] = (f(x, y, z + e) - f(x, y, z - e)) / (2 * e);
  return out;
}

// ---------------------------------------------------------------- surface nets
function polygonize(f, bmin, bmax, h) {
  const nx = Math.ceil((bmax[0] - bmin[0]) / h) + 1;
  const ny = Math.ceil((bmax[1] - bmin[1]) / h) + 1;
  const nz = Math.ceil((bmax[2] - bmin[2]) / h) + 1;
  const F = new Float32Array(nx * ny * nz).fill(NaN);
  const id = (i, j, k) => (k * ny + j) * nx + i;
  // passata grossolana per saltare le regioni lontane dalla superficie
  const B = 4, hc = h * B;
  const cx = Math.ceil((nx - 1) / B) + 1, cy = Math.ceil((ny - 1) / B) + 1, cz = Math.ceil((nz - 1) / B) + 1;
  const Fc = new Float32Array(cx * cy * cz);
  for (let k = 0; k < cz; k++) for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++)
    Fc[(k * cy + j) * cx + i] = f(bmin[0] + i * hc, bmin[1] + j * hc, bmin[2] + k * hc);
  for (let k = 0; k < cz - 1; k++) for (let j = 0; j < cy - 1; j++) for (let i = 0; i < cx - 1; i++) {
    let near = false, mean = 0;
    for (let c = 0; c < 8; c++) {
      const v = Fc[((k + (c >> 2)) * cy + (j + ((c >> 1) & 1))) * cx + (i + (c & 1))];
      mean += v / 8;
      if (Math.abs(v) < hc * 2.2) near = true;
    }
    for (let kk = 0; kk <= B; kk++) for (let jj = 0; jj <= B; jj++) for (let ii = 0; ii <= B; ii++) {
      const I = i * B + ii, J = j * B + jj, Kk = k * B + kk;
      if (I >= nx || J >= ny || Kk >= nz) continue;
      const o = id(I, J, Kk);
      if (!Number.isNaN(F[o])) continue;
      F[o] = near ? f(bmin[0] + I * h, bmin[1] + J * h, bmin[2] + Kk * h) : mean;
    }
  }
  // un vertice per cella attraversata dalla superficie
  const cellV = new Int32Array((nx - 1) * (ny - 1) * (nz - 1)).fill(-1);
  const cid = (i, j, k) => (k * (ny - 1) + j) * (nx - 1) + i;
  const verts = [];
  const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  const cv = new Float32Array(8);
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    let mask = 0;
    for (let c = 0; c < 8; c++) {
      const v = F[id(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2))];
      cv[c] = v;
      if (v < 0) mask |= 1 << c;
    }
    if (mask === 0 || mask === 255) continue;
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (const [a, b] of E) {
      if ((cv[a] < 0) === (cv[b] < 0)) continue;
      const t = cv[a] / (cv[a] - cv[b]);
      const ax = a & 1, ay = (a >> 1) & 1, az = a >> 2, bx = b & 1, by = (b >> 1) & 1, bz = b >> 2;
      sx += ax + (bx - ax) * t; sy += ay + (by - ay) * t; sz += az + (bz - az) * t; n++;
    }
    cellV[cid(i, j, k)] = verts.length / 3;
    verts.push(bmin[0] + (i + sx / n) * h, bmin[1] + (j + sy / n) * h, bmin[2] + (k + sz / n) * h);
  }
  // quadrilateri sugli spigoli della griglia che cambiano segno
  const quads = [];
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const v0 = F[id(i, j, k)];
    // spigolo lungo x
    if (i < nx - 1) {
      const v1 = F[id(i + 1, j, k)];
      if ((v0 < 0) !== (v1 < 0)) {
        const q = [cellV[cid(i, j - 1, k - 1)], cellV[cid(i, j, k - 1)], cellV[cid(i, j, k)], cellV[cid(i, j - 1, k)]];
        if (q.every((x) => x >= 0)) quads.push(v0 < 0 ? q : q.reverse());
      }
    }
    if (j < ny - 1) {
      const v1 = F[id(i, j + 1, k)];
      if ((v0 < 0) !== (v1 < 0)) {
        const q = [cellV[cid(i - 1, j, k - 1)], cellV[cid(i - 1, j, k)], cellV[cid(i, j, k)], cellV[cid(i, j, k - 1)]];
        if (q.every((x) => x >= 0)) quads.push(v0 < 0 ? q : q.reverse());
      }
    }
    if (k < nz - 1) {
      const v1 = F[id(i, j, k + 1)];
      if ((v0 < 0) !== (v1 < 0)) {
        const q = [cellV[cid(i - 1, j - 1, k)], cellV[cid(i, j - 1, k)], cellV[cid(i, j, k)], cellV[cid(i - 1, j, k)]];
        if (q.every((x) => x >= 0)) quads.push(v0 < 0 ? q : q.reverse());
      }
    }
  }
  return { verts: new Float32Array(verts), quads };
}

// ---------------------------------------------------------------- uncini
// Profilo 2D nel piano dell'uncino: X lungo il manico verso l'esterno,
// Y uscente dalla superficie del rostello. Manico, guardia e lama ricurva.
function hookCurve(handle, blade) {
  const pts = [];
  // manico leggermente arcuato
  for (let i = 0; i <= 6; i++) { const X = handle * i / 6; pts.push([X, -0.004 * Math.sin(Math.PI * i / 6)]); }
  // lama: sale, si incurva verso l'esterno e punta all'indietro (verso la superficie)
  const b = blade;
  const ctrl = [[0.20, 0.17], [0.42, 0.30], [0.64, 0.32], [0.83, 0.20], [0.95, 0.0], [1.0, -0.24], [0.99, -0.40]];
  for (const [u, v] of ctrl) pts.push([handle + u * b, v * b]);
  return pts;
}

function catmull(pts, n) {
  const out = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[Math.min(pts.length - 1, i + 2)];
    for (let k = 0; k < n; k++) {
      const t = k / n, t2 = t * t, t3 = t2 * t;
      out.push([0, 1].map((c) => 0.5 * (2 * p1[c] + (-p0[c] + p2[c]) * t + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * t2 + (-p0[c] + 3 * p1[c] - 3 * p2[c] + p3[c]) * t3)));
    }
  }
  out.push(pts[pts.length - 1]);
  return out;
}

// tubo a sezione ellittica lungo una curva piana (piano XY), raggio variabile
function tube2D(curve, rad, around, P, N, I) {
  const base = P.length / 3;
  const n = curve.length;
  for (let i = 0; i < n; i++) {
    const a = curve[Math.max(0, i - 1)], b = curve[Math.min(n - 1, i + 1)];
    let tx = b[0] - a[0], ty = b[1] - a[1];
    const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
    const nx = -ty, ny = tx;                    // normale nel piano
    const [r1, r2] = rad(i / (n - 1));
    for (let j = 0; j < around; j++) {
      const th = (j / around) * Math.PI * 2;
      const c = Math.cos(th), s = Math.sin(th);
      P.push(curve[i][0] + nx * r1 * c, curve[i][1] + ny * r1 * c, r2 * s);
      // normale dell'ellisse
      const gx = c / r1, gz = s / r2;
      const gl = Math.hypot(gx, gz) || 1;
      N.push(nx * gx / gl, ny * gx / gl, gz / gl);
    }
  }
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < around; j++) {
    const a = base + i * around + j, b = base + i * around + ((j + 1) % around);
    const c = base + (i + 1) * around + j, d = base + (i + 1) * around + ((j + 1) % around);
    I.push(a, b, c, b, d, c);
  }
}

function hookGeometry(scale, handle, blade) {
  const P = [], N = [], I = [];
  const curve = catmull(hookCurve(handle, blade), 6);
  const hTot = handle / (handle + blade * 1.1);
  tube2D(curve, (u) => {
    // manico sottile, base della lama più robusta, punta acuminata
    let r = u < hTot ? 0.0085 + 0.0045 * (u / hTot) : 0.0135 * Math.pow(Math.max(0, 1 - (u - hTot) / (1 - hTot)), 0.7) + 0.0007;
    if (u < 0.03) r *= 0.6 + 0.4 * u / 0.03;
    return [r * scale, r * 0.62 * scale];
  }, 12, P, N, I);
  // guardia: corto processo verso il tessuto alla base della lama
  const g = catmull([[handle * 0.93, -0.002], [handle * 0.98, -0.014], [handle * 1.02, -0.026]], 5);
  tube2D(g, (u) => { const r = 0.0105 * (1 - 0.65 * u) + 0.002; return [r * scale, r * 0.75 * scale]; }, 10, P, N, I);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  geo.setIndex(I);
  return geo;
}

// ---------------------------------------------------------------- assemblaggio
export function createScolex(tissueMaterial, hookMaterial, opts = {}) {
  const h = opts.cell || 0.0075;
  const t0 = performance.now();
  const { verts, quads } = polygonize(scolexSDF, [-0.6, -0.58, -1.0], [0.6, 0.58, 0.97], h);
  const nV = verts.length / 3;
  const g = [0, 0, 0];
  // proiezione di Newton sulla superficie e normali dal gradiente
  const nor = new Float32Array(nV * 3);
  for (let v = 0; v < nV; v++) {
    let x = verts[3 * v], y = verts[3 * v + 1], z = verts[3 * v + 2];
    for (let it = 0; it < 3; it++) {
      const d = scolexSDF(x, y, z);
      gradient(scolexSDF, x, y, z, h * 0.25, g);
      const g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
      if (g2 < 1e-12) break;
      const st = Math.max(-h, Math.min(h, d / g2 * Math.sqrt(g2))) / Math.sqrt(g2);
      x -= g[0] * st; y -= g[1] * st; z -= g[2] * st;
    }
    verts[3 * v] = x; verts[3 * v + 1] = y; verts[3 * v + 2] = z;
    gradient(scolexSDF, x, y, z, h * 0.35, g);
    const gl = Math.hypot(g[0], g[1], g[2]) || 1;
    nor[3 * v] = g[0] / gl; nor[3 * v + 1] = g[1] / gl; nor[3 * v + 2] = g[2] / gl;
  }
  // triangoli (diagonale più corta)
  const idx = new Uint32Array(quads.length * 6);
  let q = 0;
  const d2 = (a, b) => (verts[3 * a] - verts[3 * b]) ** 2 + (verts[3 * a + 1] - verts[3 * b + 1]) ** 2 + (verts[3 * a + 2] - verts[3 * b + 2]) ** 2;
  for (const [a, b, c, d] of quads) {
    if (d2(a, c) < d2(b, d)) { idx[q++] = a; idx[q++] = b; idx[q++] = c; idx[q++] = a; idx[q++] = c; idx[q++] = d; }
    else { idx[q++] = a; idx[q++] = b; idx[q++] = d; idx[q++] = b; idx[q++] = c; idx[q++] = d; }
  }
  // occlusione ambientale e spessore locale dalla SDF; pesi per le ventose
  const aUV = new Float32Array(nV * 2), aInfo = new Float32Array(nV * 4), aExtra = new Float32Array(nV * 3);
  const wS = new Float32Array(nV * 4);
  for (let v = 0; v < nV; v++) {
    const x = verts[3 * v], y = verts[3 * v + 1], z = verts[3 * v + 2];
    const nx = nor[3 * v], ny = nor[3 * v + 1], nz = nor[3 * v + 2];
    let occ = 0;
    for (let i = 1; i <= 5; i++) {
      const dd = 0.022 * i;
      const s = scolexSDF(x + nx * dd, y + ny * dd, z + nz * dd);
      occ += Math.max(0, dd - s) / dd * Math.pow(0.55, i);
    }
    const ao = Math.max(0.22, Math.min(1, 1 - 1.5 * occ));
    // spessore: marcia all'interno lungo -n finché si esce
    let t = 0.004;
    while (t < 0.7) {
      const s = scolexSDF(x - nx * t, y - ny * t, z - nz * t);
      if (s > 0) break;
      t += Math.max(0.006, -s * 0.7);
    }
    aExtra[3 * v] = Math.exp(-Math.min(t, 0.7) / 0.32);
    aExtra[3 * v + 1] = ao;
    aInfo[4 * v] = -0.05; aInfo[4 * v + 3] = 1;
    for (let k = 0; k < 4; k++) {
      const S = SUCKERS[k];
      const dist = Math.hypot(x - S.m[0], y - S.m[1], z - S.m[2]);
      wS[4 * v + k] = smoothstep(0.34, 0.12, dist);
    }
  }
  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(new Float32Array(verts), 3).setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', posAttr);
  geo.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  geo.setAttribute('aUV', new THREE.BufferAttribute(aUV, 2));
  geo.setAttribute('aInfo', new THREE.BufferAttribute(aInfo, 4));
  geo.setAttribute('aExtra', new THREE.BufferAttribute(aExtra, 3));
  geo.setAttribute('aRest', new THREE.BufferAttribute(new Float32Array(verts), 3));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  geo.computeBoundingSphere();

  const group = new THREE.Group();
  group.matrixAutoUpdate = false;
  const mesh = new THREE.Mesh(geo, tissueMaterial);
  mesh.castShadow = true; mesh.receiveShadow = true;
  group.add(mesh);

  // --- doppia corona di uncini: 13 grandi (fila anteriore) e 13 piccoli
  const NH = 13;
  const large = hookGeometry(1.0, 0.085, 0.092);
  const small = hookGeometry(0.8, 0.045, 0.078);
  const hooks = new THREE.Group();
  const surfZ = (rho) => {
    // quota della superficie lungo l'asse radiale (ricerca del segno della SDF)
    let lo = 0.3, hi = 1.0;
    for (let i = 0; i < 40; i++) { const m = 0.5 * (lo + hi); if (scolexSDF(rho, 0, m) < 0) lo = m; else hi = m; }
    return 0.5 * (lo + hi);
  };
  const place = (geo, phi, rho0, slopeDeg, depth) => {
    const z0 = surfZ(rho0) - depth;
    const sl = slopeDeg * Math.PI / 180;
    const r = new THREE.Vector3(Math.cos(phi), Math.sin(phi), 0);
    const zA = new THREE.Vector3(0, 0, 1);
    const X = r.clone().multiplyScalar(Math.cos(sl)).addScaledVector(zA, -Math.sin(sl));
    const Y = r.clone().multiplyScalar(Math.sin(sl)).addScaledVector(zA, Math.cos(sl));
    const Z = new THREE.Vector3().crossVectors(X, Y);
    const m = new THREE.Matrix4().makeBasis(X, Y, Z);
    m.setPosition(r.x * rho0, r.y * rho0, z0);
    const mesh = new THREE.Mesh(geo, hookMaterial);
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(m);
    mesh.castShadow = true; mesh.receiveShadow = true;
    hooks.add(mesh);
  };
  for (let k = 0; k < NH; k++) {
    const phi = (k / NH) * Math.PI * 2 + 0.12;
    place(large, phi, 0.035, 17, 0.010);
    place(small, phi + Math.PI / NH, 0.098, 31, 0.008);
  }
  group.add(hooks);

  const base = new Float32Array(verts);
  const pos = posAttr.array;
  function update(t, headPose) {
    // pulsazione asincrona delle ventose (contrazione della coppa)
    const al = [0, 0, 0, 0], ga = [0, 0, 0, 0];
    for (let k = 0; k < 4; k++) {
      const ph = t * (2 * Math.PI / (3.1 + 0.37 * k)) + k * 1.7;
      const s = 0.5 + 0.5 * Math.sin(ph);
      al[k] = 0.10 * s * s;
      ga[k] = 0.012 * (s - 0.5);
    }
    for (let v = 0; v < nV; v++) {
      let x = base[3 * v], y = base[3 * v + 1], z = base[3 * v + 2];
      for (let k = 0; k < 4; k++) {
        const w = wS[4 * v + k];
        if (w <= 0) continue;
        const S = SUCKERS[k];
        const dx = x - S.m[0], dy = y - S.m[1], dz = z - S.m[2];
        const ww = dx * S.a[0] + dy * S.a[1] + dz * S.a[2];
        const px = dx - S.a[0] * ww, py = dy - S.a[1] * ww, pz = dz - S.a[2] * ww;
        const f = w * al[k];
        x -= px * f; y -= py * f; z -= pz * f;
        x += S.a[0] * w * ga[k]; y += S.a[1] * w * ga[k]; z += S.a[2] * w * ga[k];
      }
      pos[3 * v] = x; pos[3 * v + 1] = y; pos[3 * v + 2] = z;
    }
    posAttr.needsUpdate = true;
    if (headPose) {
      group.matrix.makeBasis(headPose.x, headPose.y, headPose.z);
      group.matrix.setPosition(headPose.pos);
      group.matrixWorldNeedsUpdate = true;
    }
  }

  const stats = { vertices: nV, triangles: idx.length / 3, ms: Math.round(performance.now() - t0) };
  return { group, update, stats, mesh, hooks };
}
