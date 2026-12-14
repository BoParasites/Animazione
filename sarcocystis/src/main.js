// Sarcocystis sp. — bradizoite (cistozoite) in 3D.
// 1) la camera gira una volta attorno al protozoo su fondo nero;
// 2) si avvicina, la metà rivolta verso la camera si dissolve (sezione longitudinale);
// 3) tour dell'interno con etichette, poi visione d'insieme.
//
// Unità: 1 = 1 µm. Il modello è schematico: microtubuli, ribosomi, pori nucleari e
// proteine di superficie sono ingranditi per restare leggibili.

import * as THREE from 'three';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { BIO_VERT, BIO_FRAG, QUAD_VERT, COC_FRAG, DOF_FRAG, DOFMIX_FRAG, FINAL_FRAG } from './shaders.js';

const V3 = THREE.Vector3;
const params = new URLSearchParams(location.search);
const CAPTURE = params.has('capture');
const DURATION = 57.0;

// ------------------------------------------------------------------ utilità
let seed = 20261214;
const rnd = () => { seed = (seed + 0x6D2B79F5) >>> 0; let t = seed;
  t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const rr = (a, b) => a + (b - a) * rnd();
const rn = () => { let u = 0, v = 0; while (!u) u = rnd(); while (!v) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const ease = (t) => { t = clamp(t, 0, 1); return t * t * t * (t * (t * 6 - 15) + 10); };
const col = (h) => new THREE.Color(h);

// ------------------------------------------------------------------ renderer
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: CAPTURE, powerPreference: 'high-performance' });
renderer.autoClear = true;
renderer.toneMapping = THREE.NoToneMapping;
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
let W = 1920, H = 1080;
const PR = CAPTURE ? 1 : Math.min(window.devicePixelRatio || 1, 1.5);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 16 / 9, 0.05, 120);

// ------------------------------------------------------------------ uniform globali
const G = {
  uKeyDir: { value: new V3() }, uKeyCol: { value: new V3() },
  uFillDir: { value: new V3() }, uFillCol: { value: new V3() },
  uRimCol: { value: new V3() }, uRimPow: { value: 3.0 },
  uAmb: { value: new V3() },
  uFogCol: { value: new V3() }, uFogDen: { value: 0 }, uFogStart: { value: 0 },
  uCut: { value: 0 }, uCutPlane: { value: new THREE.Vector4(0, 0, 1, 0) },
  uEdgeCol: { value: new V3(0.35, 0.95, 1.0) },
};

function bioMat(o) {
  const u = {
    uColA: { value: col(o.a) }, uColB: { value: col(o.b) },
    uColC: { value: col(o.c || o.b) }, uColD: { value: col(o.d || o.a) },
    uAccP: { value: new THREE.Vector2(...(o.accP || [0.14, 0.10])) },
    uFreq: { value: o.freq ?? 12 }, uBump: { value: o.bump ?? 1.0 },
    uSpec: { value: o.spec ?? 0.35 }, uGloss: { value: o.gloss ?? 40 },
    uRimK: { value: o.rim ?? 1.0 }, uEmis: { value: new V3(...(o.emis || [0, 0, 0])) },
    uMode: { value: o.mode ?? 0 },
    uCapA: { value: col(o.capA || o.a) }, uCapB: { value: col(o.capB || o.b) },
    uCutOn: { value: o.cut === false ? 0 : 1 },
    uLattice: { value: o.lattice ? 1 : 0 },
    uLat: { value: new THREE.Vector2(...(o.lat || [13, 0.017])) },
    uRidge: { value: o.ridge || 0 },
    uBackDim: { value: o.backDim ?? 0.8 },
    ...G,
  };
  return new THREE.ShaderMaterial({
    uniforms: u, vertexShader: BIO_VERT, fragmentShader: BIO_FRAG,
    side: (o.mode ?? 0) > 0 ? THREE.DoubleSide : THREE.FrontSide,
  });
}

// ------------------------------------------------------------------ forma della cellula
// Asse curvo (a banana) nel piano XY, da s=0 (posteriore) a s=1 (apice, conoide).
const L = 14.0, SAG = 1.1, RMAX = 1.5;
const BZ = new V3(0, 0, 1);
function ctr(s) { const u = 2 * s - 1; return new V3((s - 0.5) * L, SAG * (1 - u * u) - SAG * 0.5, 0); }
function tng(s) { const u = 2 * s - 1; return new V3(L, -4 * SAG * u, 0).normalize(); }
function nrm(s) { const t = tng(s); return new V3(-t.y, t.x, 0); }
function rad(s) {
  if (s <= 0 || s >= 1) return 0;
  const u = 2 * s - 1;
  const p = lerp(2.8, 2.0, sstep(0.35, 0.9, s));
  const base = Math.pow(Math.max(0, 1 - Math.pow(Math.abs(u), p)), 1 / p);
  const taper = 1 - 0.5 * sstep(0.4, 1.0, s);
  return RMAX * base * taper;
}
function cellPt(s, a, b) { return ctr(s).addScaledVector(nrm(s), a).addScaledVector(BZ, b); }
function surfPt(s, th, inset) {
  const r = Math.max(rad(s) - inset, 0);
  return ctr(s).addScaledVector(nrm(s), Math.cos(th) * r).addScaledVector(BZ, Math.sin(th) * r);
}
function sForRadius(target, lo, hi) { // s anteriore dove rad(s) = target
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (rad(m) > target) lo = m; else hi = m; }
  return (lo + hi) / 2;
}
const S_APR = sForRadius(0.34, 0.8, 1.0);   // anello polare apicale (fine dell'IMC)

// superficie di rivoluzione attorno all'asse curvo
function revolveGeo(s0, s1, nS, nT, inset, closed0, closed1) {
  const pos = [], nor = [], uv = [], idx = [];
  const sv = [];
  for (let k = 0; k <= nS; k++) {
    let x = k / nS;
    if (closed0 && closed1) x = 0.5 - 0.5 * Math.cos(Math.PI * x);
    else if (closed0) x = 1 - Math.cos(0.5 * Math.PI * x);
    else if (closed1) x = Math.sin(0.5 * Math.PI * x);
    sv.push(lerp(s0, s1, x));
  }
  for (let k = 0; k <= nS; k++) {
    const s = sv[k];
    const C = ctr(s), T = tng(s), N = nrm(s);
    const e = 1e-4;
    const r = Math.max(rad(s) - inset, 0);
    const drds = (Math.max(rad(Math.min(s + e, 1)) - inset, 0) - Math.max(rad(Math.max(s - e, 0)) - inset, 0)) / (Math.min(s + e, 1) - Math.max(s - e, 0));
    const dl = Math.hypot(L, 4 * SAG * (2 * s - 1));
    let slope = clamp(drds / dl, -1e4, 1e4);
    if ((k === 0 && closed0) ) slope = 1e4;
    if ((k === nS && closed1)) slope = -1e4;
    for (let j = 0; j <= nT; j++) {
      const th = (j / nT) * Math.PI * 2;
      const R = N.clone().multiplyScalar(Math.cos(th)).addScaledVector(BZ, Math.sin(th));
      const P = C.clone().addScaledVector(R, r);
      const n = R.clone().addScaledVector(T, -slope).normalize();
      pos.push(P.x, P.y, P.z); nor.push(n.x, n.y, n.z); uv.push(s, j / nT);
    }
  }
  const row = nT + 1;
  for (let k = 0; k < nS; k++) for (let j = 0; j < nT; j++) {
    const a = k * row + j, b = (k + 1) * row + j, c = (k + 1) * row + j + 1, d = k * row + j + 1;
    idx.push(a, c, b, a, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

// tubo lungo una curva, con raggio variabile e trasporto parallelo dei frame
function tubeGeo(points, nL, nR, rFn, capEnds = true) {
  const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal');
  const len = curve.getLength();
  const ts = [];
  for (let k = 0; k <= nL; k++) {
    let x = k / nL;
    if (capEnds) x = 0.5 - 0.5 * Math.cos(Math.PI * x);
    ts.push(x);
  }
  const P = ts.map((t) => curve.getPointAt(t));
  const T = ts.map((t) => curve.getTangentAt(t).normalize());
  const Ns = [];
  let n0 = new V3(0, 0, 1);
  if (Math.abs(T[0].dot(n0)) > 0.9) n0 = new V3(1, 0, 0);
  n0.addScaledVector(T[0], -n0.dot(T[0])).normalize();
  Ns.push(n0);
  for (let k = 1; k < ts.length; k++) {
    const n = Ns[k - 1].clone().addScaledVector(T[k], -Ns[k - 1].dot(T[k])).normalize();
    Ns.push(n);
  }
  const pos = [], nor = [], uv = [], idx = [];
  for (let k = 0; k < ts.length; k++) {
    const t = ts[k];
    const r = Math.max(rFn(t), 0);
    const e = 1e-3;
    const slope = clamp((rFn(Math.min(t + e, 1)) - rFn(Math.max(t - e, 0))) / ((Math.min(t + e, 1) - Math.max(t - e, 0)) * len), -1e4, 1e4);
    let sl = slope;
    if (capEnds && k === 0) sl = 1e4;
    if (capEnds && k === ts.length - 1) sl = -1e4;
    const Bn = new V3().crossVectors(T[k], Ns[k]);
    for (let j = 0; j <= nR; j++) {
      const th = (j / nR) * Math.PI * 2;
      const R = Ns[k].clone().multiplyScalar(Math.cos(th)).addScaledVector(Bn, Math.sin(th));
      const p = P[k].clone().addScaledVector(R, r);
      const n = R.clone().addScaledVector(T[k], -sl).normalize();
      pos.push(p.x, p.y, p.z); nor.push(n.x, n.y, n.z); uv.push(t * len, j / nR);
    }
  }
  const row = nR + 1;
  for (let k = 0; k < ts.length - 1; k++) for (let j = 0; j < nR; j++) {
    const a = k * row + j, b = (k + 1) * row + j, c = (k + 1) * row + j + 1, d = k * row + j + 1;
    idx.push(a, b, c, a, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return { geo: g, curve, len };
}
function fixTubeWinding(g) { // garantisce normali uscenti rispetto all'ordine dei triangoli
  const p = g.attributes.position, n = g.attributes.normal, ix = g.index.array;
  const a = new V3(), b = new V3(), c = new V3(), fn = new V3(), vn = new V3();
  let score = 0;
  for (let i = 0; i < Math.min(ix.length, 3000); i += 3) {
    a.fromBufferAttribute(p, ix[i]); b.fromBufferAttribute(p, ix[i + 1]); c.fromBufferAttribute(p, ix[i + 2]);
    fn.subVectors(b, a).cross(c.clone().sub(a));
    vn.fromBufferAttribute(n, ix[i]);
    score += Math.sign(fn.dot(vn));
  }
  if (score < 0) for (let i = 0; i < ix.length; i += 3) { const t = ix[i + 1]; ix[i + 1] = ix[i + 2]; ix[i + 2] = t; }
  g.index.needsUpdate = true;
  return g;
}

function basisAt(s) { const T = tng(s), N = nrm(s); return new THREE.Matrix4().makeBasis(T, N, BZ); }
function ellipsoidGeo(center, basis, rx, ry, rz, ws = 64, hs = 40) {
  const g = new THREE.SphereGeometry(1, ws, hs);
  g.applyMatrix4(new THREE.Matrix4().makeScale(rx, ry, rz));
  const m = basis.clone().setPosition(center);
  g.applyMatrix4(m);
  return g;
}

// ------------------------------------------------------------------ materiali
const M = {
  pm: bioMat({ a: '#0a4654', b: '#3cc6d6', c: '#c56fcf', d: '#8de07c', accP: [0.10, 0.08], freq: 9, bump: 0.9, mode: 1, spec: 0.5, gloss: 45, rim: 1.0, backDim: 0.7 }),
  imc1: bioMat({ a: '#08404e', b: '#56d3df', c: '#e3a4f0', d: '#7ff0c4', accP: [0.10, 0.10], freq: 11, bump: 1.2, mode: 1, spec: 0.35, rim: 0.8, backDim: 0.8 }),
  imc2: bioMat({ a: '#06323f', b: '#2f9fb2', c: '#9a7ad0', d: '#4cc49c', accP: [0.08, 0.08], freq: 11, bump: 0.8, mode: 1, spec: 0.25, rim: 0.6, backDim: 0.6 }),
  mt: bioMat({ a: '#14302a', b: '#a8f0bc', c: '#4caa78', d: '#24243c', accP: [0.07, 0], freq: 58, bump: 0.012, lattice: true, lat: [13, 0.017], spec: 0.55, gloss: 60, rim: 0.9 }),
  conoid: bioMat({ a: '#4a3010', b: '#f2c264', c: '#fff0b0', d: '#a8641e', freq: 40, bump: 1.2, mode: 2, capA: '#6a4410', capB: '#f0c060', spec: 0.6, gloss: 60, rim: 1.0 }),
  apr: bioMat({ a: '#1c4856', b: '#d6f6ff', c: '#ffffff', d: '#7ad8ff', freq: 40, bump: 1.0, mode: 2, capA: '#4a90a0', capB: '#e0ffff', emis: [0.25, 0.3, 0.35], spec: 0.6, rim: 1.2 }),
  rhoptry: bioMat({ a: '#360c3c', b: '#c64ccc', c: '#ff9ee8', d: '#6a2a9a', freq: 16, bump: 1.3, mode: 2, capA: '#4a1452', capB: '#e277d8', spec: 0.5, rim: 1.0 }),
  microneme: bioMat({ a: '#5a2a08', b: '#f49a38', c: '#ffd27a', d: '#c0501e', freq: 30, bump: 1.2, mode: 2, capA: '#80400e', capB: '#ffb24e', spec: 0.5, rim: 0.9 }),
  dense: bioMat({ a: '#121848', b: '#4c5ee0', c: '#a8b6ff', d: '#2a2a84', freq: 28, bump: 1.3, mode: 2, capA: '#1e2870', capB: '#6c7ef0', spec: 0.5, rim: 1.0 }),
  amylo: bioMat({ a: '#8a8470', b: '#e6dfc8', c: '#fbf6e6', d: '#bfb391', freq: 16, bump: 0.7, mode: 2, capA: '#b8ae90', capB: '#f4eedc', spec: 0.25, gloss: 20, rim: 0.3 }),
  nucEnv: bioMat({ a: '#0b2c52', b: '#3f88dc', c: '#9cd2ff', d: '#c070c8', accP: [0.10, 0.08], freq: 12, bump: 1.3, mode: 1, backDim: 0.55, spec: 0.4, rim: 1.0 }),
  nucEnvIn: bioMat({ a: '#0a2448', b: '#3474c4', c: '#86c0ff', d: '#9a5ab8', freq: 12, bump: 1.2, mode: 1, backDim: 0.5, spec: 0.3, rim: 0.8 }),
  pore: bioMat({ a: '#5a7a9a', b: '#e0ecff', c: '#ffffff', d: '#9ab8e0', freq: 60, bump: 0.8, mode: 0, spec: 0.6, rim: 1.0, emis: [0.1, 0.12, 0.16] }),
  chromatin: bioMat({ a: '#24103a', b: '#6a3a9a', c: '#b07ae0', d: '#3a1a5a', freq: 30, bump: 1.0, mode: 2, capA: '#2e1446', capB: '#7c48b0', spec: 0.3, rim: 0.5 }),
  nucleolus: bioMat({ a: '#3a0f22', b: '#c43c6c', c: '#ff8ab2', d: '#6a1a3a', freq: 22, bump: 1.4, mode: 2, capA: '#5a1a30', capB: '#e4527c', spec: 0.45, rim: 1.0 }),
  golgi: bioMat({ a: '#4a4808', b: '#dada4c', c: '#f8f8a4', d: '#8aa020', freq: 22, bump: 1.2, mode: 2, capA: '#5a5810', capB: '#eaea72', spec: 0.45, rim: 1.0 }),
  apico: bioMat({ a: '#0d4a1a', b: '#4cda72', c: '#b2ffb2', d: '#2a8a4a', freq: 24, bump: 1.2, mode: 1, backDim: 0.6, spec: 0.45, rim: 1.0 }),
  mito: bioMat({ a: '#5a1208', b: '#ea523c', c: '#ffa282', d: '#a02a1a', freq: 18, bump: 1.4, mode: 2, capA: '#6a1a10', capB: '#ff7252', spec: 0.5, rim: 1.0 }),
  er: bioMat({ a: '#0a3a3a', b: '#3cbaa8', c: '#92f2e2', d: '#1a6a6a', freq: 30, bump: 1.2, mode: 2, capA: '#0e4a48', capB: '#56d0bc', spec: 0.45, rim: 0.9 }),
  ribo: bioMat({ a: '#2a0f2a', b: '#7c3262', c: '#c26292', d: '#402060', freq: 120, bump: 0.6, mode: 0, spec: 0.4, rim: 0.6 }),
  surf: bioMat({ a: '#141826', b: '#343a5a', c: '#6c5ca4', d: '#2a4a3a', freq: 160, bump: 0.6, mode: 0, spec: 0.5, rim: 0.7 }),
};

// ------------------------------------------------------------------ costruzione
const exterior = new THREE.Group(); scene.add(exterior);
const interior = new THREE.Group(); scene.add(interior);
const anchors = {};   // punti 3D per le etichette
function nearest(list, target) { let b = null, bd = 1e9; for (const p of list) { const d = p.distanceTo(target); if (d < bd) { bd = d; b = p; } } return b.clone(); }
const occupied = [];  // sfere occupate (per evitare compenetrazioni)
const free = (p, r) => occupied.every((o) => o.c.distanceTo(p) > o.r + r);
const occupy = (p, r) => occupied.push({ c: p.clone(), r });

// pellicola: membrana plasmatica + complesso di membrane interno (2 membrane)
const pm = new THREE.Mesh(revolveGeo(0, 1, 420, 160, 0, true, true), M.pm);
pm.renderOrder = 3; exterior.add(pm);
const imc1 = new THREE.Mesh(revolveGeo(0.014, S_APR, 380, 150, 0.05, false, false), M.imc1); imc1.renderOrder = 2; interior.add(imc1);
const imc2 = new THREE.Mesh(revolveGeo(0.016, S_APR, 380, 150, 0.085, false, false), M.imc2); imc2.renderOrder = 1; interior.add(imc2);

// proteine di superficie (rivestimento)
{
  const parts = [new THREE.IcosahedronGeometry(0.5, 1), new THREE.IcosahedronGeometry(0.42, 1), new THREE.IcosahedronGeometry(0.34, 1)];
  parts[0].translate(0, 0.35, 0); parts[1].translate(0.28, 0.95, 0.1); parts[2].translate(-0.2, 1.35, -0.1);
  const g = mergeGeometries(parts);
  const n = 2600;
  const im = new THREE.InstancedMesh(g, M.surf, n);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
  let placed = 0, guard = 0;
  while (placed < n && guard++ < n * 20) {
    const s = rr(0.006, 0.994);
    if (rnd() > rad(s) / RMAX) continue; // area ∝ raggio
    const th = rr(0, Math.PI * 2);
    const p = surfPt(s, th, 0.004);
    // normale locale (approssimata dal gradiente della superficie)
    const e = 1e-3;
    const pa = surfPt(Math.min(s + e, 0.9999), th, 0), pb = surfPt(Math.max(s - e, 0.0001), th, 0);
    const qa = surfPt(s, th + e * 3, 0), qb = surfPt(s, th - e * 3, 0);
    const nn = new V3().subVectors(qa, qb).cross(new V3().subVectors(pa, pb)).normalize();
    const out = p.clone().sub(ctr(s)); if (nn.dot(out) < 0) nn.negate();
    q.setFromUnitVectors(new V3(0, 1, 0), nn);
    const tw = new THREE.Quaternion().setFromAxisAngle(nn, rr(0, Math.PI * 2));
    q.premultiply(tw);
    const sc = rr(0.024, 0.036);
    m4.compose(p, q, new V3(sc, sc * rr(0.8, 1.2), sc));
    im.setMatrixAt(placed, m4);
    c.setHSL(rr(0, 1), 0.2, 1).lerp(new THREE.Color(1, 1, 1), 0.6);
    im.setColorAt(placed, c.multiplyScalar(rr(0.8, 1.3)));
    placed++;
  }
  im.count = placed;
  exterior.add(im);
}

// anello polare apicale, conoide e anelli preconoidali
const AX = tng(0.975);
const aprC = ctr(S_APR);
const aprR = rad(S_APR) - 0.115;
{
  const basis = new THREE.Matrix4().makeBasis(nrm(S_APR), BZ, tng(S_APR)); // torus nel piano XY locale -> perpendicolare a T
  const tg = new THREE.TorusGeometry(aprR, 0.032, 14, 96);
  tg.applyMatrix4(basis.clone().setPosition(aprC));
  interior.add(new THREE.Mesh(tg, M.apr));
  anchors.apr = aprC.clone().addScaledVector(nrm(S_APR), -aprR).addScaledVector(BZ, -0.02);
}
const conoidBase = aprC.clone().addScaledVector(AX, -0.06);
const conoidH = 0.34, conoidR0 = aprR - 0.05, conoidR1 = 0.12;
const conoidTop = conoidBase.clone().addScaledVector(AX, conoidH);
{
  const Nn = nrm(0.975);
  const geos = [];
  const nf = 14;
  for (let i = 0; i < nf; i++) {
    const pts = [];
    for (let k = 0; k <= 12; k++) {
      const t = k / 12;
      const ang = (i / nf) * Math.PI * 2 + t * 1.0;
      const r = lerp(conoidR0, conoidR1, t);
      pts.push(conoidBase.clone().addScaledVector(AX, conoidH * t)
        .addScaledVector(Nn, Math.cos(ang) * r).addScaledVector(BZ, Math.sin(ang) * r));
    }
    geos.push(fixTubeWinding(tubeGeo(pts, 40, 8, (t) => 0.021 * Math.pow(Math.sin(Math.PI * clamp(t, 0, 1)), 0.25)).geo));
  }
  interior.add(new THREE.Mesh(mergeGeometries(geos), M.conoid));
  const basis = new THREE.Matrix4().makeBasis(Nn, BZ, AX);
  for (const [off, rr_] of [[conoidH + 0.035, conoidR1 - 0.01], [conoidH + 0.075, conoidR1 - 0.025]]) {
    const tg = new THREE.TorusGeometry(rr_, 0.016, 10, 64);
    tg.applyMatrix4(basis.clone().setPosition(conoidBase.clone().addScaledVector(AX, off)));
    interior.add(new THREE.Mesh(tg, M.apr));
  }
  anchors.conoid = conoidBase.clone().addScaledVector(AX, conoidH * 0.45).addScaledVector(Nn, -(conoidR0 + conoidR1) * 0.5 - 0.02).addScaledVector(BZ, -0.03);
}

const mtTh = [], MT_INSET = 0.125;
// microtubuli subpellicolari: dall'anello polare apicale verso il posteriore (~2/3 della cellula)
{
  const nmt = 22, geos = [];
  const inset = MT_INSET;
  for (let i = 0; i < nmt; i++) {
    const th0 = (i / nmt) * Math.PI * 2 + 0.07;
    const sEnd = rr(0.30, 0.36);
    const pts = [];
    const n = 90;
    for (let k = 0; k <= n; k++) {
      const s = lerp(S_APR - 0.002, sEnd, k / n);
      const th = th0 + 0.42 * (S_APR - s);
      pts.push(surfPt(s, th, inset));
    }
    const { geo } = tubeGeo(pts, 520, 12, (t) => 0.034 * Math.min(1, Math.pow(Math.min(t, 1 - t) * 300, 0.5)));
    geos.push(fixTubeWinding(geo));
    mtTh.push(th0);
  }
  interior.add(new THREE.Mesh(mergeGeometries(geos), M.mt));
}

// roptrie (poche, a clava, il collo passa nel conoide)
{
  const defs = [
    { aEnd: 0.42, bEnd: -0.30, sEnd: 0.735 },
    { aEnd: -0.30, bEnd: 0.03, sEnd: 0.765 },
  ];
  defs.forEach((d, i) => {
    const pts = [];
    const s0 = 0.985;
    for (let k = 0; k <= 10; k++) {
      const t = k / 10;
      const s = lerp(s0, d.sEnd, t);
      const w = sstep(0.15, 1.0, t);
      pts.push(cellPt(s, d.aEnd * w + (i ? -0.02 : 0.02), d.bEnd * w - 0.01));
    }
    const rf = (t) => {
      const neck = 0.045, bulb = 0.21;
      const r = lerp(neck, bulb, sstep(0.38, 0.78, t));
      const capA = Math.pow(clamp(t / 0.02, 0, 1), 0.5);
      const capB = Math.pow(clamp((1 - t) / 0.12, 0, 1), 0.5);
      return r * Math.min(capA, capB);
    };
    const { geo, curve } = tubeGeo(pts, 160, 24, rf);
    interior.add(new THREE.Mesh(fixTubeWinding(geo), M.rhoptry));
    for (let k = 0; k <= 40; k++) { const p = curve.getPointAt(k / 40); occupy(p, rf(k / 40) + 0.07); }
    if (i === 0) anchors.rhoptry = curve.getPointAt(0.8).add(new V3(0, 0.0, 0.18));
    if (i === 1) anchors.rhoptry2 = curve.getPointAt(0.82);
  });
}

// nucleo (posteriore), con involucro a doppia membrana, pori, cromatina e nucleolo
const S_NUC = 0.255;
const nucC = cellPt(S_NUC, 0.0, 0.0);
const nucB = basisAt(S_NUC);
const NR = [1.22, 0.92, 0.92];
{
  interior.add(new THREE.Mesh(ellipsoidGeo(nucC, nucB, NR[0], NR[1], NR[2], 96, 64), M.nucEnv));
  interior.add(new THREE.Mesh(ellipsoidGeo(nucC, nucB, NR[0] - 0.045, NR[1] - 0.045, NR[2] - 0.045, 96, 64), M.nucEnvIn));
  occupy(nucC, 0.0); // il nucleo è gestito a parte (ellissoide)
  // pori nucleari
  const tg = new THREE.TorusGeometry(0.05, 0.016, 8, 20);
  const n = 160;
  const im = new THREE.InstancedMesh(tg, M.pore, n);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion();
  const inv = nucB.clone().invert();
  for (let i = 0; i < n; i++) {
    const u = rr(-1, 1), ph = rr(0, Math.PI * 2), sq = Math.sqrt(1 - u * u);
    const ls = new V3(sq * Math.cos(ph), sq * Math.sin(ph), u);
    const lp = new V3(ls.x * NR[0], ls.y * NR[1], ls.z * NR[2]);
    const ln = new V3(ls.x / NR[0], ls.y / NR[1], ls.z / NR[2]).normalize();
    const p = lp.applyMatrix4(nucB).add(nucC);
    const nn = ln.applyMatrix4(new THREE.Matrix4().extractRotation(nucB)).normalize();
    q.setFromUnitVectors(new V3(0, 0, 1), nn);
    m4.compose(p.addScaledVector(nn, -0.01), q, new V3(1, 1, 1));
    im.setMatrixAt(i, m4);
  }
  interior.add(im);
  const nucl = nucC.clone().addScaledVector(tng(S_NUC), 0.28).addScaledVector(nrm(S_NUC), 0.12).addScaledVector(BZ, -0.06);
  // cromatina: eterocromatina appiattita contro l'involucro + pochi grumi interni
  const sg = new THREE.IcosahedronGeometry(1, 3);
  const nc = 46;
  const ic = new THREE.InstancedMesh(sg, M.chromatin, nc);
  const cc = new THREE.Color();
  const rot = new THREE.Matrix4().extractRotation(nucB);
  for (let i = 0; i < nc; i++) {
    const u = rr(-1, 1), ph = rr(0, Math.PI * 2), sq = Math.sqrt(1 - u * u);
    const per = i < 34;
    const f = per ? rr(0.86, 0.9) : rr(0.2, 0.55);
    const ls = new V3(sq * Math.cos(ph) * NR[0] * f, sq * Math.sin(ph) * NR[1] * f, u * NR[2] * f);
    const ln = new V3(ls.x / (NR[0] * NR[0]), ls.y / (NR[1] * NR[1]), ls.z / (NR[2] * NR[2])).applyMatrix4(rot).normalize();
    const p = ls.applyMatrix4(nucB).add(nucC);
    const r = per ? rr(0.13, 0.22) : rr(0.07, 0.11);
    if (!per && p.distanceTo(nucl) < 0.6) { i--; continue; }
    if (per) q.setFromUnitVectors(new V3(0, 0, 1), ln).multiply(new THREE.Quaternion().setFromAxisAngle(new V3(0, 0, 1), rr(0, 6)));
    else q.setFromEuler(new THREE.Euler(rr(0, 6), rr(0, 6), rr(0, 6)));
    m4.compose(p, q, per ? new V3(r * rr(1.2, 1.9), r * rr(0.8, 1.2), r * 0.38) : new V3(r * 1.4, r, r));
    ic.setMatrixAt(i, m4);
    ic.setColorAt(i, cc.setRGB(1, 1, 1).multiplyScalar(rr(0.85, 1.15)));
  }
  interior.add(ic);
  interior.add(new THREE.Mesh(ellipsoidGeo(nucl, nucB, 0.4, 0.36, 0.36, 48, 32), M.nucleolus));
  anchors.nucleus = nucC.clone().addScaledVector(tng(S_NUC), -0.55).addScaledVector(nrm(S_NUC), NR[1] * 0.93).addScaledVector(BZ, -0.25);
  anchors.nucleolus = nucl.clone().addScaledVector(BZ, 0.0);
  anchors.chromatin = nucC.clone().addScaledVector(tng(S_NUC), -0.75).addScaledVector(nrm(S_NUC), -0.45).addScaledVector(BZ, -0.45);
}
const insideNucleus = (p, pad) => {
  const l = p.clone().sub(nucC).applyMatrix4(new THREE.Matrix4().extractRotation(nucB).invert());
  return (l.x / (NR[0] + pad)) ** 2 + (l.y / (NR[1] + pad)) ** 2 + (l.z / (NR[2] + pad)) ** 2 < 1;
};

// apparato di Golgi (cisterne impilate, davanti al nucleo) + vescicole
const S_GOL = 0.392;
{
  const T = tng(S_GOL), N = nrm(S_GOL);
  const gc = cellPt(S_GOL, 0.05, -0.32);
  const basis = new THREE.Matrix4().makeBasis(T, N, BZ);
  const geos = [];
  for (let i = 0; i < 5; i++) {
    const g = new THREE.SphereGeometry(1, 40, 24);
    const sy = 0.52 - i * 0.04, sz = 0.46 - i * 0.035;
    g.applyMatrix4(new THREE.Matrix4().makeScale(0.045, sy, sz));
    const p = g.attributes.position;
    for (let k = 0; k < p.count; k++) {
      const y = p.getY(k), z = p.getZ(k);
      p.setX(k, p.getX(k) - 0.55 * (y * y + z * z) + (i - 2) * 0.12);
    }
    g.computeVertexNormals();
    g.applyMatrix4(basis.clone().setPosition(gc));
    geos.push(g);
  }
  interior.add(new THREE.Mesh(mergeGeometries(geos), M.golgi));
  occupy(gc, 0.55);
  const vg = new THREE.IcosahedronGeometry(1, 2);
  const nv = 30;
  const iv = new THREE.InstancedMesh(vg, M.golgi, nv);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < nv; i++) {
    const ang = rr(0, Math.PI * 2);
    const rim = rr(0.45, 0.62);
    const lp = new V3(rr(-0.35, 0.25) - 0.1, Math.cos(ang) * rim, Math.sin(ang) * rim * 0.9);
    const p = lp.applyMatrix4(basis.clone().setPosition(gc));
    const r = rr(0.035, 0.055);
    m4.compose(p, new THREE.Quaternion(), new V3(r, r, r));
    iv.setMatrixAt(i, m4);
  }
  interior.add(iv);
  anchors.golgi = gc.clone().addScaledVector(N, -0.05).addScaledVector(BZ, 0.2);
}

// apicoplasto: 4 membrane concentriche, sezionato dal piano di taglio
const S_API = 0.445;
{
  const c = cellPt(S_API, 0.6, 0.0);
  const b = basisAt(S_API);
  const mats = [M.apico, M.apico, M.apico, M.apico];
  for (let i = 0; i < 4; i++) {
    const d = i * 0.032;
    interior.add(new THREE.Mesh(ellipsoidGeo(c, b, 0.34 - d, 0.27 - d, 0.27 - d, 64, 40), mats[i]));
  }
  occupy(c, 0.36);
  anchors.apico = c.clone().addScaledVector(nrm(S_API), 0.1).addScaledVector(BZ, -0.02);
}

// mitocondrio (unico, tubulare, ramificato) nella metà posteriore rispetto al taglio
{
  const main = [
    cellPt(0.33, 0.85, -0.55), cellPt(0.37, 0.7, -0.75), cellPt(0.43, 0.25, -0.95),
    cellPt(0.49, -0.35, -0.9), cellPt(0.55, -0.75, -0.6), cellPt(0.61, -0.55, -0.85), cellPt(0.66, -0.1, -0.95),
  ];
  const branch = [cellPt(0.49, -0.35, -0.9), cellPt(0.47, -0.8, -0.55), cellPt(0.42, -0.95, -0.35), cellPt(0.37, -0.9, -0.5)];
  const geos = [];
  for (const pts of [main, branch]) {
    const { geo, curve } = tubeGeo(pts, 200, 18, (t) => 0.13 * Math.min(1, Math.pow(Math.min(t, 1 - t) * 30, 0.5)));
    geos.push(fixTubeWinding(geo));
    for (let k = 0; k <= 30; k++) occupy(curve.getPointAt(k / 30), 0.15);
  }
  interior.add(new THREE.Mesh(mergeGeometries(geos), M.mito));
  anchors.mito = cellPt(0.55, -0.75, -0.6).add(new V3(0, 0, 0.13));
}

// reticolo endoplasmatico: tubuli e cisterne attorno al nucleo (rugoso, con ribosomi)
const erRibo = [];
{
  const geos = [];
  const inv = nucB;
  for (let i = 0; i < 9; i++) {
    const pts = [];
    const ph0 = rr(0, Math.PI * 2), u0 = rr(-0.95, -0.1);
    const dph = rr(1.2, 2.4) * (rnd() < 0.5 ? 1 : -1), du = rr(-0.4, 0.4);
    const off = rr(0.1, 0.22);
    for (let k = 0; k <= 8; k++) {
      const t = k / 8;
      const ph = ph0 + dph * t, u = clamp(u0 + du * t + 0.08 * Math.sin(t * 7 + i), -0.98, -0.02);
      const sq = Math.sqrt(1 - u * u);
      const ls = new V3(sq * Math.cos(ph) * (NR[0] + off), sq * Math.sin(ph) * (NR[1] + off), u * (NR[2] + off));
      pts.push(ls.applyMatrix4(inv).add(nucC));
    }
    const rr0 = rr(0.035, 0.055);
    const { geo, curve } = tubeGeo(pts, 120, 10, (t) => rr0 * Math.min(1, Math.pow(Math.min(t, 1 - t) * 40, 0.5)));
    geos.push(fixTubeWinding(geo));
    for (let k = 0; k < 28; k++) {
      const t = rr(0.05, 0.95);
      const p = curve.getPointAt(t), tt = curve.getTangentAt(t);
      const r = new V3(rn(), rn(), rn()).cross(tt).normalize();
      erRibo.push(p.addScaledVector(r, rr0 + 0.018));
    }
    if (i === 2) anchors.er = curve.getPointAt(0.5);
  }
  interior.add(new THREE.Mesh(mergeGeometries(geos), M.er));
}

// micronemi: numerosi nel terzo anteriore
const mnPts = [];
{
  const g = new THREE.CapsuleGeometry(0.048, 0.2, 5, 12);
  const n = 300;
  const im = new THREE.InstancedMesh(g, M.microneme, n);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
  let placed = 0, guard = 0;
  while (placed < n && guard++ < 40000) {
    const s = rr(0.63, 0.955);
    const rmax = rad(s) - 0.22;
    if (rmax < 0.05) continue;
    const rho = rmax * Math.sqrt(rnd()), ph = rr(0, Math.PI * 2);
    const p = cellPt(s, rho * Math.cos(ph), rho * Math.sin(ph));
    if (!free(p, 0.1)) continue;
    const dir = tng(s).addScaledVector(nrm(s), rn() * 0.3).addScaledVector(BZ, rn() * 0.3).normalize();
    q.setFromUnitVectors(new V3(0, 1, 0), dir);
    const sc = rr(0.85, 1.15);
    m4.compose(p, q, new V3(sc, sc * rr(0.9, 1.3), sc));
    im.setMatrixAt(placed, m4);
    im.setColorAt(placed, c.setRGB(1, 1, 1).multiplyScalar(rr(0.8, 1.2)));
    occupy(p, 0.1);
    placed++;
    if (p.z < -0.02) mnPts.push(p.clone().add(new V3(0, 0, 0.05)));
  }
  im.count = placed;
  interior.add(im);
  anchors.microneme = nearest(mnPts, cellPt(0.70, 0.45, -0.08));
}

// granuli densi
const dgPts = [];
{
  const g = new THREE.IcosahedronGeometry(1, 3);
  const n = 34;
  const im = new THREE.InstancedMesh(g, M.dense, n);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
  let placed = 0, guard = 0;
  while (placed < n && guard++ < 20000) {
    const s = rr(0.36, 0.74);
    const rmax = rad(s) - 0.28;
    const rho = rmax * Math.sqrt(rnd()), ph = rr(0, Math.PI * 2);
    const p = cellPt(s, rho * Math.cos(ph), rho * Math.sin(ph));
    const r = rr(0.1, 0.14);
    if (!free(p, r + 0.03) || insideNucleus(p, r + 0.05)) continue;
    m4.compose(p, q.identity(), new V3(r, r, r));
    im.setMatrixAt(placed, m4);
    im.setColorAt(placed, c.setRGB(1, 1, 1).multiplyScalar(rr(0.85, 1.15)));
    occupy(p, r);
    placed++;
    if (p.z < -0.02) dgPts.push(p.clone().add(new V3(0, 0, r * 0.9)));
  }
  im.count = placed;
  interior.add(im);
  anchors.dense = nearest(dgPts, cellPt(0.5, -0.45, -0.15));
}

// granuli di amilopectina (abbondanti nel bradizoite)
const amPts = [];
{
  const g = new THREE.IcosahedronGeometry(1, 3);
  const n = 70;
  const im = new THREE.InstancedMesh(g, M.amylo, n);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
  let placed = 0, guard = 0;
  while (placed < n && guard++ < 40000) {
    const s = rr(0.035, 0.64);
    const rmax = rad(s) - 0.3;
    if (rmax < 0.05) continue;
    const rho = rmax * Math.sqrt(rnd()), ph = rr(0, Math.PI * 2);
    const p = cellPt(s, rho * Math.cos(ph), rho * Math.sin(ph));
    const r = rr(0.14, 0.26);
    if (!free(p, r + 0.03) || insideNucleus(p, r + 0.08)) continue;
    q.setFromEuler(new THREE.Euler(rr(0, 6), rr(0, 6), rr(0, 6)));
    m4.compose(p, q, new V3(r * rr(1.0, 1.35), r, r * rr(0.85, 1.1)));
    im.setMatrixAt(placed, m4);
    im.setColorAt(placed, c.setRGB(1, 1, 1).multiplyScalar(rr(0.85, 1.1)));
    occupy(p, r * 1.2);
    placed++;
    if (p.z < -0.02) amPts.push(p.clone().add(new V3(0, 0, r * 0.95)));
  }
  im.count = placed;
  interior.add(im);
  anchors.amylo = nearest(amPts, cellPt(0.1, -0.25, -0.2));
}

// ribosomi liberi + su RE
{
  const g = new THREE.IcosahedronGeometry(1, 1);
  const nFree = 1900;
  const im = new THREE.InstancedMesh(g, M.ribo, nFree + erRibo.length);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), c = new THREE.Color();
  let placed = 0, guard = 0;
  while (placed < nFree && guard++ < 200000) {
    const s = rr(0.02, 0.96);
    const rmax = rad(s) - 0.16;
    if (rmax < 0.05) continue;
    const rho = rmax * Math.sqrt(rnd()), ph = rr(0, Math.PI * 2);
    const p = cellPt(s, rho * Math.cos(ph), rho * Math.sin(ph));
    if (insideNucleus(p, 0.06)) continue;
    if (!free(p, 0.02)) continue;
    q.setFromEuler(new THREE.Euler(rr(0, 6), rr(0, 6), rr(0, 6)));
    const r = rr(0.014, 0.019);
    m4.compose(p, q, new V3(r * 1.15, r, r));
    im.setMatrixAt(placed, m4);
    im.setColorAt(placed, c.setRGB(1, 1, 1).multiplyScalar(rr(0.75, 1.25)));
    placed++;
  }
  for (const p of erRibo) {
    const r = rr(0.016, 0.022);
    m4.compose(p, q.setFromEuler(new THREE.Euler(rr(0, 6), rr(0, 6), rr(0, 6))), new V3(r * 1.15, r, r));
    im.setMatrixAt(placed, m4);
    im.setColorAt(placed, c.setRGB(1, 1, 1).multiplyScalar(rr(0.75, 1.25)));
    placed++;
  }
  im.count = placed;
  interior.add(im);
}

// ancore per la pellicola (bordo di taglio) e la visione d'insieme
anchors.pellicle = surfPt(0.70, 0.0, 0.0);
anchors.pellicleW = surfPt(0.56, 0.0, 0.0);
anchors.conoidW = anchors.conoid;

// ------------------------------------------------------------------ post-produzione
let rtScene, rtCoc, rtHalf, rtDof, bloom;
const quadGeo = new THREE.PlaneGeometry(2, 2);
const quadScene = new THREE.Scene();
const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const quad = new THREE.Mesh(quadGeo, null);
quad.frustumCulled = false;
quadScene.add(quad);
const cocMat = new THREE.ShaderMaterial({
  vertexShader: QUAD_VERT, fragmentShader: COC_FRAG, depthTest: false, depthWrite: false,
  uniforms: { tColor: { value: null }, tDepth: { value: null }, uNear: { value: 0 }, uFar: { value: 0 }, uFocus: { value: 10 }, uAperture: { value: 0 }, uMaxCoc: { value: 12 } },
});
const dofMat = new THREE.ShaderMaterial({
  vertexShader: QUAD_VERT, fragmentShader: DOF_FRAG, depthTest: false, depthWrite: false,
  uniforms: { tCoc: { value: null }, uPx: { value: new THREE.Vector2() }, uMaxCoc: { value: 12 }, uRadScale: { value: 1.0 } },
});
const mixMat = new THREE.ShaderMaterial({
  vertexShader: QUAD_VERT, fragmentShader: DOFMIX_FRAG, depthTest: false, depthWrite: false,
  uniforms: { tCoc: { value: null }, tBlur: { value: null } },
});
const finalMat = new THREE.ShaderMaterial({
  vertexShader: QUAD_VERT, fragmentShader: FINAL_FRAG, depthTest: false, depthWrite: false,
  uniforms: { tColor: { value: null }, uRes: { value: new THREE.Vector2() }, uExposure: { value: 1 }, uFade: { value: 1 }, uGrain: { value: 0.025 }, uFrame: { value: 0 }, uVignette: { value: 0.35 }, uCA: { value: 0.006 } },
});

function resize(w, h) {
  W = w; H = h;
  renderer.setPixelRatio(PR);
  renderer.setSize(w, h, false);
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  camera.aspect = w / h; camera.updateProjectionMatrix();
  const bw = Math.round(w * PR), bh = Math.round(h * PR);
  for (const rt of [rtScene, rtCoc, rtHalf, rtDof]) if (rt) rt.dispose();
  const dt = new THREE.DepthTexture(bw, bh); dt.type = THREE.UnsignedIntType;
  rtScene = new THREE.WebGLRenderTarget(bw, bh, { type: THREE.HalfFloatType, samples: params.has('nomsaa') ? 0 : 4, depthTexture: dt });
  rtCoc = new THREE.WebGLRenderTarget(bw, bh, { type: THREE.HalfFloatType, depthBuffer: false });
  rtDof = new THREE.WebGLRenderTarget(bw, bh, { type: THREE.HalfFloatType, depthBuffer: false });
  rtHalf = new THREE.WebGLRenderTarget(Math.ceil(bw / 2), Math.ceil(bh / 2), { type: THREE.HalfFloatType, depthBuffer: false });
  if (!bloom) bloom = new UnrealBloomPass(new THREE.Vector2(bw, bh), 0.35, 0.55, 0.85);
  else bloom.setSize(bw, bh);
  dofMat.uniforms.uPx.value.set(1 / Math.ceil(bw / 2), 1 / Math.ceil(bh / 2));
  finalMat.uniforms.uRes.value.set(bw, bh);
  overlay.setAttribute('viewBox', `0 0 ${w} ${h}`);
  overlay.setAttribute('width', w); overlay.setAttribute('height', h);
}

// ------------------------------------------------------------------ timeline
// Fase 1 (0–13 s): orbita completa su fondo nero.
const ORBIT_T0 = 0.0, ORBIT_T1 = 12.6;
const ORBIT_C = new V3(0, 0.15, 0);
function orbitCam(t) {
  const u = clamp((t - ORBIT_T0) / (ORBIT_T1 - ORBIT_T0), 0, 1);
  const k = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2; // ease in-out cubica
  const th = k * Math.PI * 2;
  const el = 0.22 + 0.08 * Math.sin(k * Math.PI * 2);
  const R = 21.5;
  const pos = new V3(R * Math.sin(th) * Math.cos(el), R * Math.sin(el), R * Math.cos(th) * Math.cos(el)).add(ORBIT_C);
  return { pos, tgt: ORBIT_C.clone(), fov: 35 };
}

// Fasi successive: chiavi (tempo, posizione, bersaglio, fov) con interpolazione di Hermite
const shot = (t, tgt, dir, dist) => {
  const g = new V3(...tgt), d = new V3(...dir).normalize();
  return { t, p: g.clone().addScaledVector(d, dist), g, f: 35 };
};
const KEYS = [
  { t: 12.6, p: new V3(0, 4.7 + 0.15, 20.98), g: new V3(0, 0.15, 0), f: 35 },
  shot(15.2, [1.8, 0.0, -0.2], [0.0, 0.25, 0.97], 13.8),
  shot(18.0, [5.6, -0.3, -0.15], [-0.35, 0.35, 0.87], 4.6),
  // A — apice: conoide, anello polare, microtubuli
  shot(20.0, [6.3, -0.45, -0.12], [-0.45, 0.42, 0.79], 2.75),
  shot(25.2, [6.45, -0.5, -0.12], [-0.38, 0.38, 0.84], 2.25),
  // B — terzo anteriore: roptrie, micronemi, pellicola
  shot(28.2, [3.95, 0.0, -0.3], [0.18, 0.33, 0.93], 4.9),
  shot(32.4, [3.45, 0.05, -0.3], [0.1, 0.3, 0.95], 4.6),
  // C — centro: Golgi, apicoplasto, mitocondrio, granuli densi
  shot(35.4, [-0.35, 0.3, -0.3], [0.2, 0.3, 0.93], 5.6),
  shot(39.6, [-0.85, 0.3, -0.3], [0.12, 0.28, 0.95], 5.3),
  // D — posteriore: nucleo, nucleolo, RE, amilopectina
  shot(42.6, [-3.3, 0.05, -0.3], [0.18, 0.26, 0.95], 6.2),
  shot(47.0, [-3.6, 0.0, -0.3], [0.1, 0.24, 0.97], 5.8),
  // E — visione d'insieme
  { t: 50.5, p: new V3(0.0, 1.3, 15.6), g: new V3(0.0, 0.0, -0.3), f: 35 },
  { t: 57.0, p: new V3(0.0, 1.4, 16.4), g: new V3(0.0, 0.0, -0.3), f: 35 },
];

function hermite(keys, field, t) {
  const n = keys.length;
  if (t <= keys[0].t) return keys[0][field].clone();
  if (t >= keys[n - 1].t) return keys[n - 1][field].clone();
  let i = 0; while (t > keys[i + 1].t) i++;
  const k0 = keys[i], k1 = keys[i + 1];
  const dt = k1.t - k0.t;
  const tan = (j) => {
    if (j === 0 || j === n - 1) return new V3();
    return keys[j + 1][field].clone().sub(keys[j - 1][field]).divideScalar(keys[j + 1].t - keys[j - 1].t);
  };
  const m0 = tan(i), m1 = tan(i + 1);
  const s = (t - k0.t) / dt, s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
  return k0[field].clone().multiplyScalar(h00).addScaledVector(m0, h10 * dt)
    .addScaledVector(k1[field], h01).addScaledVector(m1, h11 * dt);
}

function cameraAt(t) {
  if (t <= ORBIT_T1) return orbitCam(t);
  return { pos: hermite(KEYS, 'p', t), tgt: hermite(KEYS, 'g', t), fov: 35 };
}

// look esterno -> interno
const LOOK = {
  ext: { key: [1.0, 0.97, 0.92], keyI: 1.75, fill: [0.25, 0.5, 0.65], fillI: 0.28, rim: [0.35, 0.85, 1.0], rimI: 1.9, amb: [0.012, 0.02, 0.026], fog: [0, 0, 0], fogD: 0.0, bg: [0, 0, 0] },
  int: { key: [1.0, 0.96, 0.9], keyI: 1.35, fill: [0.18, 0.55, 0.6], fillI: 0.6, rim: [0.4, 0.9, 1.0], rimI: 1.0, amb: [0.05, 0.11, 0.13], fog: [0.014, 0.085, 0.10], fogD: 0.32, bg: [0.004, 0.022, 0.028] },
};
const KEY_DIR = new V3(-0.45, 0.65, 0.62).normalize();
const FILL_DIR = new V3(0.75, -0.35, 0.45).normalize();

// ------------------------------------------------------------------ etichette
const overlay = document.getElementById('ov');
const SVGNS = 'http://www.w3.org/2000/svg';
const LABELS = [];
function addLabel(text, sub, anchor, off, t0, t1) {
  const g = document.createElementNS(SVGNS, 'g');
  const ring = document.createElementNS(SVGNS, 'circle');
  const dot = document.createElementNS(SVGNS, 'circle');
  const line = document.createElementNS(SVGNS, 'polyline');
  const tx = document.createElementNS(SVGNS, 'text');
  const st = document.createElementNS(SVGNS, 'text');
  ring.setAttribute('r', 10); ring.setAttribute('class', 'ring');
  dot.setAttribute('r', 4.2); dot.setAttribute('class', 'dot');
  line.setAttribute('class', 'lead');
  tx.setAttribute('class', 'lt'); tx.textContent = text;
  st.setAttribute('class', 'ls'); st.textContent = sub || '';
  g.append(line, ring, dot, tx, st);
  overlay.appendChild(g);
  LABELS.push({ g, ring, dot, line, tx, st, anchor, off, t0, t1, w: 0 });
}
function measureLabels() {
  const sc = Math.min(W / 1920, H / 1080);
  for (const l of LABELS) {
    l.tx.style.fontSize = `${25 * sc}px`; l.st.style.fontSize = `${16.5 * sc}px`;
    l.w = Math.max(l.tx.getComputedTextLength(), l.st.getComputedTextLength()); l.sc0 = sc;
  }
}

// ancora scelta in base all'inquadratura: punto sui microtubuli più vicino a una posizione sullo schermo
function anchorOnScreen(points, t, sx, sy) {
  const c = cameraAt(t);
  const cam = camera.clone(); cam.position.copy(c.pos); cam.lookAt(c.tgt); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  let best = null, bd = 1e9;
  for (const p of points) {
    const q = p.clone().project(cam);
    const d = Math.hypot((q.x + 1) / 2 - sx, (1 - q.y) / 2 - sy);
    if (q.z < 1 && d < bd) { bd = d; best = p; }
  }
  return best.clone();
}
function setupLabels() {
  const A = anchors;
  const mtPts = [];
  for (const t0 of mtTh) for (let s = 0.84; s < 0.95; s += 0.005) {
    const p = surfPt(s, t0 + 0.42 * (S_APR - s), MT_INSET - 0.03);
    if (p.z < -0.05) mtPts.push(p);
  }
  A.mt = anchorOnScreen(mtPts, 23.5, 0.3, 0.2);
  // A — apice
  addLabel('Conoide', 'fibre di tubulina avvolte a spirale', A.conoid, [-250, -170], 20.0, 26.2);
  addLabel('Anello polare apicale', 'origine dei microtubuli subpellicolari', A.apr, [140, 190], 21.0, 26.2);
  addLabel('Microtubuli subpellicolari', 'citoscheletro sotto la pellicola', A.mt, [300, -90], 22.0, 26.2);
  // B — terzo anteriore
  addLabel('Roptrie', 'organelli secretori a clava', A.rhoptry, [150, -190], 28.0, 33.0);
  addLabel('Micronemi', 'numerosi nel terzo anteriore', A.microneme, [190, 170], 28.8, 33.0);
  addLabel('Pellicola', 'membrana plasmatica + complesso di membrane interno', A.pellicle, [-330, -120], 29.6, 33.0);
  // C — centro
  addLabel('Apparato di Golgi', null, A.golgi, [-260, -190], 35.0, 40.2);
  addLabel('Apicoplasto', 'plastidio non fotosintetico, 4 membrane', A.apico, [230, -120], 35.8, 40.2);
  addLabel('Mitocondrio', null, A.mito, [200, 170], 36.6, 40.2);
  addLabel('Granuli densi', null, A.dense, [-230, 190], 37.4, 40.2);
  // D — posteriore
  addLabel('Nucleo', 'involucro a doppia membrana con pori', A.nucleus, [-220, -150], 42.0, 47.6);
  addLabel('Nucleolo', null, A.nucleolus, [250, -150], 42.8, 47.6);
  addLabel('Reticolo endoplasmatico', null, A.er, [-280, 170], 43.6, 47.6);
  addLabel('Granuli di amilopectina', 'riserva di polisaccaride', A.amylo, [-150, 200], 44.4, 47.6);
  // E — visione d'insieme
  const t0 = 51.2, t1 = 56.4, dt = 0.18;
  const W_ = [
    ['Conoide', A.conoid, [120, -150]],
    ['Micronemi', A.microneme, [60, 190]],
    ['Roptrie', A.rhoptry, [40, -200]],
    ['Pellicola', A.pellicleW, [-40, -170]],
    ['Apicoplasto', A.apico, [-70, -210]],
    ['Mitocondrio', A.mito, [150, 200]],
    ['Apparato di Golgi', A.golgi, [-150, 215]],
    ['Nucleo', A.nucleus, [-160, -170]],
    ['Granuli di amilopectina', A.amylo, [70, 215]],
  ];
  W_.forEach(([tx, an, off], i) => addLabel(tx, null, an, off, t0 + i * dt, t1));
}

const proj = new V3();
function updateLabels(t) {
  const sx = W / 1920, sy = H / 1080, sc = Math.min(sx, sy);
  for (const l of LABELS) {
    const a = (t - l.t0) / 0.9;
    const out = 1 - sstep(l.t1 - 0.5, l.t1, t);
    if (a <= 0 || out <= 0) { l.g.style.display = 'none'; continue; }
    proj.copy(l.anchor).project(camera);
    if (proj.z > 1) { l.g.style.display = 'none'; continue; }
    l.g.style.display = '';
    const x = (proj.x + 1) / 2 * W, y = (1 - proj.y) / 2 * H;
    const right = l.off[0] >= 0;
    const ul = (l.w * sc / l.sc0 + 16 * sc);
    const mg = 40 * sc;
    let ex = x + l.off[0] * sc, ey = y + l.off[1] * sc;
    ex = right ? Math.min(ex, W - mg - ul) : Math.max(ex, mg + ul);
    ey = clamp(ey, 70 * sc, H - 60 * sc);
    const ux = right ? ex + ul : ex - ul;
    // tratto: ancora -> gomito -> sottolineatura
    const seg1 = Math.hypot(ex - x, ey - y), seg2 = ul, tot = seg1 + seg2;
    const dp = sstep(0.12, 0.65, a);
    l.line.setAttribute('points', `${x},${y} ${ex},${ey} ${ux},${ey}`);
    l.line.style.strokeDasharray = `${tot}`;
    l.line.style.strokeDashoffset = `${tot * (1 - dp)}`;
    l.line.style.strokeWidth = 1.6 * sc;
    const ds = sstep(0.0, 0.25, a);
    l.dot.setAttribute('cx', x); l.dot.setAttribute('cy', y); l.dot.setAttribute('r', 4.2 * sc * ds);
    l.ring.setAttribute('cx', x); l.ring.setAttribute('cy', y); l.ring.setAttribute('r', (6 + 6 * ds) * sc);
    l.ring.style.opacity = 0.55 * ds;
    const to = sstep(0.45, 1.0, a);
    const tx0 = right ? ex + 8 * sc : ex - 8 * sc;
    l.tx.setAttribute('x', tx0); l.tx.setAttribute('y', ey - 10 * sc + (1 - to) * 6 * sc);
    l.tx.setAttribute('text-anchor', right ? 'start' : 'end');
    l.tx.style.fontSize = `${25 * sc}px`;
    l.tx.style.opacity = to;
    l.st.setAttribute('x', tx0); l.st.setAttribute('y', ey + 22 * sc);
    l.st.setAttribute('text-anchor', right ? 'start' : 'end');
    l.st.style.fontSize = `${16.5 * sc}px`;
    l.st.style.opacity = to * 0.95;
    l.g.style.opacity = out;
  }
}

// titoli
const titleEl = document.getElementById('title');
const sectEl = document.getElementById('sect');
const noteEl = document.getElementById('note');
function updateTitles(t) {
  titleEl.style.opacity = sstep(1.0, 2.2, t) * (1 - sstep(7.2, 8.4, t));
  sectEl.style.opacity = sstep(17.4, 18.4, t) * (1 - sstep(23.0, 24.0, t));
  noteEl.style.opacity = sstep(51.5, 52.5, t) * (1 - sstep(56.0, 56.8, t));
  const s = Math.min(W / 1920, H / 1080);
  document.documentElement.style.setProperty('--s', s);
}

// ------------------------------------------------------------------ frame
const tmpV = new V3();
function lerpArr(a, b, k) { return new V3(lerp(a[0], b[0], k), lerp(a[1], b[1], k), lerp(a[2], b[2], k)); }
function renderAt(t, frame = 0) {
  t = clamp(t, 0, DURATION);
  const cam = cameraAt(t);
  camera.position.copy(cam.pos);
  camera.lookAt(cam.tgt);
  camera.fov = cam.fov;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();

  // taglio
  const cut = sstep(14.2, 17.6, t);
  G.uCut.value = cut;
  interior.visible = t > 13.4;

  // luci e atmosfera
  const k = sstep(14.0, 18.5, t);
  const E = LOOK.ext, I = LOOK.int;
  const vm = new THREE.Matrix3().setFromMatrix4(camera.matrixWorldInverse);
  // luci solidali alla camera: direzioni già in spazio vista
  G.uKeyDir.value.copy(KEY_DIR);
  G.uFillDir.value.copy(FILL_DIR);
  G.uKeyCol.value.copy(lerpArr(E.key, I.key, k)).multiplyScalar(lerp(E.keyI, I.keyI, k));
  G.uFillCol.value.copy(lerpArr(E.fill, I.fill, k)).multiplyScalar(lerp(E.fillI, I.fillI, k));
  G.uRimCol.value.copy(lerpArr(E.rim, I.rim, k)).multiplyScalar(lerp(E.rimI, I.rimI, k));
  G.uAmb.value.copy(lerpArr(E.amb, I.amb, k));
  G.uFogCol.value.copy(lerpArr(E.fog, I.fog, k));
  G.uFogDen.value = lerp(E.fogD, I.fogD, k) * (1 - 0.75 * sstep(48.0, 51.0, t));
  G.uFogStart.value = cam.pos.distanceTo(cam.tgt) - 0.4;
  const bg = lerpArr(E.bg, I.bg, k * (1 - sstep(48.5, 51.5, t)));
  renderer.setClearColor(new THREE.Color(bg.x, bg.y, bg.z), 1);

  // profondità di campo
  const focus = cam.pos.distanceTo(cam.tgt);
  const sc = H * PR / 1080;
  const close = sstep(17.0, 19.5, t) * (1 - sstep(47.5, 50.5, t));
  cocMat.uniforms.uFocus.value = focus;
  cocMat.uniforms.uAperture.value = lerp(5.0, 26.0, close) * sc;
  const maxCoc = params.has('nodof') ? 0.5 : lerp(7.0, 16.0, close) * sc;
  cocMat.uniforms.uMaxCoc.value = maxCoc;
  dofMat.uniforms.uMaxCoc.value = maxCoc * 0.5;
  dofMat.uniforms.uRadScale.value = 0.6 * sc;

  // render
  renderer.setRenderTarget(rtScene);
  renderer.clear();
  renderer.render(scene, camera);

  cocMat.uniforms.tColor.value = rtScene.texture;
  cocMat.uniforms.tDepth.value = rtScene.depthTexture;
  cocMat.uniforms.uNear.value = camera.near; cocMat.uniforms.uFar.value = camera.far;
  quad.material = cocMat; renderer.setRenderTarget(rtCoc); renderer.render(quadScene, quadCam);
  dofMat.uniforms.tCoc.value = rtCoc.texture;
  quad.material = dofMat; renderer.setRenderTarget(rtHalf); renderer.render(quadScene, quadCam);
  mixMat.uniforms.tCoc.value = rtCoc.texture; mixMat.uniforms.tBlur.value = rtHalf.texture;
  quad.material = mixMat; renderer.setRenderTarget(rtDof); renderer.render(quadScene, quadCam);
  bloom.strength = lerp(0.42, 0.32, k);
  bloom.render(renderer, null, rtDof, 0, false);

  finalMat.uniforms.tColor.value = rtDof.texture;
  finalMat.uniforms.uExposure.value = lerp(1.05, 1.15, k);
  finalMat.uniforms.uFade.value = sstep(0.0, 1.2, t) * (1 - sstep(56.2, 57.0, t));
  finalMat.uniforms.uFrame.value = frame;
  quad.material = finalMat; renderer.setRenderTarget(null); renderer.render(quadScene, quadCam);

  updateLabels(t);
  updateTitles(t);
}

// ------------------------------------------------------------------ avvio
async function start() {
  if (CAPTURE) resize(parseInt(params.get('w') || '1920', 10), parseInt(params.get('h') || '1080', 10));
  else resize(window.innerWidth, window.innerHeight);
  await document.fonts.ready;
  setupLabels();
  measureLabels();
  // compila tutto (anche l'interno) prima del primo frame
  interior.visible = true;
  renderer.compile(scene, camera);
  window.__renderAt = (t, f) => { renderAt(t, f); return true; };
  window.__duration = DURATION;
  window.__ready = true;
  if (CAPTURE) return;

  window.addEventListener('resize', () => { resize(window.innerWidth, window.innerHeight); measureLabels(); });
  document.fonts.addEventListener('loadingdone', () => measureLabels());
  let t0 = performance.now() - (parseFloat(params.get('t') || '0') * 1000);
  let paused = false, pauseT = 0, frame = 0;
  const bar = document.getElementById('bar');
  const loop = () => {
    const now = performance.now();
    let t = paused ? pauseT : ((now - t0) / 1000) % DURATION;
    renderAt(t, frame++);
    bar.style.width = `${(t / DURATION) * 100}%`;
    requestAnimationFrame(loop);
  };
  window.addEventListener('keydown', (e) => {
    const cur = paused ? pauseT : ((performance.now() - t0) / 1000) % DURATION;
    if (e.code === 'Space') { paused = !paused; if (paused) pauseT = cur; else t0 = performance.now() - pauseT * 1000; e.preventDefault(); }
    if (e.code === 'ArrowRight' || e.code === 'ArrowLeft') {
      const nt = clamp(cur + (e.code === 'ArrowRight' ? 3 : -3), 0, DURATION - 0.01);
      if (paused) pauseT = nt; else t0 = performance.now() - nt * 1000;
    }
  });
  document.getElementById('prog').addEventListener('click', (e) => {
    const nt = (e.clientX / window.innerWidth) * DURATION;
    if (paused) pauseT = nt; else t0 = performance.now() - nt * 1000;
  });
  loop();
}
start();
