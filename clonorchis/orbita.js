/*
 * Clonorchis sinensis adulto su fondo nero, camera in orbita.
 *
 * Un solo verme vivo, appoggiato su un piano invisibile, ripreso da una camera
 * che gli gira attorno con un'elevazione di circa 35-50 gradi.
 *
 * Corpo: "spina" di NS nodi calcolata in JS (allungamento e contrazione,
 * onde peristaltiche dall'avanti all'indietro, testa che si solleva e
 * sonda a destra e a sinistra, flessioni laterali lente). Nello shader il
 * corpo è una sezione lenticolare spazzata lungo la spina (ray marching di
 * una funzione distanza), con ventosa orale subterminale e acetabolo.
 *
 * Interno: il corpo è trattato come un mezzo torbido. Ogni raggio che entra
 * attraversa lo spessore e accumula luce diffusa e assorbimento dai tessuti:
 * parenchima traslucido rosato, utero convoluto pieno di uova bruno-scure,
 * due testicoli profondamente ramificati in tandem nel terzo posteriore,
 * ovario, ricettacolo seminale, vitellari granulari ai lati del terzo medio,
 * ciechi intestinali, ventose muscolari, vescica escretrice. La luce che
 * arriva a ogni campione è attenuata con un'approssimazione di diffusione
 * (distanza dalla superficie verso la luce, sezione ellittica locale).
 *
 * Superficie: tegumento bagnato (Fresnel, riflessi GGX e di due softbox).
 *
 * Misure in mm. Lunghezza 15 mm, larghezza massima 3,7 mm (adulto: 10-25 x
 * 3-5 mm). Spessore, colori dei tessuti vivi e ritmo dei movimenti sono stime
 * basate su foto e video di esemplari, non misure.
 */
(function (global) {
  'use strict';

  const NS = 22;

  // ------------------------------------------------------------ vettori
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const len = (a) => Math.hypot(a[0], a[1], a[2]);
  const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
  function rot(v, k, ang) {
    const c = Math.cos(ang), s = Math.sin(ang), kv = cross(k, v), kd = dot(k, v) * (1 - c);
    return [v[0] * c + kv[0] * s + k[0] * kd, v[1] * c + kv[1] * s + k[1] * kd, v[2] * c + kv[2] * s + k[2] * kd];
  }
  function hash1(n) { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
  function noise1(t, seed) {
    const i = Math.floor(t), f = t - i;
    const a = hash1(i + seed * 57.31), b = hash1(i + 1 + seed * 57.31);
    const u = f * f * f * (f * (f * 6 - 15) + 10);
    return (a + (b - a) * u) * 2 - 1;
  }
  const fbm1 = (t, s) => 0.62 * noise1(t, s) + 0.28 * noise1(t * 2.13 + 5.3, s + 1.7) + 0.1 * noise1(t * 4.37 + 1.1, s + 3.1);

  // ------------------------------------------------------------ corpo
  const BODY = {
    L0: 15.0,     // lunghezza a riposo (mm)
    W: 1.85,      // semilarghezza massima
    T: 0.3,       // semispessore massimo
    cup: 0.035,   // margini appena incurvati verso il ventre
  };
  // profilo della larghezza: anteriore affusolato, massimo tra 0,45 e 0,65, posteriore arrotondato
  // (come nel preparato colorato: avantcorpo che si restringe ma punta smussata, coda larga e tonda)
  function profW(u) {
    u = clamp(u, 0, 1);
    const a = 0.2 + 0.8 * Math.pow(Math.sin(Math.PI / 2 * clamp(u / 0.52, 0, 1)), 1.3);
    const tp = 1 - 0.15 * Math.pow(smooth(0.62, 1.0, u), 1.5);
    const e = 1 - clamp((1 - u) / 0.107, 0, 1);
    return Math.max(a * tp * Math.sqrt(Math.max(1 - e * e, 0)), 0.03);
  }

  // movimento: tutto è funzione del tempo, nessuno stato
  // allungamento globale: estensione lenta, contrazione più rapida
  function extE(t) {
    const cyc = (t / 3.7 + 0.15 * fbm1(t * 0.2, 5)) % 1;
    const extShape = cyc < 0.68 ? smooth(0, 0.68, cyc) : 1 - smooth(0.68, 1, cyc);
    return 0.27 * (extShape - 0.45) + 0.03 * fbm1(t * 0.5, 6);
  }
  // avanzamento a ventose alterne: mentre il corpo si allunga tiene la parte posteriore
  // (acetabolo e corpo che fa attrito), mentre si accorcia tiene la ventosa orale
  let LOCO = false;
  function gripHead(t) {                    // 1 = ventosa orale attaccata, 0 = presa posteriore
    const dE = (extE(t + 0.05) - extE(t - 0.05)) / 0.1;
    return smooth(-0.03, 0.05, -dE);
  }
  function poseBody(t) {
    const L0 = BODY.L0;
    const E = extE(t);
    // la testa si abbassa in ~0,4 s prima di attaccarsi; dopo il distacco si risolleva in ~0,8 s
    let g = 0;
    if (LOCO) {
      let gp = 0, gf = 0;
      for (let k = 0; k <= 4; k++) { gp += gripHead(t - 0.2 * k) / 5; gf += gripHead(t + 0.1 * k) / 5; }
      g = Math.max(gp, gf);
    }
    const st = [], us = [];
    for (let i = 0; i < NS; i++) {
      const u = 1 - i / (NS - 1);
      us.push(u);
      // onda peristaltica che corre dall'estremità anteriore a quella posteriore
      const wave = 0.12 * Math.sin(2 * Math.PI * (1.3 * u - 0.42 * t)) + 0.05 * Math.sin(2 * Math.PI * (2.4 * u - 0.7 * t) + 1.0);
      const reg = 0.35 + 0.65 * smooth(0.75, 0.05, u);        // l'avantcorpo si allunga di più
      st.push(1 + E * reg + wave * (0.5 + 0.5 * smooth(0.9, 0.2, u)));
    }
    // curvatura (rad/mm) e beccheggio (sollevamento della testa)
    const bendSlow = 0.06 * fbm1(t * 0.13, 11);
    // la testa sonda ai lati e si alza a tratti; quando la ventosa orale è attaccata sta giù
    const headYaw = 1.2 * fbm1(t * 0.32 + 4.0, 12) * (1 - 0.6 * g);
    const headLift = 0.6 * smooth(-0.35, 0.6, fbm1(t * 0.27 + 9.0, 13)) * (1 - g);
    const roll = 0.35 * fbm1(t * 0.4 + 2.0, 14);
    const kap = [], pit = [], rol = [];
    let headNorm = 0;
    for (let i = 0; i < NS; i++) headNorm += smooth(0.42, 0.04, us[i]);
    headNorm = headNorm * L0 / (NS - 1);
    for (let i = 0; i < NS; i++) {
      const u = us[i];
      const hs = smooth(0.42, 0.04, u);
      const trav = 0.085 * Math.sin(2 * Math.PI * (0.9 * u - 0.23 * t) + 1.3) * smooth(1.0, 0.5, u);
      kap.push(bendSlow + trav + headYaw * hs / headNorm);
      pit.push(headLift * Math.pow(smooth(0.4, 0.08, u), 1.4) + 0.08 * smooth(0.88, 1.0, u) * (0.5 + 0.5 * Math.sin(t * 0.7)));
      rol.push(roll * smooth(0.45, 0.05, u));
    }
    // integrazione da un punto d'appoggio a metà corpo (u = 0,55) verso le due estremità
    const anchor = Math.round((1 - 0.55) * (NS - 1));
    const heading0 = 0.35 * fbm1(t * 0.06, 21) - 0.2;
    const pos = new Array(NS), tan = new Array(NS);
    const segLen = (i) => L0 / (NS - 1) * 0.5 * (st[i] + st[i + 1]);  // tra i e i+1
    pos[anchor] = [0, BODY.T * 0.95, 0];
    const dirAt = (th, ph) => [Math.cos(ph) * Math.cos(th), Math.sin(ph), Math.cos(ph) * Math.sin(th)];
    let th = heading0;
    tan[anchor] = dirAt(th, pit[anchor]);
    for (let i = anchor; i < NS - 1; i++) {                // verso la testa
      const ds = segLen(i);
      th += 0.5 * (kap[i] + kap[i + 1]) * ds;
      const ph = 0.5 * (pit[i] + pit[i + 1]);
      const d = dirAt(th, ph);
      pos[i + 1] = add(pos[i], mul(d, ds));
      tan[i + 1] = d;
    }
    th = heading0;
    for (let i = anchor; i > 0; i--) {                       // verso la coda
      const ds = segLen(i - 1);
      th -= 0.5 * (kap[i] + kap[i - 1]) * ds;
      const ph = 0.5 * (pit[i] + pit[i - 1]);
      const d = dirAt(th, ph);
      pos[i - 1] = sub(pos[i], mul(d, ds));
      tan[i - 1] = d;
    }
    // asse della larghezza: orizzontale, poi torsione attorno alla tangente
    const Ns = [], wsc = [], tsc = [];
    for (let i = 0; i < NS; i++) {
      const T = norm(tan[i]);
      let N = norm(cross([0, 1, 0], T));
      N = rot(N, T, rol[i]);
      Ns.push(N);
      wsc.push(1 / Math.sqrt(st[i]));                         // volume circa costante
      tsc.push(Math.pow(st[i], -0.35));
    }
    let Lcur = 0;
    for (let i = 0; i < NS - 1; i++) Lcur += len(sub(pos[i + 1], pos[i]));
    // contrazione: rughe e margini ondulati più marcati
    const contr = clamp(-E / 0.12, 0, 1);
    return { pos, Ns, wsc, tsc, Lcur, contr };
  }
  // punto di presa: media pesata tra ventosa orale e corpo posteriore (u 0,33–0,86)
  function gripPoint(P, g) {
    const head = mul(add(P.pos[NS - 1], P.pos[NS - 2]), 0.5);
    let post = [0, 0, 0];
    for (let i = 3; i <= 14; i++) post = add(post, P.pos[i]);
    post = mul(post, 1 / 12);
    return add(mul(head, g), mul(post, 1 - g));
  }
  // spostamento nel piano: il punto che tiene resta fermo; tabella precalcolata (deterministica)
  const LT0 = -1, LDT = 1 / 120;
  let locoTab = null;
  function locoOffset(t) {
    if (!locoTab) {
      locoTab = [[0, 0]];
      let X = [0, 0], Pa = poseBody(LT0);
      const n = Math.ceil((DUR + 2) / LDT);
      for (let k = 0; k < n; k++) {
        const ta = LT0 + k * LDT, tb = ta + LDT;
        const Pb = poseBody(tb), g = gripHead(ta + 0.5 * LDT);
        const d = sub(gripPoint(Pb, g), gripPoint(Pa, g));
        X = [X[0] - d[0], X[1] - d[2]];
        locoTab.push(X);
        Pa = Pb;
      }
    }
    const f = clamp((t - LT0) / LDT, 0, locoTab.length - 1.001);
    const k = Math.floor(f), a = f - k;
    const A = locoTab[k], B = locoTab[k + 1];
    return [A[0] + (B[0] - A[0]) * a, 0, A[1] + (B[1] - A[1]) * a];
  }
  function pose(t) {
    const P = poseBody(t);
    if (LOCO) {
      const o = locoOffset(t);
      for (let i = 0; i < NS; i++) P.pos[i] = add(P.pos[i], o);
    }
    return P;
  }

  // ------------------------------------------------------------ camera
  const DUR = 20;
  const FOV = 30, FILL0 = 0.74;    // campo verticale (gradi), frazione del quadro occupata al massimo
  // distanza che fa stare tutto il verme nel quadro, vista da direzione fissata
  function fitDist(P, target, dir, r, u, aspect, fill) {
    const th = Math.tan(FOV * Math.PI / 360);
    const FILL = fill || FILL0;
    let need = 0;
    for (let i = 0; i < NS; i += 1) {
      const w = BODY.W * profW(1 - i / (NS - 1)) * P.wsc[i];
      for (const s of [-1, 0, 1]) {
        const p = add(P.pos[i], mul(P.Ns[i], s * w));
        const q = sub(p, target);
        const x = Math.abs(dot(q, r)), y = Math.abs(dot(q, u)), z = dot(q, dir);
        // q visto da target - dir*D: ndc = lato / ((D + z) * tan)
        need = Math.max(need, x / (aspect * th * FILL) - z, y / (th * FILL) - z);
      }
    }
    return need;
  }
  function camBase(t) {
    const az = -0.6 + 2 * Math.PI * t / DUR;                 // un giro completo
    const el = (42 + 8 * Math.sin(2 * Math.PI * t / DUR + 0.8) + 1.5 * fbm1(t * 0.3, 31)) * Math.PI / 180;
    // bersaglio: baricentro del verme mediato su ±1 s (la camera non insegue ogni scatto della testa)
    let target = [0, 0, 0];
    for (let k = -2; k <= 2; k++) {
      const P = pose(t + k * 0.5);
      let c = [0, 0, 0];
      for (let i = 0; i < NS; i++) c = add(c, P.pos[i]);
      target = add(target, mul(c, 1 / NS / 5));
    }
    target = add(target, [0.3 * fbm1(t * 0.2, 32), 0, 0.3 * fbm1(t * 0.2, 33)]);
    const back = [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
    const f = mul(back, -1);
    const r = norm(cross(f, [0, 1, 0]));
    const u = cross(r, f);
    return { target, back, f, r, u };
  }
  function camera(t, aspect) {
    aspect = aspect || 16 / 9;
    const B = camBase(t);
    // distanza: richiesta dall'inquadratura, mediata su ±2,4 s con la direzione di ciascun istante
    let dist = 0;
    for (let k = -6; k <= 6; k++) {
      const tk = t + k * 0.4, Bk = k === 0 ? B : camBase(tk);
      const wk = 0.5 + 0.5 * Math.cos(Math.PI * k / 7);
      dist += Math.max(fitDist(pose(tk), Bk.target, Bk.f, Bk.r, Bk.u, aspect), 17) * wk;
    }
    dist = Math.min(dist / 7.0, 34);
    const pos = add(B.target, mul(B.back, dist));
    return { pos, f: B.f, r: B.r, u: B.u, target: B.target, focus: dist };
  }

  // camera ferma: una sola posizione per tutta la clip, verme disteso in orizzontale nel quadro
  const fixedCache = {};
  function cameraFissa(aspect, side) {
    aspect = aspect || 16 / 9;
    const key = aspect.toFixed(4) + '|' + side + '|' + LOCO;
    if (fixedCache[key]) return fixedCache[key];
    let target = [0, 0, 0], axis = [0, 0, 0], n = 0;
    const Ps = [];
    for (let t = 0; t < DUR; t += 0.25) {
      const P = pose(t);
      Ps.push(P);
      let c = [0, 0, 0];
      for (let i = 0; i < NS; i++) c = add(c, P.pos[i]);
      target = add(target, mul(c, 1 / NS));
      axis = add(axis, sub(P.pos[0], P.pos[NS - 1]));
      n++;
    }
    target = mul(target, 1 / n);
    const heading = Math.atan2(axis[2], axis[0]);
    const az = heading + side * Math.PI / 2;
    const el = 60 * Math.PI / 180;
    const back = [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
    const f = mul(back, -1);
    const r = norm(cross(f, [0, 1, 0]));
    const u = cross(r, f);
    // centra l'ingombro di tutta la clip (percorso compreso)
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const P of Ps) for (let i = 0; i < NS; i++) {
      const w = BODY.W * profW(1 - i / (NS - 1)) * P.wsc[i];
      for (const sgn of [-1, 1]) {
        const q = sub(add(P.pos[i], mul(P.Ns[i], sgn * w)), target);
        const x = dot(q, r), y = dot(q, u);
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      }
    }
    target = add(target, add(mul(r, 0.5 * (x0 + x1)), mul(u, 0.5 * (y0 + y1))));
    let dist = 0;
    for (const P of Ps) dist = Math.max(dist, fitDist(P, target, f, r, u, aspect, 0.86));
    const pos = add(target, mul(back, dist));
    return (fixedCache[key] = { pos, f, r, u, target, focus: dist });
  }

  // ------------------------------------------------------------ shader
  const VS = `#version 300 es
in vec2 aPos; void main(){ gl_Position = vec4(aPos,0.,1.); }`;

  const FS_SCENE = `#version 300 es
precision highp float;
precision highp int;
out vec4 outColor;
#define NS ${NS}
uniform vec2 uRes;
uniform vec2 uPix;
uniform float uTime;
uniform vec3 uCamPos;
uniform mat3 uCamRot;      // destra, su, avanti
uniform float uTanH;       // tan(metà del campo verticale)
uniform vec4 uSp[NS];      // nodo, scala larghezza
uniform vec4 uNw[NS];      // asse larghezza, scala spessore
uniform vec4 uBnd;         // sfera d'ingombro
uniform vec4 uBody;        // W, T, L0, Lcur
uniform vec4 uBody2;       // coppa, contrazione, -, -

const float PI = 3.14159265;
// luci direzionali fisse nel mondo (y in alto)
const vec3 LK = normalize(vec3(-0.55, 1.0, 0.45));   // principale, ampia, dall'alto
const vec3 LR = normalize(vec3(0.7, 0.42, -0.75));   // controluce radente
const vec3 LF = normalize(vec3(0.5, 0.75, 0.9));     // riempimento
const vec3 CK = vec3(1.0, 0.97, 0.92)*2.8;
const vec3 CR = vec3(0.92, 0.95, 1.0)*0.7;
const vec3 CF = vec3(0.95, 0.96, 1.0)*0.9;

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
vec2 grad2(vec2 p){ float a = hash2(p)*6.2831853; return vec2(cos(a), sin(a)); }
float gnoise2(vec2 p){
  vec2 i = floor(p), f = fract(p);
  vec2 u = f*f*f*(f*(f*6.0 - 15.0) + 10.0);
  float a = dot(grad2(i), f), b = dot(grad2(i + vec2(1, 0)), f - vec2(1, 0));
  float c = dot(grad2(i + vec2(0, 1)), f - vec2(0, 1)), d = dot(grad2(i + vec2(1, 1)), f - vec2(1, 1));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y)*1.4;
}
float gfbm2(vec2 p){
  const mat2 M = mat2(0.8, 0.6, -0.6, 0.8);
  float a = 0.0, w = 0.6;
  for (int i = 0; i < 3; i++){ a += w*gnoise2(p); p = M*p*2.02 + 3.1; w *= 0.5; }
  return a;
}
float fbm2(vec2 p){ float a = 0.0, w = 0.55; for(int i=0;i<3;i++){ a += w*vnoise2(p); p = p*2.03 + 1.7; w *= 0.5; } return a/0.9625; }

// ---------------------------------------------------------------- forma
float profW(float u){
  u = clamp(u, 0.0, 1.0);
  // anteriore: si restringe nel terzo anteriore ma la punta resta smussata (ventosa orale)
  float a = 0.2 + 0.8*pow(sin(1.5707963*clamp(u/0.52, 0.0, 1.0)), 1.3);
  // posteriore: resta largo e si chiude con un arrotondamento di ~1,6 mm, senza spigolo
  float tp = 1.0 - 0.15*pow(smoothstep(0.62, 1.0, u), 1.5);
  float e = 1.0 - clamp((1.0 - u)/0.107, 0.0, 1.0);
  return max(a*tp*sqrt(max(1.0 - e*e, 0.0)), 0.03);
}
// fattore che trasforma la sezione ellittica in lenticolare (margini sottili)
float lensK(float xn){ return 0.18 + 0.82*sqrt(max(1.0 - xn*xn, 0.0)); }
float profT(float u){
  float t = 0.42 + 0.58*smoothstep(0.03, 0.42, u)*(1.0 - 0.45*smoothstep(0.72, 1.0, u));
  t += 0.12*exp(-pow((u - 0.03)/0.03, 2.0));           // ventosa orale (appena rilevata)
  // la coda si chiude anche in spessore, come in larghezza
  float e = 1.0 - clamp((1.0 - u)/0.107, 0.0, 1.0);
  return t*max(sqrt(max(1.0 - e*e, 0.0)), 0.15);
}
vec3 spP(int i){
  if (i < 0) return 2.0*uSp[0].xyz - uSp[1].xyz;
  if (i > NS-1) return 2.0*uSp[NS-1].xyz - uSp[NS-2].xyz;
  return uSp[i].xyz;
}

struct Fr { vec3 c; vec3 T; vec3 N; vec3 B; float u; float ws; float ts; };

// distanza dal corpo; fr: riferimento locale (punto della spina e assi), loc: x, y (con coppa), oltre l'estremità
float sdBody(vec3 p, out Fr fr, out vec3 loc){
  float bd = 1e9; int bi = 0; float bh = 0.0;
  for (int i = 0; i < NS-1; i++){
    vec3 a = uSp[i].xyz, b = uSp[i+1].xyz;
    vec3 pa = p - a, ba = b - a;
    float h = clamp(dot(pa,ba)/dot(ba,ba), 0.0, 1.0);
    vec3 d = pa - ba*h; float dd = dot(d,d);
    if (dd < bd){ bd = dd; bi = i; bh = h; }
  }
  vec3 P0 = spP(bi-1), P1 = spP(bi), P2 = spP(bi+1), P3 = spP(bi+2);
  vec3 c0 = P1, c1 = 0.5*(P2 - P0), c2 = P0 - 2.5*P1 + 2.0*P2 - 0.5*P3, c3 = 0.5*(P3 - P0) + 1.5*(P1 - P2);
  float h = bh;
  vec3 Cb = c0 + bh*(c1 + bh*(c2 + bh*c3));
  for (int k = 0; k < 3; k++){
    vec3 C = c0 + h*(c1 + h*(c2 + h*c3));
    vec3 D1 = c1 + h*(2.0*c2 + 3.0*h*c3);
    h = clamp(h - dot(C - p, D1)/max(dot(D1, D1), 1e-4), -0.5, 1.5);
  }
  vec3 Ch = c0 + h*(c1 + h*(c2 + h*c3));
  if (dot(Ch - p, Ch - p) > dot(Cb - p, Cb - p)) h = bh;
  float over = 0.0; vec3 c, T;
  float araw = float(bi) + h;
  if (araw <= 0.0){ c = uSp[0].xyz; T = normalize(uSp[1].xyz - c); over = max(-dot(p - c, T), 0.0); araw = 0.0; }
  else if (araw >= float(NS-1)){ c = uSp[NS-1].xyz; T = normalize(c - uSp[NS-2].xyz); over = max(dot(p - c, T), 0.0); araw = float(NS-1); }
  else { c = c0 + h*(c1 + h*(c2 + h*c3)); T = normalize(c1 + h*(2.0*c2 + 3.0*h*c3)); }
  float a = araw/float(NS-1);
  int j0 = min(int(floor(araw)), NS-2);
  float fh = araw - float(j0);
  vec3 N = mix(uNw[j0].xyz, uNw[j0+1].xyz, fh); N = normalize(N - T*dot(N, T));
  vec3 B = cross(T, N);
  float ws = mix(uSp[j0].w, uSp[j0+1].w, fh), ts = mix(uNw[j0].w, uNw[j0+1].w, fh);
  fr = Fr(c, T, N, B, 1.0 - a, ws, ts);
  vec3 q = p - c;
  float x = dot(q, N), y = dot(q, B), u = 1.0 - a;
  float L = uBody.w, contr = uBody2.y;
  float hw = max(uBody.x*profW(u)*ws, 0.05);
  // margini non perfettamente regolari, diversi sui due lati
  hw *= 1.0 + 0.035*gnoise2(vec2(u*uBody.z*1.3, sign(x)*4.0 + uTime*0.05)) + 0.015*gnoise2(vec2(u*uBody.z*5.0, sign(x)*7.0));
  float ht = uBody.y*profT(u)*ts;
  // rughe trasversali dove il corpo è contratto (scala di larghezza > 1)
  float lc = clamp((ws - 1.0)*7.0, 0.0, 1.0);
  ht *= 1.0 + (0.006 + 0.03*lc + 0.01*contr)*gnoise2(vec2(u*uBody.z*2.6 + 0.5*sin(x*1.3), x*0.7));
  float xc = clamp(x, -hw, hw), xn = xc/hw;
  // margini incurvati e ondulati (festoni) che si accentuano nella contrazione
  float ruf = (0.03 + 0.09*contr)*smoothstep(0.08, 0.3, u)*xn*xn*xn*xn;
  y -= uBody2.x*xc*xc + ruf*sin(u*L*2.6 + uTime*1.1 + 1.3*sign(x)) ;
  // acetabolo (u ~ 0,2) sulla faccia ventrale
  float sv = (u - 0.2)*uBody.z;
  float vs = exp(-(x*x + sv*sv)/(0.32*0.32));
  float hty = (y < 0.0) ? ht + uBody.y*0.55*vs : ht*(1.0 + 0.1*vs);
  hty *= lensK(xn);
  vec3 q3 = vec3(x, y, over), r3 = vec3(hw, hty, max(hw, hty)*1.05);
  float k0 = length(q3/r3), k1 = max(length(q3/(r3*r3)), 1e-5);
  float d = k0*(k0 - 1.0)/k1;
  d = max(d, -(length(vec3(x, sv, y + hty + 0.03)) - 0.14));          // cavità dell'acetabolo
  // bocca subterminale ventrale nella ventosa orale
  float so = u*uBody.z;
  d = max(d, -(length(vec3(x*1.2, so - 0.12, y + hty*0.35)) - 0.11));
  loc = vec3(x, y, over);
  return d;
}
float mapD(vec3 p){ Fr f; vec3 l; return sdBody(p, f, l); }
vec3 calcNormal(vec3 p, float e){
  const vec2 k = vec2(1, -1);
  return normalize(k.xyy*mapD(p + k.xyy*e) + k.yyx*mapD(p + k.yyx*e) + k.yxy*mapD(p + k.yxy*e) + k.xxx*mapD(p + k.xxx*e));
}

// ---------------------------------------------------------------- organi
// coordinate "a riposo": v (mm dall'estremità anteriore), w (mm dall'asse), z (frazione dello spessore)
// restituisce coefficiente di diffusione (scalare) e di assorbimento (rgb) per mm
void tissue(float u, float xn, float yn, vec3 pp, out float ss, out vec3 sa){
  float L0 = uBody.z, W = uBody.x;
  float hwr = W*profW(u);
  float v = u*L0, w = xn*hwr, ay = abs(yn), axn = abs(xn);
  // parenchima: traslucido, crema-rosato con chiazze di pigmento più calde (come negli esemplari freschi)
  float mott = vnoise(pp*vec3(2.2, 3.0, 3.0));
  float cell = vnoise(pp*vec3(26.0, 30.0, 30.0));                 // grana cellulare fine
  float fib = vnoise(vec3(pp.x*1.2, pp.y*16.0, pp.z*16.0));       // fasci muscolari longitudinali
  float warm = smoothstep(0.35, 0.75, vnoise(pp*vec3(0.7, 1.1, 1.1) + 11.0));
  ss = (0.42 + 0.3*mott + 0.22*(cell - 0.5))*(0.85 + 0.3*fib);
  ss *= 0.55 + 0.45*smoothstep(1.0, 0.45, max(ay, axn));            // margini più trasparenti
  sa = mix(vec3(0.05, 0.24, 0.42), vec3(0.06, 0.36, 0.7), warm)*(0.85 + 0.3*vnoise(pp*1.3 + 5.0));
  // ventosa orale: coppa muscolare attorno alla bocca
  float dos = length(vec3(v - 0.34, w*1.05, yn*0.32));
  float os = smoothstep(0.36, 0.3, dos)*smoothstep(0.1, 0.17, dos);
  // faringe
  float ph = smoothstep(0.17, 0.12, length(vec2((v - 0.78)*0.9, w)));
  // acetabolo, sul lato ventrale
  float dvs = length(vec3(v - 0.2*L0, w, (yn + 0.35)*0.3));
  float vs = smoothstep(0.3, 0.24, dvs)*smoothstep(0.07, 0.13, dvs);
  float mus = max(os*0.6, max(ph*0.7, vs));
  ss += 0.7*mus; sa += vec3(0.08, 0.3, 0.45)*mus;
  // esofago e ciechi: biforcazione a ~1,3 mm, tubi laterali fino quasi alla coda
  float cx = hwr*0.6*smoothstep(1.05, 1.9, v) + 0.05*sin(v*2.1) + 0.06*(vnoise2(vec2(v*1.5, sign(w)*3.0)) - 0.5);
  float tube = length(vec2(abs(w) - cx, yn*uBody.y*0.9));
  float cae = (1.0 - smoothstep(0.065, 0.1, tube))*smoothstep(0.85, 1.05, v)*(1.0 - smoothstep(0.93, 0.97, u));
  sa += vec3(0.9, 1.35, 1.8)*cae*(0.6 + 0.6*vnoise(pp*vec3(3.0, 8.0, 8.0))); ss -= 0.1*cae;
  // vitellari: follicoli granulari ai lati del terzo medio
  float vreg = smoothstep(0.64, 0.72, axn)*(1.0 - smoothstep(0.93, 0.99, axn))
             *smoothstep(0.23, 0.29, u)*(1.0 - smoothstep(0.53, 0.58, u))*(1.0 - smoothstep(0.55, 0.85, ay));
  float gr = vnoise(pp*16.0)*0.55 + vnoise(pp*34.0)*0.45;
  float vit = vreg*smoothstep(0.48, 0.62, gr);
  ss += 1.5*vit; sa += vec3(0.65, 1.25, 2.1)*vit;
  // utero: anse trasversali convolute, piene di uova, tra acetabolo e ovario
  float uc = (u - 0.215)/0.37;
  float env = 0.5*sqrt(max(sin(PI*clamp(uc, 0.0, 1.0)), 0.0)) + 0.13*gfbm2(vec2(v*1.1, w*0.9) + 3.0) + 0.09*gnoise2(vec2(v*2.6, w*2.0) + 8.0);
  float ureg = smoothstep(0.0, 0.08, uc)*(1.0 - smoothstep(0.9, 1.0, uc))*(1.0 - smoothstep(env - 0.1, env + 0.04, axn));
  // tratto terminale (metraterm) fino al poro genitale davanti all'acetabolo
  float met = (1.0 - smoothstep(0.05, 0.09, length(vec2(w - 0.05*sin(v*4.0), 0.0))))*smoothstep(0.155, 0.17, u)*(1.0 - smoothstep(0.21, 0.23, u));
  // anse: tubo ripiegato ottenuto da una fase deformata in due direzioni
  vec2 qv = vec2(v, w);
  float n1 = gfbm2(qv*vec2(1.1, 1.4) + 7.0 + yn*vec2(0.35, 0.25)), n2 = gfbm2(qv*vec2(1.2, 1.3) + 21.0 - yn*vec2(0.25, 0.35));
  // anse larghe ~0,2 mm separate da sottili spazi di parenchima (isolinee di un campo liscio)
  float tb1 = 1.0 - smoothstep(0.18, 0.4, abs(fract(n1*2.6) - 0.5));
  float tb2 = 1.0 - smoothstep(0.28, 0.4, abs(fract(n2*2.0 + 0.3) - 0.5));
  float coil = max(tb1, tb2*0.35);
  // anse che sporgono un poco oltre il campo uterino
  float outer = (1.0 - smoothstep(env, env + 0.15, axn))*smoothstep(0.0, 0.08, uc)*(1.0 - smoothstep(0.92, 1.0, uc));
  float core = 1.0 - smoothstep(0.0, env + 0.05, axn);
  float ud = max(max(ureg*(0.22 + 0.68*coil + 0.2*core), outer*coil*0.6), met*0.8)*(1.0 - smoothstep(0.6, 0.9, ay));
  // uova più scure verso il poro genitale, a grumi
  float eggs = (0.8 + 0.4*vnoise(pp*40.0))*(0.75 + 0.5*smoothstep(0.9, 0.2, uc))*(0.8 + 0.5*smoothstep(0.45, 0.75, vnoise(pp*5.0 + 3.0)));
  ss += 0.9*ud; sa += vec3(3.8, 8.0, 14.0)*ud*eggs;
  // ovario: piccolo, lobato, sulla linea mediana
  vec2 dov = vec2((v - 0.6*L0)*1.1, w + 0.05);
  float ova = 1.0 - smoothstep(0.24, 0.3, length(dov) - 0.05*sin(atan(dov.y, dov.x)*3.0));
  // ricettacolo seminale: ovale, a lato dell'ovario
  float rs = 1.0 - smoothstep(0.85, 1.0, length(vec2((v - 0.645*L0)/0.42, (w - 0.32)/0.3)));
  ova *= 1.0 - smoothstep(0.5, 0.8, ay); rs *= 1.0 - smoothstep(0.55, 0.8, ay);
  ss += 0.8*ova + 0.45*rs; sa += vec3(0.05, 0.12, 0.25)*ova + vec3(0.06, 0.1, 0.14)*rs;
  // testicoli: due masse profondamente ramificate, in tandem. Pochi rami principali che
  // partono da un nucleo, curvi e irregolari, si biforcano e finiscono in lobi
  float tes = 0.0;
  for (int k = 0; k < 2; k++){
    float uk = (k == 0) ? 0.715 : 0.855;
    float sk = float(k)*3.7;
    vec2 d = vec2(v - uk*L0, w);
    float R = hwr*0.9;
    vec2 dn = vec2(d.x/(R*0.62), d.y/R);
    dn += 0.12*vec2(gnoise2(dn*1.7 + sk), gnoise2(dn*1.7 + sk + 9.0));
    float r = length(dn);
    float ang = atan(dn.y, dn.x);
    float nb = 5.0 + float(k);
    float aw = ang*nb/(2.0*PI) + 0.5*gnoise2(vec2(r*2.2, sk)) + sk*0.13;
    float fa = abs(fract(aw) - 0.5);
    float fork = smoothstep(0.45, 0.7, r);
    float fa2 = abs(fa - 0.15*fork);
    float id = hash2(vec2(floor(aw), sk));
    float lenk = 0.68 + 0.32*id;
    float lob = 0.75 + 0.5*vnoise2(vec2(r*8.0, floor(aw)*3.0 + sk));
    float th = 0.21*(1.0 - 0.4*r)*lob*(1.0 + 0.5*smoothstep(lenk - 0.18, lenk - 0.03, r));
    float arm = (1.0 - smoothstep(th*0.15, th*1.25, fa2*max(r, 0.3)*2.0))*(1.0 - smoothstep(lenk - 0.15, lenk + 0.05, r));
    float core = 1.0 - smoothstep(0.12, 0.4, r);
    tes = max(tes, max(arm, core)*(0.8 + 0.2*vnoise(pp*14.0 + sk)));
  }
  tes *= 1.0 - smoothstep(0.35, 0.8, ay);
  ss += 0.75*tes; sa += vec3(0.03, 0.1, 0.26)*tes;
  // vescica escretrice: canale chiaro a S nell'estremità posteriore
  float exb = (1.0 - smoothstep(0.05, 0.09, abs(w - 0.15*sin(v*1.6))))*smoothstep(0.89, 0.93, u)*(1.0 - smoothstep(0.95, 0.975, u));
  ss -= 0.35*exb*(1.0 - tes);
  ss = max(ss, 0.12);
}

// distanza di uscita da un'ellisse (semiassi r) partendo da o (interno) in direzione d
float exitEll(vec2 o, vec2 d, vec2 r){
  vec2 oi = o/r, di = d/r;
  float A = dot(di, di), B = dot(oi, di), C = dot(oi, oi) - 1.0;
  if (A < 1e-6) return 8.0;
  return (-B + sqrt(max(B*B - A*C, 0.0)))/A;
}
float hg(float c, float g){ float g2 = g*g; return (1.0 - g2)/(4.0*PI*pow(1.0 + g2 - 2.0*g*c, 1.5)); }


void main(){
  vec2 fc = gl_FragCoord.xy + uPix;
  vec2 ndc = (fc/uRes)*2.0 - 1.0;
  float aspect = uRes.x/uRes.y;
  vec3 rd = normalize(uCamRot*vec3(ndc.x*aspect*uTanH, ndc.y*uTanH, 1.0));
  vec3 ro = uCamPos;
  vec3 col = vec3(0.0);
  float depth = 1e3;
  // sfera d'ingombro
  vec3 oc = ro - uBnd.xyz; float b = dot(oc, rd); float c = dot(oc, oc) - uBnd.w*uBnd.w;
  float hb = b*b - c;
  if (hb > 0.0){
    float t = max(-b - sqrt(hb), 0.0), tmax = -b + sqrt(hb);
    bool hit = false;
    Fr fr; vec3 loc;
    for (int i = 0; i < 110; i++){
      vec3 p = ro + rd*t;
      float d = sdBody(p, fr, loc);
      if (d < 0.0015){ hit = true; break; }
      t += d*0.8;
      if (t > tmax) break;
    }
    if (hit){
      vec3 p = ro + rd*t;
      depth = t;
      vec3 n = calcNormal(p, 0.003);
      vec3 V = -rd;
      // ---- volume: dal punto d'ingresso fino all'uscita, nel riferimento locale
      float u0 = fr.u;
      vec3 q0 = p - fr.c;
      float hw0 = max(uBody.x*profW(u0)*fr.ws, 0.05), ht0 = uBody.y*profT(u0)*fr.ts;
      vec2 o2 = vec2(dot(q0, fr.N), dot(q0, fr.B));
      vec2 d2 = vec2(dot(rd, fr.N), dot(rd, fr.B));
      float sEx = min(exitEll(o2*0.98, d2, vec2(hw0, ht0*1.15)), 2.2) + 0.02;
      const int NV = 26;
      float dt = sEx/float(NV);
      float jit = hash2(gl_FragCoord.xy + fract(uTime*7.13)*vec2(41.0, 17.0));
      vec3 Tr = vec3(1.0), Lacc = vec3(0.0);
      vec3 lN[3]; vec3 lC[3];
      lN[0] = LK; lN[1] = LR; lN[2] = LF; lC[0] = CK; lC[1] = CR; lC[2] = CF;
      float L = uBody.w, cup = uBody2.x;
      for (int i = 0; i < NV; i++){
        vec3 ps = p + rd*(dt*(float(i) + jit));
        vec3 q = ps - fr.c;
        float x = dot(q, fr.N), yr = dot(q, fr.B), z = dot(q, fr.T);
        float uz = u0 - z/L;
        float u = clamp(uz, 0.0, 1.0);
        float hw = max(uBody.x*profW(u)*fr.ws, 0.05), ht = uBody.y*profT(u)*fr.ts;
        float xc = clamp(x, -hw, hw);
        float y = yr - cup*xc*xc;
        float xn = x/hw;
        float hte = ht*lensK(clamp(xn, -1.0, 1.0));
        float yn = y/hte;
        // oltre le estremità: dentro la calotta (stessa forma della distanza)
        float ov = max(max(-uz, uz - 1.0), 0.0)*L/(max(hw, hte)*1.05);
        if (xn*xn + yn*yn + ov*ov > 1.06) continue;
        float ss; vec3 sa;
        tissue(u, xn, y/ht, vec3(uz*uBody.z, x/fr.ws, y/fr.ts), ss, sa);
        // luce che arriva al campione: attenuazione per diffusione (colore dal coefficiente efficace)
        vec3 sEff = sqrt(3.0*sa*(sa + vec3(ss*0.45)));
        vec3 Lin = vec3(0.0);
        for (int k = 0; k < 3; k++){
          vec3 ld = lN[k];
          float lx = dot(ld, fr.N), ly = dot(ld, fr.B);
          // distanza fino alla superficie verso la luce: faccia (sopra/sotto) o margine laterale
          float sy = (hte - y*sign(ly))/max(abs(ly), 0.05);
          float sx = (hw - x*sign(lx))/max(abs(lx), 0.05);
          float s = max(min(sy, sx), 0.0);
          float cosT = dot(ld, rd);
          float phs = 0.75/(4.0*PI) + 0.25*hg(-cosT, 0.4);
          Lin += lC[k]*exp(-sEff*s)*phs;
        }
        // luce diffusa più volte (approssimazione), dal lato più vicino
        float sNear = hte*(1.0 - abs(yn));
        Lin += vec3(0.05)*exp(-sEff*sNear);
        vec3 ext = sa + vec3(ss*0.55);
        vec3 att = exp(-ext*dt);
        Lacc += Tr*ss*Lin*(vec3(1.0) - att)/max(ext, vec3(1e-3))*3.2;
        Tr *= att;
      }
      col = Lacc;
      // tegumento opaco: solo diffusione, nessun riflesso speculare (rivela rughe e rilievi)
      vec3 teg = vec3(0.0);
      for (int k = 0; k < 3; k++) teg += lC[k]*max(dot(n, lN[k])*0.8 + 0.2, 0.0);
      col += teg*vec3(0.05, 0.042, 0.036);
    }
  }
  outColor = vec4(col, depth);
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
uniform float uFocus;
uniform float uAper;

float hash2(vec2 p){ vec3 p3 = fract(vec3(p.xyx)*0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x+p3.y)*p3.z); }
vec3 aces(vec3 x){ return clamp((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14), 0.0, 1.0); }
void main(){
  vec2 uv = gl_FragCoord.xy/uOut;
  vec2 tx = 1.0/uIn;
  vec4 c0 = texture(uHdr, uv);
  float d0 = c0.a*uInvN;
  // profondità di campo leggera: raccolta su un disco con raggio dal cerchio di confusione
  float coc = clamp(abs(d0 - uFocus)/max(d0, 1.0)*uAper, 0.0, 4.0);
  vec3 acc = c0.rgb; float wsum = 1.0;
  if (coc > 0.35){
    for (int i = 0; i < 12; i++){
      float a = float(i)*2.39996 + hash2(gl_FragCoord.xy)*6.28;
      float r = sqrt((float(i) + 0.5)/12.0)*coc;
      vec4 s = texture(uHdr, uv + vec2(cos(a), sin(a))*r*tx);
      acc += s.rgb; wsum += 1.0;
    }
  }
  vec3 c = acc/wsum*uInvN;
  c = aces(c*uExpo);
  c = pow(c, vec3(1.0/2.2));
  // grana e vignettatura leggere
  float nz = hash2(gl_FragCoord.xy + fract(uTime*7.31)*vec2(311.0, 173.0)) - 0.5;
  c += nz*0.012*(0.4 + c);
  vec2 cc = uv - 0.5;
  c *= 1.0 - 0.25*dot(cc, cc);
  outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}`;

  // ------------------------------------------------------------ WebGL
  function compile(gl, type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('Shader: ' + gl.getShaderInfoLog(s));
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

  function create(canvas, opts) {
    const given = {};
    for (const [k, v] of Object.entries(opts || {})) if (v !== undefined && v !== null) given[k] = v;
    opts = Object.assign({ inW: 1280, inH: 720, outW: 1920, outH: 1080, exposure: 0.55, fovDeg: 30, aperture: 12, cam: 'orbita', camSide: 1, avanza: false }, given);
    LOCO = !!opts.avanza;
    canvas.width = opts.outW; canvas.height = opts.outH;
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, alpha: false });
    if (!gl) throw new Error('WebGL2 non disponibile');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float mancante');
    const scene = program(gl, FS_SCENE), post = program(gl, FS_POST);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    let tex = null, fbo = null;
    function alloc(w, h) {
      if (tex) { gl.deleteTexture(tex); gl.deleteFramebuffer(fbo); }
      opts.inW = w; opts.inH = h;
      tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer float non supportato');
    }
    alloc(opts.inW, opts.inH);
    const linear = gl.getExtension('OES_texture_float_linear');
    if (linear) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    }

    const spArr = new Float32Array(NS * 4), nwArr = new Float32Array(NS * 4);
    let lastCam = null;
    function drawScene(t, pix) {
      const P = pose(t);
      const cam = opts.cam === 'fissa' ? cameraFissa(opts.outW / opts.outH, opts.camSide) : camera(t, opts.outW / opts.outH);
      lastCam = cam;
      let c = [0, 0, 0];
      for (let i = 0; i < NS; i++) {
        spArr.set([...P.pos[i], P.wsc[i]], i * 4);
        nwArr.set([...P.Ns[i], P.tsc[i]], i * 4);
        c = add(c, P.pos[i]);
      }
      c = mul(c, 1 / NS);
      let R = 0;
      for (let i = 0; i < NS; i++) R = Math.max(R, len(sub(P.pos[i], c)));
      R += BODY.W * 1.1 + 0.6;
      const U = scene.U;
      gl.useProgram(scene.p);
      gl.uniform2f(U.uRes, opts.inW, opts.inH);
      gl.uniform2f(U.uPix, pix ? pix[0] : 0, pix ? pix[1] : 0);
      gl.uniform1f(U.uTime, t);
      gl.uniform3fv(U.uCamPos, cam.pos);
      gl.uniformMatrix3fv(U.uCamRot, false, [...cam.r, ...cam.u, ...cam.f]);
      gl.uniform1f(U.uTanH, Math.tan(opts.fovDeg * Math.PI / 360));
      gl.uniform4fv(U.uSp, spArr); gl.uniform4fv(U.uNw, nwArr);
      gl.uniform4f(U.uBnd, c[0], c[1], c[2], R);
      gl.uniform4f(U.uBody, BODY.W, BODY.T, BODY.L0, P.Lcur);
      gl.uniform4f(U.uBody2, BODY.cup, P.contr, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    function render(t, sub, shutter) {
      sub = sub || 1; shutter = shutter || 1 / 60;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, opts.inW, opts.inH);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      if (sub > 1) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); } else gl.disable(gl.BLEND);
      const PX = sub === 2 ? [[-0.25, 0.25], [0.25, -0.25]] : [[-0.125, -0.375], [0.375, -0.125], [0.125, 0.375], [-0.375, 0.125]];
      for (let s = 0; s < sub; s++) drawScene(t + (sub > 1 ? (s / (sub - 1) - 0.5) * shutter : 0), sub > 1 ? PX[s % PX.length] : null);
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, opts.outW, opts.outH);
      gl.useProgram(post.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(post.U.uHdr, 0);
      gl.uniform2f(post.U.uOut, opts.outW, opts.outH);
      gl.uniform2f(post.U.uIn, opts.inW, opts.inH);
      gl.uniform1f(post.U.uInvN, 1 / sub);
      gl.uniform1f(post.U.uExpo, opts.exposure);
      gl.uniform1f(post.U.uTime, t);
      gl.uniform1f(post.U.uFocus, lastCam.focus);
      gl.uniform1f(post.U.uAper, opts.aperture);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    function readRGB() {
      const w = opts.outW, h = opts.outH, px = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
      const rgb = new Uint8Array(w * h * 3);
      for (let i = 0, j = 0; i < px.length; i += 4, j += 3) { rgb[j] = px[i]; rgb[j + 1] = px[i + 1]; rgb[j + 2] = px[i + 2]; }
      return rgb;
    }
    function finish() { gl.finish(); }
    return { gl, render, readRGB, finish, setInternal: alloc, opts };
  }

  global.ClonorchisOrbita = { create, pose, camera, cameraFissa, setAvanza: (v) => { LOCO = !!v; locoTab = null; }, BODY, NS, DUR, profW };
})(typeof window !== 'undefined' ? window : globalThis);
