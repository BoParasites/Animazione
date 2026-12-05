// Materiali: tegumento (avorio, leggermente traslucido, vellutato per i
// microtrichi, lucido perché umido) e uncini (sclerotizzati, ambrati).

import * as THREE from 'three';

const TISSUE_VERT_PARS = /* glsl */`
attribute vec2 aUV;
attribute vec4 aInfo;
attribute vec3 aExtra;
attribute vec3 aRest;
varying vec2 vUV;
varying vec4 vInfo;
varying vec3 vExtra;
varying vec3 vRest;
`;

const TISSUE_FRAG_PARS = /* glsl */`
varying vec2 vUV;
varying vec4 vInfo;
varying vec3 vExtra;
varying vec3 vRest;
uniform vec3 uIvory;
uniform float uBump;
uniform vec3 uParen;
uniform vec3 uUterus;
uniform vec3 uTransColor;
uniform float uTransScale;
uniform float uTransPower;
uniform float uTransDistort;
uniform float uWrapScale;
uniform float uUterusAmt;

float h11(float n) { return fract(sin(n) * 43758.5453123); }

float hash13(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float vnoise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash13(i), hash13(i + vec3(1, 0, 0)), u.x), mix(hash13(i + vec3(0, 1, 0)), hash13(i + vec3(1, 1, 0)), u.x), u.y),
             mix(mix(hash13(i + vec3(0, 0, 1)), hash13(i + vec3(1, 0, 1)), u.x), mix(hash13(i + vec3(0, 1, 1)), hash13(i + vec3(1, 1, 1)), u.x), u.y), u.z) - 0.5;
}
// fbm che si spegne quando il dettaglio scende sotto il pixel (niente sfarfallio)
float fbmLod(vec3 p, float px) {
  float s = 0.0, a = 0.5;
  for (int o = 0; o < 4; o++) {
    s += a * vnoise(p) * (1.0 - smoothstep(0.2, 0.55, px));
    p = p * 2.03 + 7.1; px *= 2.03; a *= 0.5;
  }
  return s;
}
vec3 perturbN(vec3 pos, vec3 n, float h) {
  vec3 dpx = dFdx(pos), dpy = dFdy(pos);
  float dhx = dFdx(h), dhy = dFdy(h);
  vec3 r1 = cross(dpy, n), r2 = cross(n, dpx);
  float det = dot(dpx, r1);
  vec3 g = sign(det) * (dhx * r1 + dhy * r2);
  return normalize(abs(det) * n - g);
}

// Utero ramificato delle proglottidi gravide: tronco mediano e 7–13 rami
// laterali per lato, che si biforcano verso il margine.
// u: 0..1 lungo la proglottide, v: -1..1 sulla larghezza, asp = l / (w/2).
float uterusMask(float u, float v, float seed, float nb, float asp) {
  float av = abs(v);
  float inU = smoothstep(0.05, 0.11, u) * (1.0 - smoothstep(0.88, 0.95, u));
  float m = (1.0 - smoothstep(0.055, 0.095, av)) * inU;
  float side = v >= 0.0 ? 1.0 : -1.0;
  float sd = seed * 37.0 + side * 11.0;
  float f = (u - 0.1) / 0.8 * nb - 0.5;
  float k0 = floor(f + 0.5);
  for (int dk = -1; dk <= 1; dk++) {
    float kk = k0 + float(dk);
    if (kk < 0.0 || kk > nb - 1.0) continue;
    float uk = 0.1 + 0.8 * (kk + 0.5 + (h11(sd + kk * 1.7) - 0.5) * 0.3) / nb;
    float bend = (h11(sd + kk * 3.1) - 0.5) * 0.16;
    float reach = 0.74 + 0.14 * h11(sd + kk * 5.3);
    float ub = uk + bend * av * av + 0.012 * sin(av * 13.0 + kk * 2.3) / max(asp, 0.5);
    float du = abs(u - ub) * asp;
    float av0 = reach * (0.5 + 0.15 * h11(sd + kk * 7.9));
    float off = max(0.0, av - av0) * 0.36;
    float wid = 0.10 * (1.0 - 0.45 * av);
    float along = smoothstep(reach + 0.06, reach - 0.08, av) * smoothstep(0.03, 0.10, av);
    float b = (1.0 - smoothstep(wid * 0.15, wid * 1.3, abs(du - off))) * along;
    m = max(m, b);
  }
  return m;
}
`;

const TISSUE_COLOR = /* glsl */`
  float maturity = vInfo.x;
  float gravid = smoothstep(0.74, 0.84, maturity);
  vec3 alb = uIvory;
  float transMod = 1.0;
  if (gravid > 0.0) {
    float um = uterusMask(vUV.x, vUV.y, vInfo.y, vInfo.z, vInfo.w);
    vec3 g = mix(uParen, uUterus, um);
    alb = mix(alb, g, gravid * uUterusAmt);
    transMod = mix(1.0, 1.0 - 0.75 * um, gravid);
  }
  // poro genitale: piccola depressione più scura sul margine
  float pside = sign(vExtra.z);
  float pu = abs(vExtra.z);
  float pamp = smoothstep(0.28, 0.5, maturity);
  if (pamp > 0.0 && pu > 0.0 && vUV.y * pside > 0.0) {
    float d = length(vec2((vUV.x - pu) * vInfo.w, (abs(vUV.y) - 0.965) * 1.0));
    alb *= 1.0 - 0.38 * pamp * (1.0 - smoothstep(0.035, 0.07, d));
  }
  // variazioni lente del colore (tessuto non uniforme)
  {
    vec3 q = vRest * vec3(0.9, 1.6, 1.6);
    float pxq = length(fwidth(q));
    float blot = fbmLod(q * 1.7, pxq * 1.7);
    alb *= 1.0 + 0.10 * blot;
    alb.b *= 1.0 - 0.05 * blot;
  }
  diffuseColor.rgb *= alb;
`;

// grana fine del tegumento: rughe trasversali (più fitte lungo l'asse) e
// irregolarità; ampiezza in mm, svanisce quando è sotto la risoluzione
const TISSUE_BUMP = /* glsl */`
  {
    vec3 q = vRest * (vInfo.x < -0.04 ? vec3(15.0) : vec3(26.0, 9.0, 9.0));
    float px = length(fwidth(q));
    float hb = fbmLod(q, px) * uBump;
    normal = perturbN(-vViewPosition, normal, hb);
  }
`;

const TISSUE_AO = /* glsl */`
  #include <aomap_fragment>
  float aoV = vExtra.y;
  reflectedLight.indirectDiffuse *= aoV;
  reflectedLight.indirectSpecular *= mix(1.0, aoV, 0.8);
  reflectedLight.directDiffuse *= mix(1.0, aoV, 0.5);
  reflectedLight.directSpecular *= mix(1.0, aoV, 0.5);
`;

const TRANSLUCENCY = /* glsl */`
  #if NUM_DIR_LIGHTS > 0
  {
    vec3 transAcc = vec3(0.0);
    vec3 Vv = normalize(vViewPosition);
    vec3 Ld; vec3 Hh; float tr; float nl; float wrap;
    #pragma unroll_loop_start
    for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
      Ld = directionalLights[ i ].direction;
      Hh = normalize(Ld + normal * uTransDistort);
      tr = pow(saturate(dot(Vv, -Hh)), uTransPower);
      nl = dot(normal, Ld);
      wrap = saturate((nl + 0.5) / 1.5) - saturate(nl);
      transAcc += directionalLights[ i ].color * (tr * uTransScale * THINNESS * transMod + wrap * uWrapScale);
    }
    #pragma unroll_loop_end
    outgoingLight += transAcc * diffuseColor.rgb * uTransColor;
  }
  #endif
  #include <opaque_fragment>
`;

function srgb(hex) { return new THREE.Color(hex); }   // three converte in lineare

export function createTissueMaterial() {
  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.46,
    metalness: 0.0,
    sheen: 0.55,
    sheenRoughness: 0.5,
    sheenColor: new THREE.Color(0xfff1e0),
    clearcoat: 0.18,
    clearcoatRoughness: 0.38,
    envMapIntensity: 0.55,
  });
  const uniforms = {
    uIvory: { value: srgb(0xeee3cf) },
    uParen: { value: srgb(0xe2d6c1) },
    uUterus: { value: srgb(0xf7f0e3) },
    uTransColor: { value: srgb(0xffc39a) },
    uTransScale: { value: 1.25 },
    uTransPower: { value: 3.0 },
    uTransDistort: { value: 0.35 },
    uWrapScale: { value: 0.22 },
    uUterusAmt: { value: 0.38 },
    uBump: { value: 0.006 },
  };
  mat.userData.uniforms = uniforms;
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\n' + TISSUE_VERT_PARS)
      .replace('#include <begin_vertex>', '#include <begin_vertex>\n vUV = aUV; vInfo = aInfo; vExtra = aExtra; vRest = aRest;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\n' + TISSUE_FRAG_PARS)
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n' + TISSUE_BUMP)
      .replace('#include <color_fragment>', '#include <color_fragment>\n' + TISSUE_COLOR)
      .replace('#include <aomap_fragment>', TISSUE_AO)
      .replace('#include <opaque_fragment>', TRANSLUCENCY.replace('THINNESS', 'vExtra.x'));
  };
  mat.customProgramCacheKey = () => 'tissue-v2';
  return mat;
}

export function createHookMaterial() {
  const mat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(0xd8b47a),
    roughness: 0.24,
    metalness: 0.0,
    clearcoat: 0.8,
    clearcoatRoughness: 0.12,
    envMapIntensity: 0.9,
    specularIntensity: 1.0,
  });
  const uniforms = {
    uTransColor: { value: srgb(0xffb060) },
    uTransScale: { value: 1.1 },
    uTransPower: { value: 2.5 },
    uTransDistort: { value: 0.3 },
    uWrapScale: { value: 0.15 },
  };
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uTransColor; uniform float uTransScale; uniform float uTransPower; uniform float uTransDistort; uniform float uWrapScale;')
      .replace('#include <opaque_fragment>', 'float transMod = 1.0;\n' + TRANSLUCENCY.replace('THINNESS', '0.55'));
  };
  mat.customProgramCacheKey = () => 'hook-v1';
  return mat;
}
