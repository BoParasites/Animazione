// Shader condivisi: superfici "molecolari" (puntinato multiscala con bump),
// reticolo di tubulina, sezione/dissolvenza lungo il piano di taglio,
// e post-produzione (profondità di campo, composito finale).

export const NOISE = /* glsl */ `
float hash13(vec3 p3){ p3 = fract(p3 * .1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
vec3 hash33(vec3 p3){ p3 = fract(p3 * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yxz + 33.33); return fract((p3.xxy + p3.yxx) * p3.zyx); }
float vnoise(vec3 p){
  vec3 i = floor(p); vec3 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash13(i), hash13(i + vec3(1,0,0)), f.x),
                 mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), f.x),
                 mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), f.x), f.y), f.z);
}
// un "granulo" per cella, centro jitterato, profilo morbido (1-d²)²
// h: altezza 0..1, g: gradiente di h rispetto a p, id: valore casuale della cella
void dotCellG(vec3 p, out float h, out vec3 g, out float id){
  vec3 i = floor(p); vec3 f = fract(p) - 0.5;
  vec3 hh = hash33(i);
  vec3 c = (hh - 0.5) * 0.3;
  float r = 0.36 + 0.12 * hh.x;
  vec3 dv = (f - c) / r;
  float m = max(0.0, 1.0 - dot(dv, dv));
  h = m * m;
  g = -4.0 * m * dv / r;
  id = hash13(i * 1.37 + 3.1);
}
`;

export const BIO_VERT = /* glsl */ `
varying vec3 vWorld;
varying vec3 vN;
varying vec3 vVP;
varying vec2 vUv;
varying vec3 vIC;
void main(){
  vec4 lp = vec4(position, 1.0);
  vec3 ln = normal;
  #ifdef USE_INSTANCING
    lp = instanceMatrix * lp;
    ln = transpose(inverse(mat3(instanceMatrix))) * ln;
  #endif
  vec4 wp = modelMatrix * lp;
  vWorld = wp.xyz;
  vec4 vp = viewMatrix * wp;
  vVP = vp.xyz;
  vN = normalize(normalMatrix * ln);
  vUv = uv;
  #ifdef USE_INSTANCING_COLOR
    vIC = instanceColor;
  #else
    vIC = vec3(1.0);
  #endif
  gl_Position = projectionMatrix * vp;
}
`;

export const BIO_FRAG = /* glsl */ `
varying vec3 vWorld;
varying vec3 vN;
varying vec3 vVP;
varying vec2 vUv;
varying vec3 vIC;

// per materiale
uniform vec3 uColA;   // fondo tra i granuli
uniform vec3 uColB;   // granuli principali
uniform vec3 uColC;   // accento 1
uniform vec3 uColD;   // accento 2
uniform vec2 uAccP;   // probabilità accenti
uniform float uFreq;  // granuli per µm (ottava base)
uniform float uBump;
uniform float uSpec;
uniform float uGloss;
uniform float uRimK;
uniform vec3 uEmis;
uniform float uMode;  // 0 nessuna faccia posteriore, 1 guscio cavo, 2 sezione piena
uniform vec3 uCapA;
uniform vec3 uCapB;
uniform float uCutOn;
uniform float uLattice;
uniform vec2 uLat;    // protofilamenti, lunghezza subunità (µm)
uniform float uRidge;
uniform float uBackDim;

// globali
uniform vec3 uKeyDir;
uniform vec3 uKeyCol;
uniform vec3 uFillDir;
uniform vec3 uFillCol;
uniform vec3 uRimCol;
uniform float uRimPow;
uniform vec3 uAmb;
uniform vec3 uFogCol;
uniform float uFogDen;
uniform float uFogStart;
uniform float uCut;
uniform vec4 uCutPlane;
uniform vec3 uEdgeCol;

${NOISE}

vec3 perturbNormal(vec3 pos, vec3 n, float h){
  vec3 sx = dFdx(pos); vec3 sy = dFdy(pos);
  vec3 r1 = cross(sy, n); vec3 r2 = cross(n, sx);
  float det = dot(sx, r1);
  vec2 dh = vec2(dFdx(h), dFdy(h));
  vec3 g = sign(det) * (dh.x * r1 + dh.y * r2);
  return normalize(abs(det) * n - g);
}

// puntinato multiscala: le ottave troppo piccole sullo schermo svaniscono.
// Restituisce colore, altezza (per l'occlusione) e gradiente (per la normale), senza derivate di schermo.
const mat3 ROT = mat3(0.80, 0.36, -0.48, -0.60, 0.48, -0.64, 0.0, 0.80, 0.60);
const mat3 ROT2 = mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.0, 0.48, 0.64, 0.60);
void speckle(vec3 p, out float h, out vec3 grad, out vec3 col){
  float px = max(length(fwidth(p)), 1e-6);
  col = mix(uColA, uColB, 0.62);
  h = 0.0; grad = vec3(0.0);
  float f = uFreq;
  vec3 q = p;
  mat3 R = mat3(1.0);
  for (int o = 0; o < 3; o++){
    float cellPx = 1.0 / (f * px);
    float w = smoothstep(1.6, 4.0, cellPx);
    if (w > 0.002){
      float dh; vec3 dg; float id;
      dotCellG(q * f, dh, dg, id);
      float dh2; vec3 dg2; float id2;
      dotCellG(ROT2 * (q * f) + 17.3, dh2, dg2, id2);
      if (dh2 > dh){ dh = dh2; dg = transpose(ROT2) * dg2; id = id2; }
      vec3 dc = id < uAccP.x ? uColC : (id < uAccP.x + uAccP.y ? uColD : uColB);
      dc *= 0.8 + 0.4 * fract(id * 7.31);
      vec3 layer = mix(uColA, dc, smoothstep(0.0, 0.55, dh));
      float k = o == 0 ? 0.85 : (o == 1 ? 0.55 : 0.4);
      col = mix(col, layer, w * k);
      float amp = o == 0 ? 1.0 : (o == 1 ? 0.6 : 0.4);
      h += dh * w * amp;
      grad += transpose(R) * dg * (w * amp * 0.35);
    }
    q = ROT * q + 0.31;
    R = ROT * R;
    f *= 2.17;
  }
  h = clamp(h / 1.6, 0.0, 1.0);
}

void lattice(out float h, out vec3 col){
  float pf = vUv.y * uLat.x;
  float ipf = floor(pf);
  float along = vUv.x / uLat.y + ipf * 0.23;
  float ia = floor(along);
  vec2 c = vec2(fract(pf) - 0.5, fract(along) - 0.5);
  float d = length(c) / 0.5;
  float bead = clamp(1.0 - d * d, 0.0, 1.0);
  float fw = max(fwidth(pf), fwidth(along));
  float w = 1.0 - smoothstep(0.25, 0.6, fw);
  bool beta = mod(ia, 2.0) > 0.5;
  vec3 dc = beta ? uColC : uColB;
  float sp = hash13(vec3(ipf, ia, 7.0));
  if (sp < uAccP.x) dc = uColD;
  vec3 layer = mix(uColA, dc, sqrt(bead));
  col = mix(mix(uColA, mix(uColB, uColC, 0.5), 0.6), layer, w);
  h = sqrt(bead) * w;
}

void main(){
  // --- taglio / dissolvenza della metà rivolta alla camera
  float edge = 0.0;
  float sd = dot(vWorld, uCutPlane.xyz) - uCutPlane.w;
  if (uCutOn > 0.5 && uCut > 0.0 && sd > 0.0){
    float n = vnoise(vWorld * 0.75) * 0.55 + vnoise(vWorld * 2.9) * 0.3 + vnoise(vWorld * 9.0) * 0.15;
    n = n * 0.85 + 0.15 * clamp(1.0 - sd / 1.6, 0.0, 1.0);
    float th = uCut * 1.3 - 0.12;
    if (n < th) discard;
    edge = (1.0 - smoothstep(0.0, 0.018, n - th)) * step(0.001, uCut) * (1.0 - step(0.999, uCut));
  }

  vec3 N = normalize(vN);
  vec3 V = normalize(-vVP);
  vec3 P = vWorld;
  bool back = !gl_FrontFacing;
  bool cap = back && uMode > 1.5;

  vec3 col; float h; vec3 grad = vec3(0.0);
  bool useDeriv = false;
  if (cap){
    // sezione piena: punto sul piano di taglio lungo il raggio di vista
    vec3 dir = normalize(vWorld - cameraPosition);
    float t = (uCutPlane.w - dot(cameraPosition, uCutPlane.xyz)) / dot(dir, uCutPlane.xyz);
    P = cameraPosition + dir * t;
    N = normalize(mat3(viewMatrix) * uCutPlane.xyz);
    speckle(P, h, grad, col);
    float g = vnoise(P * uFreq * 0.35);
    vec3 cc = mix(uCapA, uCapB, smoothstep(0.2, 0.85, g));
    col = mix(cc, col * 1.05, 0.45) * (0.72 + 0.45 * h);
    grad *= 0.8;
  } else if (uLattice > 0.5){
    lattice(h, col);
    useDeriv = true;
  } else {
    speckle(P, h, grad, col);
  }

  if (back && !cap){ N = -N; col *= uBackDim; }
  if (useDeriv) N = perturbNormal(vVP, N, h * uBump);
  else {
    vec3 gv = mat3(viewMatrix) * grad;
    N = normalize(N - uBump * (gv - N * dot(gv, N)));
  }
  if (back && !cap && dot(N, V) < 0.0) N = -N;

  vec3 albedo = col * vIC;
  float ndl = dot(N, uKeyDir);
  float kw = max((ndl + 0.3) / 1.3, 0.0);
  float fl = max((dot(N, uFillDir) + 0.6) / 1.6, 0.0);
  vec3 H = normalize(uKeyDir + V);
  float sp = pow(max(dot(N, H), 0.0), uGloss) * uSpec * step(0.0, ndl);
  float nv = max(dot(N, V), 0.0);
  float fr = pow(1.0 - nv, uRimPow);
  float cav = 0.62 + 0.38 * h;

  vec3 c = albedo * (uKeyCol * kw + uFillCol * fl + uAmb) * cav;
  c += uKeyCol * sp;
  c += uRimCol * fr * uRimK * (0.6 + 0.4 * cav) * mix(vec3(1.0), albedo * 2.0, 0.35);
  c += uEmis * albedo;
  c += uEdgeCol * edge * 1.1;

  float dist = length(vVP);
  float fog = 1.0 - exp(-uFogDen * max(dist - uFogStart, 0.0));
  c = mix(c, uFogCol, fog);
  gl_FragColor = vec4(c, 1.0);
}
`;

export const QUAD_VERT = /* glsl */ `
varying vec2 vUv;
void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

export const COC_FRAG = /* glsl */ `
uniform sampler2D tColor;
uniform sampler2D tDepth;
uniform float uNear, uFar, uFocus, uAperture, uMaxCoc;
varying vec2 vUv;
void main(){
  vec3 c = texture2D(tColor, vUv).rgb;
  float d = texture2D(tDepth, vUv).r;
  float z = (uNear * uFar) / ((uFar - uNear) * d - uFar) * -1.0;
  float coc = uAperture * (z - uFocus) / max(z, 1e-3);
  coc = clamp(coc, -uMaxCoc, uMaxCoc);
  gl_FragColor = vec4(c, coc);
}
`;

// Gather con spirale aurea (D. Gustafsson, "Bokeh depth of field in a single pass"),
// calcolato a metà risoluzione; i CoC in tCoc sono in pixel a piena risoluzione.
export const DOF_FRAG = /* glsl */ `
uniform sampler2D tCoc;
uniform vec2 uPx;
uniform float uMaxCoc;
uniform float uRadScale;
varying vec2 vUv;
void main(){
  vec4 cc = texture2D(tCoc, vUv);
  float centerSize = abs(cc.a) * 0.5;
  vec3 color = cc.rgb;
  float tot = 1.0;
  float cocAcc = centerSize;
  float radius = uRadScale;
  float ang = 0.0;
  for (int i = 0; i < 120; i++){
    if (radius >= uMaxCoc) break;
    vec2 tc = vUv + vec2(cos(ang), sin(ang)) * uPx * radius;
    vec4 s = texture2D(tCoc, tc);
    float ss = abs(s.a) * 0.5;
    if (s.a > cc.a) ss = clamp(ss, 0.0, centerSize * 2.0);
    float m = smoothstep(radius - 0.5, radius + 0.5, ss);
    color += mix(color / tot, s.rgb, m);
    cocAcc += mix(cocAcc / tot, ss, m);
    tot += 1.0;
    radius += uRadScale / radius;
    ang += 2.39996323;
  }
  gl_FragColor = vec4(color / tot, cocAcc / tot);
}
`;

// Ricompone: nitido a piena risoluzione dove il CoC è piccolo, sfocato altrove.
export const DOFMIX_FRAG = /* glsl */ `
uniform sampler2D tCoc;
uniform sampler2D tBlur;
varying vec2 vUv;
void main(){
  vec4 sharp = texture2D(tCoc, vUv);
  vec4 bl = texture2D(tBlur, vUv);
  float c = max(abs(sharp.a), bl.a * 2.0);
  float k = smoothstep(0.7, 2.6, c);
  gl_FragColor = vec4(mix(sharp.rgb, bl.rgb, k), 1.0);
}
`;

export const FINAL_FRAG = /* glsl */ `
uniform sampler2D tColor;
uniform vec2 uRes;
uniform float uExposure;
uniform float uFade;
uniform float uGrain;
uniform float uFrame;
uniform float uVignette;
uniform float uCA;
varying vec2 vUv;
vec3 aces(vec3 x){ const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14; return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0); }
float h12(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec3 toSRGB(vec3 c){ return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
void main(){
  vec2 d = vUv - 0.5;
  float r2 = dot(d, d);
  vec2 off = d * uCA * r2;
  vec3 c;
  c.r = texture2D(tColor, vUv - off).r;
  c.g = texture2D(tColor, vUv).g;
  c.b = texture2D(tColor, vUv + off).b;
  c *= uExposure;
  c = aces(c);
  c *= 1.0 - uVignette * smoothstep(0.08, 0.55, r2);
  c = toSRGB(c);
  float g = h12(gl_FragCoord.xy + uFrame * 17.13) - 0.5;
  c += g * uGrain;
  c *= uFade;
  gl_FragColor = vec4(c, 1.0);
}
`;
