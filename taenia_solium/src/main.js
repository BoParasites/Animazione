// Taenia solium adulta su sfondo nero: inquadratura d'insieme, zoom continuo
// fino allo scolice, giro attorno allo scolice e avvicinamento alla corona di
// uncini. Unità di scena: mm, asse z verso l'alto.
//
// Parametri URL:
//   ?capture        rendering fotogramma per fotogramma (export video)
//   ?t=12.5         parte da questo istante (s)
//   ?w=1920&h=1080  dimensione fissa del canvas
//   ?nohud          nasconde la barra di scala

import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { mulberry32, smoothstep, clamp, lerp } from './util.js';
import { buildTable } from './table.js';
import { buildLayout } from './layout.js';
import { createStrobila } from './strobila.js';
import { createScolex } from './scolex.js';
import { createTissueMaterial, createHookMaterial } from './materials.js';

const params = new URLSearchParams(location.search);
const CAPTURE = params.has('capture');
const FIXED_W = parseInt(params.get('w') || '0', 10);
const FIXED_H = parseInt(params.get('h') || '0', 10);
export const DURATION = 30;

const status = document.getElementById('status');
const say = (s) => { if (status) status.textContent = s; };

// ---------------------------------------------------------------- renderer
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({
  canvas, antialias: true, logarithmicDepthBuffer: true,
  preserveDrawingBuffer: CAPTURE, powerPreference: 'high-performance',
});
renderer.setPixelRatio(CAPTURE ? 1 : Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
// nebbia nera scalata sulla distanza di ripresa: nei primi piani ciò che sta
// molto dietro al soggetto (il groviglio) sfuma nel nero
scene.fog = new THREE.Fog(0x000000, 1000, 5000);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.32;

const camera = new THREE.PerspectiveCamera(30, 16 / 9, 0.01, 5000);
camera.up.set(0, 0, 1);

// ---------------------------------------------------------------- luci (legate alla camera)
const key = new THREE.DirectionalLight(0xfff3e4, 2.6);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.radius = 3;
const rim = new THREE.DirectionalLight(0xe4ecff, 2.2);
const rim2 = new THREE.DirectionalLight(0xffe2c8, 0.9);
const fill = new THREE.HemisphereLight(0x8a96aa, 0x2a2018, 0.22);
scene.add(key, key.target, rim, rim.target, rim2, rim2.target, fill);
const LIGHTS = [
  [key, new THREE.Vector3(-0.55, 0.62, 0.56)],
  [rim, new THREE.Vector3(0.62, 0.42, -0.66)],
  [rim2, new THREE.Vector3(-0.78, -0.22, -0.58)],
];

// ---------------------------------------------------------------- modello
say('costruzione del modello…');
const T = buildTable(mulberry32(11));
const L = buildLayout(T, mulberry32(5));
const tissue = createTissueMaterial();
const hookMat = createHookMaterial();
const strob = createStrobila(T, L);
const strobMesh = new THREE.Mesh(strob.geometry, tissue);
strobMesh.castShadow = true; strobMesh.receiveShadow = true;
strobMesh.frustumCulled = false;
scene.add(strobMesh);
const scolex = createScolex(tissue, hookMat);
scene.add(scolex.group);
scolex.group.traverse((o) => { o.frustumCulled = false; });

// ---------------------------------------------------------------- regia della camera
const TW0 = 0, TZ0 = 6.5, TZ1 = 17.5, TEND = DURATION;
const D_WIDE = 470, D_CLOSE = 3.7;
const PILE_TARGET = new THREE.Vector3(L.center[0] - 12, L.center[1] - 12, L.center[2] + 13);
const deg = Math.PI / 180;

function dirFrom(az, el) {
  return new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
}
const smoother = (x) => { x = clamp(x, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10); };

const headC = new THREE.Vector3(), rostC = new THREE.Vector3();
const cam = { pos: new THREE.Vector3(), target: new THREE.Vector3(), dist: D_WIDE };

// camera di ispezione: ?hc=dist,az,el,zLocale  (attorno allo scolice)
//                     ?wc=dist,az,el,x,y,z     (attorno a un punto del mondo)
const HC = params.get('hc') ? params.get('hc').split(',').map(Number) : null;
const WC = params.get('wc') ? params.get('wc').split(',').map(Number) : null;

function cameraAt(t, head) {
  headC.copy(head.pos).addScaledVector(head.z, 0.45);     // centro dello scolice
  rostC.copy(head.pos).addScaledVector(head.z, 0.80);     // rostello
  if (HC) {
    cam.target.copy(head.pos).addScaledVector(head.z, HC[3] ?? 0.45);
    cam.dist = HC[0];
    cam.pos.copy(cam.target).addScaledVector(dirFrom(HC[1] * deg, HC[2] * deg), HC[0]);
    return cam;
  }
  if (WC) {
    cam.target.set(WC[3], WC[4], WC[5]);
    cam.dist = WC[0];
    cam.pos.copy(cam.target).addScaledVector(dirFrom(WC[1] * deg, WC[2] * deg), WC[0]);
    return cam;
  }
  // angoli: inquadratura d'insieme -> laterale sullo scolice -> giro -> apicale
  const azW = -96 * deg + 9 * deg * (t / TZ0);
  const elW = 30 * deg;
  let az, el, d, target;
  if (t < TZ0) {
    az = azW; el = elW; d = D_WIDE;
    target = PILE_TARGET.clone();
  } else if (t < TZ1) {
    const u = (t - TZ0) / (TZ1 - TZ0);
    const e = smoother(u);
    d = Math.exp(lerp(Math.log(D_WIDE), Math.log(D_CLOSE), e));
    const azEnd = -88 * deg, elEnd = 8 * deg;
    const ea = smoother(clamp((u - 0.05) / 0.9, 0, 1));
    az = lerp(-96 * deg + 9 * deg, azEnd, ea);
    el = lerp(elW, elEnd, ea);
    const g = Math.pow(clamp((d - D_CLOSE) / (D_WIDE - D_CLOSE), 0, 1), 2.0);
    target = headC.clone().addScaledVector(PILE_TARGET.clone().sub(headC), g);
  } else {
    const u = (t - TZ1) / (TEND - TZ1);
    const orbit = smoother(clamp(u / 0.85, 0, 1));
    az = -88 * deg + 150 * deg * orbit;
    el = 8 * deg + 36 * deg * smoother(clamp((u - 0.35) / 0.6, 0, 1));
    const push = smoother(clamp((u - 0.55) / 0.45, 0, 1));
    d = lerp(D_CLOSE, 2.5, push);
    target = headC.clone().lerp(rostC, push);
  }
  cam.dist = d;
  cam.target.copy(target);
  cam.pos.copy(target).addScaledVector(dirFrom(az, el), d);
  return cam;
}

// ---------------------------------------------------------------- HUD: barra di scala
const bar = document.getElementById('bar');
const barLabel = document.getElementById('barlabel');
const hud = document.getElementById('hud');
if (params.has('nohud')) hud.classList.add('hidden');
// lunghezza "tonda" (1, 2, 5 × 10^n) più vicina, in scala logaritmica, a quella voluta
function niceLength(mm) {
  const p = Math.pow(10, Math.floor(Math.log10(mm)));
  let best = p, bestErr = Infinity;
  for (const m of [1, 2, 5, 10]) {
    const err = Math.abs(Math.log(m * p / mm));
    if (err < bestErr) { bestErr = err; best = m * p; }
  }
  return best;
}
function fmtLen(mm) {
  if (mm >= 10) return `${+(mm / 10).toPrecision(3)} cm`;
  if (mm >= 1) return `${+mm.toPrecision(3)} mm`;
  return `${Math.round(mm * 1000)} µm`;
}
function updateHUD(dist, viewH) {
  const pxPerMm = (viewH / 2) / (dist * Math.tan(camera.fov * deg / 2));
  const want = 150 / pxPerMm;
  const len = niceLength(want);
  bar.style.width = `${(len * pxPerMm).toFixed(1)}px`;
  barLabel.textContent = fmtLen(len);
}

// ---------------------------------------------------------------- frame
let viewW = 0, viewH = 0;
function resize() {
  viewW = FIXED_W || window.innerWidth;
  viewH = FIXED_H || window.innerHeight;
  renderer.setSize(viewW, viewH, !FIXED_W);
  camera.aspect = viewW / viewH;
  camera.updateProjectionMatrix();
}
resize();
window.addEventListener('resize', resize);

let freeCam = false;
let controls = null;
const tmpV = new THREE.Vector3(), camRight = new THREE.Vector3(), camUp = new THREE.Vector3(), camBack = new THREE.Vector3();

function renderAt(t) {
  const head = strob.update(t);
  scolex.update(t, head);
  if (!freeCam) {
    const c = cameraAt(t, head);
    camera.position.copy(c.pos);
    camera.lookAt(c.target);
  } else controls.update();
  const target = freeCam ? controls.target : cam.target;
  const dist = camera.position.distanceTo(target);
  camera.near = Math.max(0.004, dist * 0.02);
  camera.far = dist + 900;
  scene.fog.near = dist * 2.2;
  scene.fog.far = dist * 11;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();

  // luci orientate rispetto alla camera; ombra della luce principale adattata alla scala
  camRight.setFromMatrixColumn(camera.matrixWorld, 0);
  camUp.setFromMatrixColumn(camera.matrixWorld, 1);
  camBack.setFromMatrixColumn(camera.matrixWorld, 2);
  const viewSize = 2 * dist * Math.tan(camera.fov * deg / 2) * Math.max(1, camera.aspect);
  for (const [light, d] of LIGHTS) {
    tmpV.set(0, 0, 0).addScaledVector(camRight, d.x).addScaledVector(camUp, d.y).addScaledVector(camBack, d.z).normalize();
    light.target.position.copy(target);
    light.position.copy(target).addScaledVector(tmpV, viewSize * 2);
    light.target.updateMatrixWorld();
    light.updateMatrixWorld();
  }
  const sc = key.shadow.camera;
  const half = viewSize * 0.75;
  sc.left = -half; sc.right = half; sc.top = half; sc.bottom = -half;
  sc.near = viewSize * 0.5; sc.far = viewSize * 4;
  sc.updateProjectionMatrix();
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = viewSize * 0.0012;

  updateHUD(dist, viewH);
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------- avvio
say('');
document.getElementById('status')?.remove();
const T_START = parseFloat(params.get('t') || '0');

if (CAPTURE) {
  window.__duration = DURATION;
  // sfocatura di movimento solo dove lo zoom è veloce (il resto è quasi fermo):
  // capture.mjs media `samples` sotto-fotogrammi su `shutter` frazioni di fotogramma
  window.__motionBlur = { from: 6.8, to: 12.2, samples: 4, shutter: 0.5 };
  window.__render = (t) => { renderAt(t); return true; };
  window.__debug = (t) => { const h = strob.update(t); const c = cameraAt(t, h); return { head: h.pos.toArray(), z: h.z.toArray(), x: h.x.toArray(), cam: c.pos.toArray(), target: c.target.toArray(), d: c.dist }; };
  window.__stats = {
    strobilaVertices: strob.vertices, rings: strob.rings,
    scolex: scolex.stats, length_mm: T.S, proglottids: T.N,
  };
  renderAt(T_START);
  window.__ready = true;
} else {
  let t = T_START, last = performance.now(), paused = false;
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') { paused = !paused; e.preventDefault(); }
    if (e.key === 'ArrowRight') t = Math.min(DURATION, t + 1);
    if (e.key === 'ArrowLeft') t = Math.max(0, t - 1);
    if (e.key === 'h' || e.key === 'H') hud.classList.toggle('hidden');
    if (e.key === 'f' || e.key === 'F') {
      freeCam = !freeCam;
      if (freeCam) {
        controls = controls || new OrbitControls(camera, canvas);
        controls.target.copy(cam.target);
        controls.enableDamping = true;
        controls.update();
      }
      if (controls) controls.enabled = freeCam;
    }
  });
  const loop = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (!paused) { t += dt; if (t > DURATION) t = 0; }
    renderAt(t);
    document.getElementById('time').textContent = `${t.toFixed(1)} s`;
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
