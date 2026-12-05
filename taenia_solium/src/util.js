// Utilità numeriche condivise (nessuna dipendenza da three.js).

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gauss(rnd) {
  let u = 0, v = 0;
  while (u === 0) u = rnd();
  while (v === 0) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
export const lerp = (a, b, t) => a + (b - a) * t;
export function smoothstep(a, b, x) {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}
export const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

// Rumore 1D liscio (C1): valori casuali sugli interi interpolati con Catmull-Rom.
export function makeNoise1D(rnd, n = 1024) {
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = rnd() * 2 - 1;
  const at = (i) => v[((i % n) + n) % n];
  return (x) => {
    const i = Math.floor(x), f = x - i;
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    return 0.5 * (2 * p1 + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f +
      (-p0 + 3 * p1 - 3 * p2 + p3) * f * f * f);
  };
}

// Interpolazione a tratti con smoothstep tra nodi [x, y] ordinati per x.
export function keyed(keys, x) {
  if (x <= keys[0][0]) return keys[0][1];
  for (let j = 1; j < keys.length; j++) {
    if (x <= keys[j][0]) {
      const t = (x - keys[j - 1][0]) / (keys[j][0] - keys[j - 1][0]);
      const s = t * t * (3 - 2 * t);
      return keys[j - 1][1] + (keys[j][1] - keys[j - 1][1]) * s;
    }
  }
  return keys[keys.length - 1][1];
}

// Interpolazione lineare a tratti (per profili che devono restare monotoni).
export function piecewise(keys, x) {
  if (x <= keys[0][0]) return keys[0][1];
  for (let j = 1; j < keys.length; j++) {
    if (x <= keys[j][0]) {
      const t = (x - keys[j - 1][0]) / (keys[j][0] - keys[j - 1][0]);
      return keys[j - 1][1] + (keys[j][1] - keys[j - 1][1]) * t;
    }
  }
  return keys[keys.length - 1][1];
}

// Piccola algebra su vettori [x, y, z] (fuori dai cicli caldi).
export const v3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  lerp: (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
  // rotazione di v attorno all'asse unitario k (Rodrigues)
  rot: (v, k, ang) => {
    const c = Math.cos(ang), s = Math.sin(ang);
    const kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    const cx = k[1] * v[2] - k[2] * v[1], cy = k[2] * v[0] - k[0] * v[2], cz = k[0] * v[1] - k[1] * v[0];
    return [v[0] * c + cx * s + k[0] * kv * (1 - c), v[1] * c + cy * s + k[1] * kv * (1 - c), v[2] * c + cz * s + k[2] * kv * (1 - c)];
  },
};
