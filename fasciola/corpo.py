"""
Strumenti per corpi allungati deformabili: linea mediana 3D, sistema di riferimento lungo l'asse,
mappatura delle coordinate di corpo (s, φ, ρ) nello spazio, ciglia, ellissoidi tagliati da un piano.
"""
import math

import numpy as np

from .core import CW, CH, Canvas, granules, splat_patch, blur_patch, tube, add_shape, ellipsoid, _box


def resample(P, n):
    """Ricampiona una polilinea (N,3) a n punti equispaziati in lunghezza d'arco."""
    P = np.asarray(P, float)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] < 1e-9:
        return np.repeat(P[:1], n, axis=0)
    q = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])])


def arclen(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


class Axis:
    """Linea mediana con terna locale: T tangente, N1 normale nel piano dell'immagine, N2 ~ z."""

    def __init__(self, P):
        P = np.asarray(P, float)
        if P.shape[1] == 2:
            P = np.column_stack([P, np.zeros(len(P))])
        self.P = P
        n = len(P)
        self.n = n
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        self.T = T
        ez = np.array([0.0, 0.0, 1.0])
        N2 = ez[None, :] - T * T[:, 2:3]
        nn = np.linalg.norm(N2, axis=1, keepdims=True)
        N2 = np.where(nn > 1e-6, N2 / np.maximum(nn, 1e-9), np.array([0.0, 1.0, 0.0]))
        N1 = np.cross(N2, T)
        self.N1, self.N2 = N1, N2
        self.u = np.linspace(0, 1, n)

    def at(self, s):
        """Interpola punto e terna a s in [0,1] (array)."""
        s = np.clip(np.asarray(s, float), 0, 1) * (self.n - 1)
        i = np.clip(np.floor(s).astype(int), 0, self.n - 2)
        f = (s - i)[..., None]
        P = self.P[i] * (1 - f) + self.P[i + 1] * f
        T = self.T[i] * (1 - f) + self.T[i + 1] * f
        N1 = self.N1[i] * (1 - f) + self.N1[i + 1] * f
        N2 = self.N2[i] * (1 - f) + self.N2[i + 1] * f
        return P, T, N1, N2

    def map(self, s, phi, rho, R, spin=0.0):
        """Coordinate di corpo -> mondo. R: funzione o array del raggio (µm) lungo l'asse."""
        P, T, N1, N2 = self.at(s)
        r = np.interp(np.clip(s, 0, 1), self.u, R) if not callable(R) else R(s)
        a = np.asarray(phi) + spin
        rr = (np.asarray(rho) * r)[..., None]
        return P + rr * (np.cos(a)[..., None] * N1 + np.sin(a)[..., None] * N2)


def render_body(cv, ax, R, dn, z=None, od=0.0, odc=(1, 1, 1), H=None, su=False):
    """Volume del corpo (sezione circolare, o ellittica se H) -> OPD. Restituisce il patch."""
    P = ax.P
    hh = R if H is None else H
    p = tube(cv.cam, P[:, :2], R, hh, su=su)
    if p is None:
        return None
    zz = float(np.mean(P[:, 2])) if z is None else z
    add_shape(cv, zz, p, dn, od, odc)
    return p


def splat_groups(cv, X, r, dn, od=None, odc=None, ngroups=3, sharp=1.0):
    """Granuli 3D (X: (n,3)) divisi in gruppi di profondità."""
    if len(X) == 0:
        return
    z = X[:, 2]
    if ngroups <= 1 or np.ptp(z) < 4:
        granules(cv, float(np.mean(z)), X[:, 0], X[:, 1], r, dn=dn, od=od, odc=odc, sharp=sharp)
        return
    qs = np.quantile(z, np.linspace(0, 1, ngroups + 1))
    r = np.broadcast_to(np.asarray(r, float), z.shape)
    for k in range(ngroups):
        m = (z >= qs[k]) & (z <= qs[k + 1]) if k == ngroups - 1 else (z >= qs[k]) & (z < qs[k + 1])
        if m.any():
            granules(cv, float(np.mean(z[m])), X[m, 0], X[m, 1], r[m], dn=dn, od=od, odc=odc, sharp=sharp)


def cilia_fringe(cv, ax, R, s_lo, s_hi, t, z, density=0.75, length=9.0, freq=18.0, wavelen=0.22,
                 amp=1.0, weight=1.0, gaps=(), nsamp=2, exposure=1 / 250, seed=0, dirsign=1.0):
    """Frangia di ciglia lungo il contorno (i due lati) di un corpo con asse ax e raggio R.
    Battito con onda metacrona; media su nsamp istanti dell'esposizione."""
    cam = cv.cam
    L = arclen(ax.P)
    m = max(8, int(L * (s_hi - s_lo) / max(density, 0.2)))
    rng = np.random.default_rng(seed)
    sj = np.linspace(s_lo, s_hi, m) + rng.uniform(-0.3, 0.3, m) * (s_hi - s_lo) / m
    for g0, g1 in gaps:
        sj = sj[(sj < g0) | (sj > g1)]
    if sj.size == 0:
        return
    P, T, N1, N2 = ax.at(sj)
    r = np.interp(sj, ax.u, R)
    ph0 = rng.uniform(0, 0.6, sj.size)
    xs, ys, ws = [], [], []
    q = np.linspace(0.08, 1.0, max(6, int(length * cam.s / 1.4)))
    for side in (-1.0, 1.0):
        base = P + side * r[:, None] * N1
        nrm = side * N1
        for k in range(nsamp):
            tt = t + (k / max(nsamp - 1, 1) - 0.5) * exposure
            ps = 2 * math.pi * (freq * tt - sj / wavelen) + ph0 * 6.28
            # colpo efficace rapido all'indietro, ritorno lento: forma d'onda asimmetrica
            w = np.sin(ps)
            ang = dirsign * (0.25 + 0.75 * amp * (0.5 * w + 0.5 * np.sign(w) * np.abs(w) ** 0.4))
            bend = 0.6 * amp * np.cos(ps)
            for qq in q:
                a2 = ang + bend * qq
                d = np.cos(a2)[:, None] * nrm + np.sin(a2)[:, None] * T
                pt = base + (length * qq) * d
                xs.append(pt[:, 0])
                ys.append(pt[:, 1])
                ws.append(np.full(sj.size, weight / nsamp * 6.0 / len(q)))
    xs = np.concatenate(xs)
    ys = np.concatenate(ys)
    ws = np.concatenate(ws)
    px, py = cam.px(xs, ys)
    s = cam.s
    p = blur_patch(splat_patch(px, py, ws * 260.0 * s), max(0.5, 0.18 * s))
    if p is not None:
        cv.add(z, p[0], p[1], opd=p[2])


def ellipsoid_clip(cam, c, R, radii, n_loc, d, pad=2):
    """Spessore lungo z della parte di ellissoide con n_loc·x_locale < d."""
    radii = np.asarray(radii, float)
    M = (R / radii ** 2) @ R.T
    Mi = (R * radii ** 2) @ R.T
    s = cam.s
    cx, cy = cam.px(c[0], c[1])
    x0, y0, x1, y1 = _box(cam, float(cx), float(cy), math.sqrt(Mi[0, 0]) * s, math.sqrt(Mi[1, 1]) * s, pad)
    if x1 <= x0 or y1 <= y0 or x1 < 0 or y1 < 0 or x0 > CW or y0 > CH:
        return None
    dx = ((np.arange(x0, x1, dtype=np.float64) + 0.5 - cx) / s)[None, :]
    dy = ((np.arange(y0, y1, dtype=np.float64) + 0.5 - cy) / s)[:, None]
    qa = M[2, 2]
    qb = M[0, 2] * dx + M[1, 2] * dy
    qc = M[0, 0] * dx * dx + 2 * M[0, 1] * dx * dy + M[1, 1] * dy * dy - 1.0
    disc = np.maximum(qb * qb - qa * qc, 0.0)
    sq = np.sqrt(disc)
    w1 = (-qb - sq) / qa
    w2 = (-qb + sq) / qa
    m = R @ np.asarray(n_loc, float)
    lin = m[0] * dx + m[1] * dy
    if abs(m[2]) < 1e-9:
        T = np.where(lin < d, w2 - w1, 0.0)
    else:
        wp = (d - lin) / m[2]
        if m[2] > 0:
            T = np.minimum(w2, wp) - w1
        else:
            T = w2 - np.maximum(w1, wp)
    T = np.where(disc > 0, np.maximum(T, 0.0), 0.0).astype(np.float32)
    return x0, y0, T


def sub_patch(a, b):
    """a - b (patch sottratto, b contenuto in a o sovrapposto)."""
    if a is None:
        return None
    x0, y0, A = a
    A = A.copy()
    if b is None:
        return x0, y0, A
    bx, by, B = b
    X0, Y0 = max(x0, bx), max(y0, by)
    X1, Y1 = min(x0 + A.shape[1], bx + B.shape[1]), min(y0 + A.shape[0], by + B.shape[0])
    if X1 > X0 and Y1 > Y0:
        A[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] -= B[Y0 - by:Y1 - by, X0 - bx:X1 - bx]
    np.maximum(A, 0, out=A)
    return x0, y0, A
