"""Un corpo che scorre lungo un percorso: la spina segue la curva, compressa dove serve (dentro l'uovo, nella
cisti) e strozzata dove passa per un'apertura (opercolo, poro di nascita, tappo della cisti).

Il percorso è nello spazio locale del "genitore" (uovo, redia, cisti), espresso nelle unità del figlio.
Uscito del tutto, il figlio sta su un tratto dritto: lì la spina equivale a una spina dritta canonica mossa
rigidamente (straight_pose), e da quel momento il figlio può avere una posa sua.
"""
import numpy as np

from .vr import make_spine


def smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class Path:
    """Curva per punti di controllo (Catmull-Rom), parametrizzata per lunghezza d'arco; prima dell'inizio e
    dopo la fine prosegue dritta lungo la tangente."""

    def __init__(self, ctrl, n=1500):
        C = np.asarray(ctrl, float)
        if len(C) == 2:
            pts = C[0] + np.linspace(0, 1, n)[:, None] * (C[1] - C[0])
        else:
            P = np.vstack([2 * C[0] - C[1], C, 2 * C[-1] - C[-2]])
            m = len(C) - 1
            per = max(8, n // m)
            out = []
            for i in range(m):
                p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
                t = np.linspace(0, 1, per, endpoint=(i == m - 1))[:, None]
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
            pts = np.vstack(out)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.P = pts
        self.L = float(self.s[-1])
        t0 = pts[1] - pts[0]
        t1 = pts[-1] - pts[-2]
        self.t0 = t0 / np.linalg.norm(t0)
        self.t1 = t1 / np.linalg.norm(t1)

    def at(self, s):
        s = np.asarray(s, float)
        out = np.stack([np.interp(s, self.s, self.P[:, k]) for k in range(3)], -1)
        lo = s < 0
        hi = s > self.L
        if np.any(lo):
            out[lo] = self.P[0] + np.outer(s[lo], self.t0)
        if np.any(hi):
            out[hi] = self.P[-1] + np.outer(s[hi] - self.L, self.t1)
        return out

    def tangent(self, s):
        e = 0.5
        a = self.at(np.atleast_1d(s) - e)
        b = self.at(np.atleast_1d(s) + e)
        d = b - a
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def follow(path, zr, zr_head, s_head, comp=None, squeeze=None, n0=(1.0, 0.0, 0.0), sx_extra=None):
    """Spina lungo il percorso. zr: coordinate di riposo della spina (crescenti, la testa in alto);
    il punto di riposo zr_head sta all'ascissa s_head. comp(s): lunghezza di percorso per unità di riposo
    (< 1 dove il corpo è compresso). squeeze(s) -> (sx, sy). sx_extra: fattore in più per punto di spina."""
    zr = np.asarray(zr, float)
    n = len(zr)
    c = (lambda s: np.ones_like(np.asarray(s, float))) if comp is None else comp
    s = np.empty(n)
    # la testa: integrazione all'insù fino all'ultimo punto, poi all'ingiù
    i_h = int(np.clip(np.searchsorted(zr, zr_head), 1, n - 1))
    s_h = float(s_head)
    # punto i_h (primo con zr >= zr_head)
    s[i_h] = s_h + (zr[i_h] - zr_head) * float(c(s_h))
    for i in range(i_h + 1, n):
        s[i] = s[i - 1] + (zr[i] - zr[i - 1]) * float(c(s[i - 1]))
    for i in range(i_h, 0, -1):
        s[i - 1] = s[i] - (zr[i] - zr[i - 1]) * float(c(s[i]))
    P = path.at(s)
    if squeeze is None:
        sx = np.ones(n)
        sy = np.ones(n)
    else:
        sx, sy = squeeze(s)
        sx = np.broadcast_to(np.asarray(sx, float), (n,)).copy()
        sy = np.broadcast_to(np.asarray(sy, float), (n,)).copy()
    if sx_extra is not None:
        sx = sx * sx_extra
        sy = sy * sx_extra
    sp = make_spine(P, zr, sx=sx, sy=sy, n0=n0)
    return sp, s


def straight_pose(sp):
    """Per una spina tutta su un tratto dritto: (R, O) tali che la spina dritta canonica (0, 0, zr) mossa con
    p -> R p + O coincida con questa (stessi assi N, B, T). Si usa il punto più alto."""
    T = sp[-1, 3:6].astype(float)
    N = sp[-1, 6:9].astype(float)
    T /= np.linalg.norm(T)
    N -= T * np.dot(N, T)
    N /= np.linalg.norm(N)
    Bv = np.cross(T, N)
    R = np.stack([N, Bv, T], 1)
    O = sp[-1, 0:3].astype(float) - T * float(sp[-1, 12])
    return R, O


def soft_step(s, a, b, v0, v1):
    """Valore v0 per s < a, v1 per s > b, raccordato."""
    return v0 + (v1 - v0) * smooth01((np.asarray(s, float) - a) / (b - a))


def pinch(s, s0, amount, width):
    """Strozzatura gaussiana attorno all'ascissa s0."""
    return 1.0 - amount * np.exp(-((np.asarray(s, float) - s0) / width) ** 2)
