"""
Cercaria di Fasciola hepatica (gimnocefala) e metacercaria.

  * corpo ovale e appiattito, scuro per i granuli delle cellule cistogene (che formeranno la cisti);
    ventosa orale e ventosa ventrale, faringe, due ciechi intestinali semplici, vescica escretrice;
  * coda semplice, lunga e contrattile, senza spine, con pieghe dorso-laterali (pinne);
  * nessuna macchia oculare (non ho trovato fonti che ne indichino la presenza).
Misure usate (stime, coerenti con il video di riferimento: corpo 250-350 µm): corpo 280 × 190 µm,
coda 560 µm. Frequenza e forma del battito della coda sono stimate; il nuoto è calcolato con la teoria
delle forze resistive (RFT) a partire dalla deformazione della coda.
"""
import math

import numpy as np

from .core import ellipsoid, add_shape, granules, rotz, rotx, roty, smooth, smoother, lerp, tube
from .corpo import Axis, render_body, splat_groups, resample, sub_patch

CB_L = 280.0        # lunghezza del corpo
CB_W = 95.0         # semilarghezza massima
CB_H = 36.0         # semispessore massimo
CT_L = 560.0        # lunghezza della coda
CT_R0 = 19.0        # raggio della coda alla base
NB, NT = 34, 48     # punti dell'asse del corpo / della coda

CYST_ODC = (0.45, 0.70, 1.20)      # granuli cistogeni: bruno-giallastri
GUT_ODC = (0.55, 0.75, 1.15)


def body_profile(u):
    """Semilarghezza relativa lungo il corpo (u=0 anteriore)."""
    u = np.asarray(u, float)
    a = np.sqrt(np.clip(1 - ((u - 0.5) / 0.5) ** 2, 0, 1))
    return a


class CercStatic:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        n = 4200
        # granuli cistogeni (in bastoncini): riempiono quasi tutto il corpo, meno al centro e attorno alle ventose
        u = rng.uniform(0.04, 0.97, n)
        v = rng.uniform(-1, 1, n) * 0.93
        w = rng.uniform(-1, 1, n) * 0.85
        keep = (u - 0.55) ** 2 / 0.012 + v ** 2 / 0.09 > 1.0
        keep &= (u - 0.09) ** 2 / 0.006 + v ** 2 / 0.08 > 1.0
        self.g = np.column_stack([u, v, w])[keep]
        self.gr = rng.uniform(0.55, 1.05, len(self.g))
        self.gang = rng.uniform(0, math.pi, len(self.g))
        # cellule del parenchima (nuclei)
        m = 70
        self.c = np.column_stack([rng.uniform(0.12, 0.92, m), rng.uniform(-0.75, 0.75, m), rng.uniform(-0.5, 0.5, m)])
        self.cr = rng.uniform(2.5, 4.0, m)
        # coda: anelli di fibre muscolari e piccoli nuclei
        self.tph = rng.uniform(0, 6.28)
        self.tn = rng.uniform(0.02, 0.97, 60)
        self.tnv = rng.uniform(-0.6, 0.6, 60)
        self.seed = seed


class CercPose:
    """Posa nel piano: posizione del punto di attacco coda-corpo, orientamento, deformazioni."""

    def __init__(self, X, ang, tail_mid=None, bend=0.0, contract=0.0, z=0.0, sc=1.0, squeeze=0.0):
        self.sc = sc                         # scala complessiva (cercarie immature)
        self.squeeze = squeeze               # 0..1: corpo strizzato (passaggio da un poro)
        self.X = np.asarray(X, float)        # (x, y) giunzione corpo-coda
        self.ang = ang                       # direzione dell'asse corpo (verso anteriore)
        self.tail_mid = tail_mid             # (NT, 2) linea mediana della coda nel riferimento del corpo
        self.bend = bend
        self.contract = contract             # 0..1: corpo che si accorcia e si arrotonda
        self.z = z


def tail_shape(t, freq=14.0, amp=1.0, k_waves=1.1, phase=0.0, n=NT, L=CT_L, curl=0.0):
    """Linea mediana della coda (riferimento corpo: x verso la coda, y laterale), onda che viaggia verso
    la punta; ampiezza crescente verso la punta."""
    q = np.linspace(0, 1, n)
    A = amp * (0.06 + 0.20 * q ** 1.4) * L * 0.5
    ph = 2 * math.pi * (k_waves * q - freq * t) + phase
    y = A * np.sin(ph) + curl * L * 0.25 * q ** 2
    # lunghezza d'arco costante: si ricampiona su una curva di lunghezza L
    x = q * L * 1.25
    P = np.column_stack([x, y])
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.linspace(0, L, n)
    return np.column_stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])])


def body_axis(pose):
    """Asse del corpo nel mondo (dalla punta anteriore alla giunzione con la coda)."""
    c, s = math.cos(pose.ang), math.sin(pose.ang)
    Lb = CB_L * (1 - 0.30 * pose.contract) * pose.sc * (1 + 0.25 * pose.squeeze)
    u = np.linspace(0, 1, NB)
    # leggera flessione del corpo
    lat = pose.bend * Lb * 0.15 * np.sin(math.pi * u)
    xl = (1 - u) * Lb
    P = np.column_stack([pose.X[0] + c * xl - s * lat, pose.X[1] + s * xl + c * lat, np.full(NB, pose.z)])
    return Axis(P), Lb


def tail_axis(pose):
    c, s = math.cos(pose.ang), math.sin(pose.ang)
    M = pose.tail_mid
    # la coda parte dalla giunzione verso -direzione del corpo
    P = np.column_stack([pose.X[0] - c * M[:, 0] + s * M[:, 1], pose.X[1] - s * M[:, 0] - c * M[:, 1],
                         np.full(len(M), pose.z)])
    return Axis(P)


def render_cercaria(cv, pose, st, t, tail=True, dark=1.0, tail_alpha=1.0, body_scale=1.0):
    cam = cv.cam
    ax, Lb = body_axis(pose)
    k = pose.contract
    sc = pose.sc
    sq = 1 - 0.38 * pose.squeeze
    body_scale = body_scale * sc
    wprof = CB_W * body_profile(ax.u) * (1 - 0.05 * k) * body_scale * sq
    hprof = CB_H * body_profile(ax.u) ** 0.6 * (1 + 0.5 * k) * body_scale
    z = pose.z
    cen = 0.5 * (ax.P[0] + ax.P[-1])
    Rb = rotz(pose.ang)
    p = ellipsoid(cam, cen, Rb, (0.5 * Lb, CB_W * (1 - 0.05 * k) * body_scale * 0.97 * sq,
                                 CB_H * (1 + 0.5 * k) * body_scale))
    add_shape(cv, z, p, dn=0.026, od=0.0075 * dark, odc=CYST_ODC)
    T = ax.T
    N = np.column_stack([-T[:, 1], T[:, 0], np.zeros(len(T))])

    def B(u, v, w):
        """coordinate di corpo (u lungo, v laterale -1..1, w spessore -1..1) -> mondo"""
        u = np.clip(u, 0, 1)
        i = u * (NB - 1)
        P = np.column_stack([np.interp(i, np.arange(NB), ax.P[:, j]) for j in range(3)])
        Nn = np.column_stack([np.interp(i, np.arange(NB), N[:, j]) for j in range(3)])
        wv = np.interp(u, ax.u, wprof)
        hv = np.interp(u, ax.u, hprof)
        return P + Nn * (v * wv)[:, None] + np.array([0, 0, 1.0])[None, :] * (w * hv)[:, None]

    # granuli cistogeni: scuri, densi
    G = B(st.g[:, 0], st.g[:, 1] * np.sqrt(np.clip(1 - st.g[:, 2] ** 2, 0, 1)), st.g[:, 2])
    splat_groups(cv, G, st.gr, dn=0.10, od=1.5 * dark, odc=CYST_ODC, ngroups=5)
    # nuclei del parenchima
    C = B(st.c[:, 0], st.c[:, 1], st.c[:, 2])
    splat_groups(cv, C, st.cr * 0.5, dn=0.05, ngroups=3)
    # ventosa orale e ventrale: coppe muscolari (guscio di ellissoide) con lume
    Ra = rotz(pose.ang)
    for (u0, r, depth) in ((0.095, 23.0 * sc, 0.0), (0.56, 30.0 * sc, -0.3)):
        c = B(np.array([u0]), np.array([0.0]), np.array([depth]))[0]
        po = ellipsoid(cam, c, Ra, (r, r, r * 0.85))
        pi = ellipsoid(cam, c + np.array([0, 0, -r * 0.35]), Ra, (r * 0.55, r * 0.55, r * 0.6))
        add_shape(cv, c[2], sub_patch(po, pi), dn=0.035, od=0.002, odc=(0.7, 0.9, 1.1))
        # fibre radiali della ventosa
        ang = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        rr = np.linspace(0.6, 0.95, 5)
        A_, RR = np.meshgrid(ang, rr)
        X = c[0] + (RR * r * np.cos(A_ + pose.ang)).ravel()
        Y = c[1] + (RR * r * np.sin(A_ + pose.ang)).ravel()
        granules(cv, c[2], X, Y, np.full(X.size, 0.6), dn=0.05)
    # faringe ed esofago
    c = B(np.array([0.17]), np.array([0.0]), np.array([0.0]))[0]
    pe = ellipsoid(cam, c, Ra, (11.0 * sc, 8.0 * sc, 8.0 * sc))
    add_shape(cv, c[2], pe, dn=0.03)
    # ciechi intestinali: due tubi laterali
    for side in (-1, 1):
        uu = np.linspace(0.2, 0.92, 24)
        vv = side * (0.18 + 0.32 * np.sin(np.clip((uu - 0.2) / 0.25, 0, 1) * math.pi / 2))
        Pg = B(uu, vv, np.zeros(uu.size))
        pg = tube(cam, Pg[:, :2], np.full(len(uu), 7.5 * sc), np.full(len(uu), 6.0 * sc))
        add_shape(cv, z, pg, dn=-0.012, od=0.004, odc=GUT_ODC)
    # vescica escretrice
    c = B(np.array([0.93]), np.array([0.0]), np.array([0.0]))[0]
    pv = ellipsoid(cam, c, Ra, (12.0 * sc, 16.0 * sc, 10.0 * sc))
    add_shape(cv, c[2], pv, dn=-0.02)
    # coda
    if tail and pose.tail_mid is not None and tail_alpha > 0.01:
        render_tail(cv, tail_axis(pose), st, sc, z, tail_alpha)
    return ax


def render_tail(cv, tax, st, sc=1.0, z=0.0, tail_alpha=1.0):
    cam = cv.cam
    q = tax.u
    rt = CT_R0 * sc * (1 - 0.78 * q ** 1.1) * (1 + 0.1 * np.exp(-q / 0.04))
    pt = tube(cam, tax.P[:, :2], rt, rt * 0.85)
    add_shape(cv, z, pt, dn=0.024 * tail_alpha)
    # pieghe dorso-laterali: lamina sottile e più larga
    fin = rt + 9.0 * sc * np.sin(np.clip(q, 0, 1) * math.pi) ** 0.6
    pf = tube(cam, tax.P[:, :2], fin, np.full(len(q), 1.4))
    add_shape(cv, z, pf, dn=0.020 * tail_alpha)
    # striatura muscolare e nuclei
    TT = tax.T
    NN = np.column_stack([-TT[:, 1], TT[:, 0]])
    n = len(q)
    qq = np.linspace(0.01, 0.99, 160)
    i = qq * (n - 1)
    Px = np.interp(i, np.arange(n), tax.P[:, 0])
    Py = np.interp(i, np.arange(n), tax.P[:, 1])
    nx = np.interp(i, np.arange(n), NN[:, 0])
    ny = np.interp(i, np.arange(n), NN[:, 1])
    r_ = np.interp(qq, q, rt)
    for vv in (-0.55, 0.0, 0.55):
        granules(cv, z, Px + nx * r_ * vv, Py + ny * r_ * vv, np.full(qq.size, 0.55), dn=0.05 * tail_alpha)
    i2 = st.tn * (n - 1)
    Px = np.interp(i2, np.arange(n), tax.P[:, 0]) + np.interp(i2, np.arange(n), NN[:, 0]) * st.tnv * np.interp(st.tn, q, rt)
    Py = np.interp(i2, np.arange(n), tax.P[:, 1]) + np.interp(i2, np.arange(n), NN[:, 1]) * st.tnv * np.interp(st.tn, q, rt)
    granules(cv, z, Px, Py, np.full(Px.size, 1.0), dn=0.06 * tail_alpha)


# ------------------------------------------------------------------------------------------ nuoto (RFT 2D)
ZT, ZN = 1.0, 1.8          # coefficienti di attrito tangenziale e normale (rapporto ~1,8 per corpi snelli)


def rft2d(X, T, w, udef):
    """Velocità rigide (Ux, Uy, Om) che annullano forza e momento totali (Stokes, 2D)."""
    tx, ty = T[:, 0], T[:, 1]
    nx, ny = -ty, tx

    def force(ux, uy):
        ut = ux * tx + uy * ty
        un = ux * nx + uy * ny
        return -(ZT * ut * tx + ZN * un * nx) * w, -(ZT * ut * ty + ZN * un * ny) * w

    A = np.zeros((3, 3))
    cols = []
    for (Ux, Uy, Om) in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        vx = Ux - Om * X[:, 1]
        vy = Uy + Om * X[:, 0]
        fx, fy = force(vx, vy)
        cols.append([fx.sum(), fy.sum(), (X[:, 0] * fy - X[:, 1] * fx).sum()])
    A = np.array(cols).T
    fx, fy = force(udef[:, 0], udef[:, 1])
    b = -np.array([fx.sum(), fy.sum(), (X[:, 0] * fy - X[:, 1] * fx).sum()])
    return np.linalg.solve(A, b)


class CercSwim:
    """Integra il nuoto: la coda ondula (onda verso la punta), il corpo segue per RFT."""

    def __init__(self, X0, ang0, freq=14.0, amp=1.0, seed=0, gain=2.2):
        self.X = np.array(X0, float)
        self.ang = ang0
        self.freq, self.amp = freq, amp
        self.t = 0.0
        self.prev = None
        self.gain = gain           # la RFT con questo modello sottostima la spinta: fattore sulla media
        self.rng = np.random.default_rng(seed)
        self.v_lp = np.zeros(2)

    def shape(self, t, amp, freq):
        # punti in riferimento del corpo: corpo (x<0 verso l'anteriore) + coda (x>0)
        M = tail_shape(t, freq=freq, amp=amp)
        ub = np.linspace(0, 1, 14)
        Pb = np.column_stack([-(1 - ub) * CB_L, np.zeros(14)])
        P = np.vstack([Pb, M])
        wb = np.full(14, 2.6)
        wt = np.full(len(M), 1.0) * (1 - 0.6 * np.linspace(0, 1, len(M)))
        return P, np.concatenate([wb, wt]), M

    def step(self, dt, amp=None, freq=None, steer=0.0):
        amp = self.amp if amp is None else amp
        freq = self.freq if freq is None else freq
        P, w, M = self.shape(self.t, amp, freq)
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        if self.prev is None or self.prev.shape != P.shape:
            ud = np.zeros_like(P)
        else:
            ud = (P - self.prev) / dt
        self.prev = P
        # nel riferimento del corpo: x verso la coda = -direzione di nuoto
        Ux, Uy, Om = rft2d(P, T, w, ud)
        c, s = math.cos(self.ang), math.sin(self.ang)
        # x_corpo verso la coda -> mondo: (-c, -s); y_corpo -> (s, -c)
        V = np.array([-c * Ux + s * Uy, -s * Ux - c * Uy])
        g = 1 - math.exp(-dt / 0.2)
        self.v_lp += (V - self.v_lp) * g
        V = V + (self.gain - 1.0) * self.v_lp
        self.X = self.X + V * dt
        self.ang += (Om + steer) * dt
        self.t += dt
        return self.X.copy(), self.ang, M
