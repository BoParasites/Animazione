"""
Sporocisti e redie (stadi nella lumaca), ripresi come si fa al microscopio: estratti dalla lumaca e
osservati in acqua.

Sporocisti: sacco senza ciglia, senza bocca né intestino; parete sottile; dentro cellule germinali e
masse germinali che diventano redie.
Redia: corpo allungato con faringe muscolare, intestino a sacco (scuro per il tessuto dell'ospite
ingerito), collare, poro di nascita subito dietro il collare, due appendici posteriori (lappet);
dentro masse germinali e cercarie in formazione, che escono dal poro di nascita.
Dimensioni (stime, non verificate su fonti primarie): sporocisti ~330 µm; redia ~1,25 mm.
"""
import math

import numpy as np

from .core import ellipsoid, add_shape, granules, rotz, roty, rotx, smooth, smoother, lerp, tube
from .corpo import Axis, render_body, splat_groups, resample, sub_patch
from .cercaria import CercPose, CercStatic, render_cercaria, tail_shape, CB_L

GUT_ODC = (0.40, 0.75, 1.45)       # contenuto intestinale: giallo-bruno


def shell(cam, P, R, Hh, wall):
    a = tube(cam, P, R, Hh)
    b = tube(cam, P, np.maximum(R - wall, 0.5), np.maximum(Hh - wall, 0.5))
    return sub_patch(a, b)


def curved_axis(head, ang, L, curv, n=60, wob=None):
    """Asse nel piano con curvatura data (curv: funzione di u o costante) a partire dalla testa."""
    u = np.linspace(0, 1, n)
    k = curv(u) if callable(curv) else np.full(n, curv)
    th = ang + np.concatenate([[0], np.cumsum(k[1:] * np.diff(u) * L)])
    ds = L / (n - 1)
    x = head[0] - np.concatenate([[0], np.cumsum(np.cos(th[1:]) * ds)])
    y = head[1] - np.concatenate([[0], np.cumsum(np.sin(th[1:]) * ds)])
    z = np.full(n, head[2] if len(head) > 2 else 0.0)
    if wob is not None:
        z = z + wob(u)
    return Axis(np.column_stack([x, y, z]))


def unit_ball(rng, n):
    p = rng.normal(0, 1, (n * 3, 3))
    p = p[np.linalg.norm(p, axis=1) < 1.6][:n]
    return p / 1.6


class Sporocyst:
    def __init__(self, seed, L=330.0, Rmax=60.0):
        rng = np.random.default_rng(seed)
        self.L, self.Rmax = L, Rmax
        self.rng = rng
        n = 1500
        self.ts, self.tp = rng.uniform(0.02, 0.98, n), rng.uniform(0, 2 * math.pi, n)
        self.gc = [(rng.uniform(0.06, 0.94), rng.uniform(0, 2 * math.pi), rng.uniform(2.6, 4.2)) for _ in range(90)]
        # masse germinali: posizione lungo l'asse, inizio crescita, tipo
        self.balls = []
        slots = np.concatenate([np.linspace(0.14, 0.88, 7) + rng.uniform(-0.03, 0.03, 7),
                                rng.uniform(0.12, 0.9, 5)])
        for i, s0 in enumerate(slots):
            kind = 'redia' if i in (1, 3, 5) else 'ball'
            self.balls.append(dict(s=s0, phi=rng.uniform(0, 6.28), rho=rng.uniform(0.0, 0.6 if i >= 7 else 0.25),
                                   g0=rng.uniform(0.0, 0.3) if i < 7 else rng.uniform(0.2, 0.6),
                                   rmax=rng.uniform(26, 34) if kind == 'redia' else rng.uniform(12, 24), kind=kind,
                                   cells=unit_ball(rng, 160), tilt=rng.normal(0, 0.25), ph=rng.uniform(0, 6.28),
                                   gut=unit_ball(rng, 60)))
        self.gran = unit_ball(rng, 500)

    def profile(self, u):
        return np.clip(1 - np.abs(2 * u - 1) ** 3.5, 0.0, 1) ** 0.5 * (0.94 + 0.06 * np.sin(u * 7.1))

    def render(self, cv, t, g, head, ang, z=0.0):
        cam = cv.cam
        L = self.L * (1 + 0.35 * g)
        ax = curved_axis(np.array([head[0], head[1], z]), ang, L,
                         lambda u: 0.0016 * np.sin(2 * math.pi * (u * 0.8 - 0.07 * t)) + 0.0008)
        Rm = self.Rmax * (1 + 0.45 * g)
        wave = 1 + 0.07 * np.sin(2 * math.pi * (ax.u / 0.4 - 0.09 * t))
        R = np.maximum(Rm * self.profile(ax.u) * wave, 7.0)
        Hh = R * 0.85
        add_shape(cv, z, tube(cam, ax.P[:, :2], R, Hh), dn=0.007, od=0.0007, odc=(0.6, 0.8, 1.1))
        add_shape(cv, z, shell(cam, ax.P[:, :2], R, Hh, 3.5), dn=0.035)
        # tegumento: granulazione fine
        Xs = ax.map(self.ts, self.tp, np.full(self.ts.size, 0.98), R)
        splat_groups(cv, Xs, 0.45, dn=0.10, ngroups=5)
        # cellule germinali sulla parete
        for (s0, p0, r) in self.gc:
            c = ax.map(np.array([s0]), np.array([p0]), np.array([0.86]), R)[0]
            add_shape(cv, c[2], ellipsoid(cam, c, np.eye(3), (r, r, r)), dn=0.022)
            granules(cv, c[2], np.array([c[0]]), np.array([c[1]]), np.array([0.7]), dn=0.12)
        # granuli liberi nel liquido interno
        gp = self.gran
        Xg = ax.map(0.5 + 0.47 * gp[:, 0], np.arctan2(gp[:, 2], gp[:, 1]), 0.8 * np.hypot(gp[:, 1], gp[:, 2]), R)
        splat_groups(cv, Xg, 0.5, dn=0.08, ngroups=3)
        # masse germinali e redie in formazione
        for b in self.balls:
            grow = smooth((g - b['g0']) / 0.45)
            r = 6.0 + (b['rmax'] - 6.0) * grow
            Rs = float(np.interp(b['s'], ax.u, R))
            rho = min(b['rho'], max(0.0, (Rs - r - 4) / max(Rs, 1)))
            jig = 2.0 * np.array([math.sin(0.7 * t + b['ph']), math.cos(0.53 * t + b['ph']), 0])
            c = ax.map(np.array([b['s']]), np.array([b['phi']]), np.array([rho]), R)[0] + jig
            Pq, Tq, N1q, N2q = ax.at(np.array([b['s']]))
            a0 = math.atan2(Tq[0, 1], Tq[0, 0]) + b['tilt']
            Rr = rotz(a0)
            el = smooth((g - b['g0'] - 0.35) / 0.35) if b['kind'] == 'redia' else 0.0
            rad = np.array([r * (1 + 1.5 * el), r * (1 - 0.30 * el), r * (1 - 0.35 * el)])
            add_shape(cv, c[2], ellipsoid(cam, c, Rr, rad), dn=0.020, od=0.0015, odc=(0.6, 0.8, 1.1))
            cells = c + (b['cells'] * rad * 0.85) @ Rr.T
            splat_groups(cv, cells, 0.65 + 0.35 * grow, dn=0.16, ngroups=2)
            if el > 0.05:
                # faringe della futura redia e primo abbozzo dell'intestino
                fc = c + Rr @ np.array([rad[0] * 0.78, 0, 0])
                add_shape(cv, fc[2], ellipsoid(cam, fc, Rr, (7 * el + 1, 6 * el + 1, 6 * el + 1)), dn=0.05 * el)
                gc = c + (b['gut'] * np.array([rad[0] * 0.45, rad[1] * 0.25, rad[2] * 0.25]) +
                          np.array([rad[0] * 0.15, 0, 0])) @ Rr.T
                splat_groups(cv, gc, 0.7, dn=0.08 * el, od=0.6 * el, odc=GUT_ODC, ngroups=1)
        return ax


class Redia:
    U = np.array([0.0, 0.02, 0.06, 0.10, 0.13, 0.16, 0.25, 0.45, 0.65, 0.78, 0.82, 0.90, 0.96, 1.0])
    RP = np.array([0.12, 0.38, 0.46, 0.50, 0.60, 0.55, 0.72, 0.95, 1.0, 0.92, 0.86, 0.62, 0.40, 0.10])

    def __init__(self, seed, L=1250.0, Rmax=165.0, ncerc=3):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.L, self.Rmax = L, Rmax
        n = 2400
        self.ts, self.tp = rng.uniform(0.01, 0.99, n), rng.uniform(0, 2 * math.pi, n)
        self.gut = unit_ball(rng, 900)
        self.par = unit_ball(rng, 1600)
        self.balls = [dict(s=rng.uniform(0.80, 0.93), phi=rng.uniform(0, 6.28), rho=rng.uniform(0, 0.4),
                           r=rng.uniform(14, 30), cells=unit_ball(rng, 60), ph=rng.uniform(0, 6.28)) for _ in range(5)]
        self.cercs = []
        for i in range(ncerc):
            self.cercs.append(dict(s=0.52 + 0.24 * i / max(ncerc - 1, 1) + rng.uniform(-0.02, 0.02),
                                   v=rng.uniform(-0.15, 0.15), flip=rng.random() < 0.5, sc=rng.uniform(0.50, 0.58),
                                   st=CercStatic(100 + i), ph=rng.uniform(0, 6.28), tilt=rng.normal(0, 0.3)))
        self.ring_s = np.linspace(0.18, 0.95, 70)

    def radius(self, u, t):
        R = self.Rmax * np.interp(u, self.U, self.RP)
        wave = 1 + 0.07 * np.sin(2 * math.pi * (u / 0.33 - 0.35 * t))
        return np.maximum(R * wave, 6.0)

    def axis(self, t, head, ang, z=0.0):
        return curved_axis(np.array([head[0], head[1], z]), ang, self.L,
                           lambda u: 0.00045 * np.sin(2 * math.pi * (u * 0.9 - 0.10 * t)) + 0.0002)

    def pore(self, ax, R):
        """Punto e normale del poro di nascita (lato N1, subito dietro il collare)."""
        s0 = 0.165
        P, T, N1, N2 = ax.at(np.array([s0]))
        r = float(np.interp(s0, ax.u, R))
        return P[0] + N1[0] * r, N1[0], T[0]

    def render(self, cv, t, head, ang, z=0.0, pump=1.0, skip_cerc=None):
        cam = cv.cam
        ax = self.axis(t, head, ang, z)
        R = self.radius(ax.u, t)
        Hh = R * 0.82
        add_shape(cv, z, tube(cam, ax.P[:, :2], R, Hh), dn=0.010, od=0.0010, odc=(0.6, 0.8, 1.1))
        add_shape(cv, z, shell(cam, ax.P[:, :2], R, Hh, 5.0), dn=0.030)
        # tegumento e muscolatura circolare (anelli fini)
        Xs = ax.map(self.ts, self.tp, np.full(self.ts.size, 0.985), R)
        splat_groups(cv, Xs, 0.5, dn=0.09, ngroups=5)
        ph = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        S_, P_ = np.meshgrid(self.ring_s, ph)
        Xr = ax.map(S_.ravel(), P_.ravel(), np.full(S_.size, 0.97), R)
        splat_groups(cv, Xr, 0.45, dn=0.05, ngroups=4)
        # collare: cresta anulare
        ph2 = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        Xc = ax.map(np.full(ph2.size, 0.13), ph2, np.full(ph2.size, 1.0), R)
        splat_groups(cv, Xc, 2.2, dn=0.09, ngroups=3)
        # faringe che pompa
        pf = 1 + 0.12 * pump * math.sin(2 * math.pi * 1.1 * t) ** 2
        P, T, N1, N2 = ax.at(np.array([0.045]))
        c = P[0]
        Ra = rotz(math.atan2(T[0, 1], T[0, 0]))
        add_shape(cv, z, ellipsoid(cam, c, Ra, (30, 27 * pf, 25 * pf)), dn=0.045, od=0.002, odc=(0.7, 0.9, 1.1))
        add_shape(cv, z, ellipsoid(cam, c, Ra, (26, 5 * pf, 5)), dn=-0.03)
        ang_ = np.linspace(0, 2 * math.pi, 36, endpoint=False)
        for rr in (0.55, 0.75, 0.92):
            X = c[0] + Ra[0, 0] * 0 + np.cos(ang_) * 0 + (Ra @ np.vstack([np.cos(ang_) * 26 * rr, np.sin(ang_) * 24 * rr * pf, np.zeros(36)]))[0]
            Y = c[1] + (Ra @ np.vstack([np.cos(ang_) * 26 * rr, np.sin(ang_) * 24 * rr * pf, np.zeros(36)]))[1]
            granules(cv, z, X, Y, np.full(36, 0.7), dn=0.06)
        # intestino a sacco con contenuto scuro
        gs = 0.075 + (0.50 - 0.075) * (0.5 + 0.5 * self.gut[:, 0])
        gr = np.interp(gs, ax.u, R) * 0.34 * np.sqrt(np.clip(np.sin(math.pi * (gs - 0.075) / 0.425), 0.15, 1))
        Xg = ax.map(gs, np.arctan2(self.gut[:, 2], self.gut[:, 1]), np.hypot(self.gut[:, 1], self.gut[:, 2]) * gr / R.max() * 0 +
                    np.hypot(self.gut[:, 1], self.gut[:, 2]) * gr / np.interp(gs, ax.u, R), R)
        splat_groups(cv, Xg, 1.25, dn=0.09, od=1.1, odc=GUT_ODC, ngroups=3)
        uu = np.linspace(0.075, 0.50, 30)
        Pg = ax.at(uu)[0]
        rg = np.interp(uu, ax.u, R) * 0.36 * np.sqrt(np.clip(np.sin(math.pi * (uu - 0.075) / 0.425), 0.12, 1))
        add_shape(cv, z, tube(cam, Pg[:, :2], rg, rg * 0.9), dn=0.008, od=0.004, odc=GUT_ODC)
        # poro di nascita
        pp, pn, pt = self.pore(ax, R)
        add_shape(cv, z, ellipsoid(cam, pp, rotz(math.atan2(pn[1], pn[0])), (7, 10, 8)), dn=-0.04)
        # appendici posteriori (lappet)
        P, T, N1, N2 = ax.at(np.array([0.80]))
        r80 = float(np.interp(0.80, ax.u, R))
        for sgn in (-1, 1):
            d = sgn * N1[0] * 0.75 - T[0] * 0.66
            d /= np.linalg.norm(d)
            c = P[0] + sgn * N1[0] * (r80 - 4) + d * 22
            add_shape(cv, z, ellipsoid(cam, c, rotz(math.atan2(d[1], d[0])), (34, 15, 14)), dn=0.028)
        # parenchima: cellule sparse
        ps = 0.08 + 0.9 * (0.5 + 0.5 * self.par[:, 0])
        Xp = ax.map(ps, np.arctan2(self.par[:, 2], self.par[:, 1]), np.hypot(self.par[:, 1], self.par[:, 2]) * 0.92, R)
        splat_groups(cv, Xp, 0.9, dn=0.10, ngroups=4)
        # masse germinali posteriori
        for b in self.balls:
            Rs = float(np.interp(b['s'], ax.u, R))
            rho = min(b['rho'], max(0, (Rs - b['r'] - 6) / Rs))
            c = ax.map(np.array([b['s']]), np.array([b['phi']]), np.array([rho]), R)[0]
            c = c + 2 * np.array([math.sin(0.6 * t + b['ph']), math.cos(0.5 * t + b['ph']), 0])
            add_shape(cv, c[2], ellipsoid(cam, c, np.eye(3), (b['r'], b['r'] * 0.92, b['r'] * 0.9)), dn=0.02)
            splat_groups(cv, c + b['cells'] * b['r'] * 0.85, 0.7, dn=0.10, ngroups=2)
        # cercarie in formazione (corpo + coda ripiegata)
        for i, cc in enumerate(self.cercs):
            if skip_cerc is not None and i == skip_cerc:
                continue
            s0 = cc['s']
            P, T, N1, N2 = ax.at(np.array([s0]))
            Rs = float(np.interp(s0, ax.u, R))
            base = P[0] + N1[0] * cc['v'] * Rs * 0.5
            a = math.atan2(T[0, 1], T[0, 0]) + (math.pi if cc['flip'] else 0.0) + cc['tilt']
            tm = tail_shape(0.0, amp=0.0, L=420 * cc['sc'], curl=1.6 + 0.2 * math.sin(0.8 * t + cc['ph']))
            tm[:, 1] *= (1 if cc['flip'] else -1)
            pose = CercPose(base[:2] + np.array([math.cos(a), math.sin(a)]) * (-CB_L * cc['sc'] * 0.45), a,
                            tail_mid=tm, z=z + 4 * math.sin(0.4 * t + cc['ph']), sc=cc['sc'])
            render_cercaria(cv, pose, cc['st'], t, dark=0.7)
        return ax, R
