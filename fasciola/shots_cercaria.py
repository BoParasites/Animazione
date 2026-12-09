"""
Cercarie libere e incistamento su una foglia (metacercaria).
"""
import math

import numpy as np

from .core import Cam, Canvas, Field, CW, CH, W, H, MG, smooth, smoother, lerp, rotz, ellipsoid, add_shape, granules
from .scena import Shot, kf
from .corpo import Axis, resample, sub_patch, splat_groups
from .cercaria import (CercPose, CercStatic, render_cercaria, render_tail, tail_shape, CercSwim, CB_L, CT_L,
                       CYST_ODC)
from .ambiente import Particles, Dust
from .testi import fade_in_out

LEAF_ODC = (1.25, 0.42, 1.05)        # clorofilla: assorbe rosso e blu
CHL_ODC = (1.35, 0.35, 1.10)


class ShotCercarie(Shot):
    name = 'cercarie'
    dur = 7.0
    S = 1.2

    def setup(self):
        self.field = Field(707)
        self.dust_od = Dust(19).od_map(self.field.vig.shape)
        self.sts = [CercStatic(200 + i) for i in range(3)]
        # partenze scelte con una ricerca casuale: corpi sempre separati, la prima resta in campo
        # (x0, y0, angolo, freq. coda, ampiezza/frequenza/fase della sterzata)
        starts = [(530.7, -294.5, 1.2336, 12.62, 0.549, 0.387, 1.126),
                  (-648.0, -164.9, -0.4391, 14.44, 0.195, 0.351, 1.384),
                  (6.0, 601.5, -1.7800, 13.71, 0.493, 0.510, 4.678)]
        dt = 1 / 240
        n = int(self.dur / dt) + 4
        self.tr = []
        for k, (x0, y0, a0, fq, sa, sf, sp) in enumerate(starts):
            sw = CercSwim((x0, y0), a0, freq=fq, amp=1.0, seed=k, gain=1.5)
            Xs, As, Ms = [], [], []
            for i in range(n):
                tt = i * dt
                Xi, Ai, Mi = sw.step(dt, steer=sa * math.sin(sf * tt + sp))
                Xs.append(Xi)
                As.append(Ai)
                Ms.append(Mi)
            self.tr.append((dt, np.array(Xs), np.array(As), np.array(Ms)))
        self.parts = Particles(71, dens=0.7, kinds=dict(fine=240, bact=70, floc=10, alga=3, diatom=3),
                               drift=(1.0, 0.5), zr=(-200, 200))

    def cam(self, t):
        # sfondo DIC con gradiente blu -> rosa (come nel video di riferimento)
        return Cam(cx=-60.0 + 12 * t, cy=60.0, s=self.S, zf=0.0, kdof=0.12, Ggrad=(-70.0, -25.0))

    def draw(self, cv, t):
        for k, (dt, Xs, As, Ms) in enumerate(self.tr):
            i = min(int(t / dt), len(Xs) - 1)
            pose = CercPose(Xs[i], As[i], tail_mid=Ms[i], z=[0.0, -14.0, 9.0][k])
            render_cercaria(cv, pose, self.sts[k], t, dark=1.4)
        self.parts.render(cv, t)

    def hud(self, t):
        return dict(kicker='7 · cercaria', title='Cercaria',
                    text=['Dopo alcune settimane le cercarie escono dalla lumaca e nuotano con la coda',
                          'Il corpo è scuro per i granuli delle cellule cistogene'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.4, self.dur - 0.3),
                    speed='tempo reale', speed2='velocità di nuoto stimata', place='acqua dolce · DIC', scale=self.S)


class Leaf:
    """Margine di una foglia d'erba: epidermide a cellule allungate, cloroplasti in profondità."""

    def __init__(self, seed, y0=40.0, T0=110.0):
        self.rng = np.random.default_rng(seed)
        self.y0, self.T0 = y0, T0
        self.ph = self.rng.uniform(0, 6.28, 2)

    def ye(self, x):
        x = np.asarray(x, float)
        return self.y0 + 18 * np.sin(x / 520 + self.ph[0]) + 5 * np.sin(x / 140 + self.ph[1])

    def bake(self, cam):
        rng = np.random.default_rng(3)
        cv = Canvas(cam)
        xs = (np.arange(CW, dtype=np.float32) + 0.5 - (W / 2 + MG)) / cam.s + cam.cx
        ys = (np.arange(CH, dtype=np.float32) + 0.5 - (H / 2 + MG)) / cam.s + cam.cy
        X, Y = np.meshgrid(xs, ys)
        d = Y - self.ye(X)
        T = self.T0 * np.sqrt(np.clip(d / 60.0, 0, 1))
        cv.add_full(cam.zf - 40.0, opd=(T * 0.010 * 1000).astype(np.float32),
                    od=(T[..., None] * 0.0042 * np.asarray(LEAF_ODC, np.float32)).astype(np.float32))
        x0, y0, x1, y1 = cam.view(80)
        # pareti delle cellule epidermiche (in superficie, a fuoco): file di cellule allungate
        rows = np.arange(self.y0 + 6, y1 + 30, 26.0)
        bx, by = [], []
        for j, yr in enumerate(rows):
            xx = x0 - 200 + rng.uniform(0, 160)
            while xx < x1 + 100:
                Lc = rng.uniform(90, 210)
                # parete trasversale
                yy = np.linspace(yr, yr + 26, 32)
                bx.append(np.full(yy.size, xx) + rng.normal(0, 0.4, yy.size))
                by.append(yy)
                xx += Lc
            xl = np.arange(x0 - 100, x1 + 100, 0.8)
            bx.append(xl)
            by.append(np.full(xl.size, yr) + 1.2 * np.sin(xl / 37.0 + j) + rng.normal(0, 0.2, xl.size))
        bx = np.concatenate(bx)
        by = np.concatenate(by)
        m = by > self.ye(bx) + 4
        granules(cv, 0.0, bx[m], by[m], np.full(int(m.sum()), 0.9), dn=0.16)
        # stomi: coppie di cellule di guardia
        for k in range(5):
            cx = rng.uniform(x0, x1)
            cy = rng.uniform(self.y0 + 60, y1)
            for sgn in (-1, 1):
                e = ellipsoid(cam, np.array([cx, cy + sgn * 4.5, 0.0]), np.eye(3), (14.0, 4.0, 5.0))
                add_shape(cv, 0.0, e, dn=0.03, od=0.01, odc=CHL_ODC)
        # cloroplasti nel mesofillo (sotto la superficie, sfocati)
        n = int((x1 - x0) * (y1 - self.y0) / 260)
        cx = rng.uniform(x0, x1, n)
        cy = rng.uniform(self.y0, y1, n)
        cz = rng.uniform(-90, -25, n)
        m = cy > self.ye(cx) + 15
        for zc in (-80, -60, -40):
            mm = m & (np.abs(cz - zc) <= 10)
            granules(cv, float(zc), cx[mm], cy[mm], np.full(int(mm.sum()), 2.4), dn=0.04, od=0.9, odc=CHL_ODC)
        return cv.collapse()


class ShotIncistamento(Shot):
    name = 'incistamento'
    dur = 11.0
    S = 1.55
    TA = 2.2               # attacco alla foglia
    TC = (3.2, 6.0)        # contrazione del corpo
    TW = (3.6, 7.5)        # formazione della cisti
    TD = 4.8               # distacco della coda

    def setup(self):
        self.field = Field(808)
        self.dust_od = Dust(23).od_map(self.field.vig.shape)
        self.leaf = Leaf(5, y0=40.0)
        self.cam0 = Cam(cx=-40.0, cy=60.0, s=self.S, zf=0.0, kdof=0.12, Ggrad=(-40.0, 0.0))
        self.baked = self.leaf.bake(self.cam0)
        self.st = CercStatic(321)
        self.A = np.array([60.0, 150.0])          # punto di attacco (ventosa ventrale) sulla foglia
        self.a_att = -2.6                           # orientamento del corpo da attaccato
        # avvicinamento: percorso curvo dall'alto a sinistra
        P0 = np.array([-700.0, -380.0])
        P1 = np.array([-420.0, -260.0])
        P2 = self.A + np.array([-260.0, -40.0])
        q = np.linspace(0, 1, 300)[:, None]
        path = (1 - q) ** 3 * P0 + 3 * (1 - q) ** 2 * q * P1 + 3 * (1 - q) * q ** 2 * P2 + q ** 3 * self.A
        self.path = path
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        self.pd = d
        self.rng = np.random.default_rng(1)
        self.parts = Particles(81, dens=0.6, kinds=dict(fine=220, bact=60, floc=8, alga=2, diatom=2),
                               drift=(1.0, 0.5), zr=(-150, 150))
        self.cyst_g = np.random.default_rng(9).normal(0, 1, (2600, 3))
        self.cyst_g /= np.linalg.norm(self.cyst_g, axis=1, keepdims=True)

    def body_state(self, t):
        """-> (punto della ventosa ventrale, angolo del corpo)"""
        if t < self.TA:
            u = smooth(t / self.TA) * 0.85 + 0.15 * t / self.TA
            sv = u * self.pd[-1]
            p = np.array([np.interp(sv, self.pd, self.path[:, 0]), np.interp(sv, self.pd, self.path[:, 1])])
            i = min(np.searchsorted(self.pd, sv), len(self.pd) - 2)
            v = self.path[i + 1] - self.path[max(i - 2, 0)]
            ang = math.atan2(v[1], v[0])
            # all'arrivo ruota verso l'orientamento finale
            k = smooth((t - (self.TA - 0.5)) / 0.5)
            dang = math.atan2(math.sin(self.a_att - ang), math.cos(self.a_att - ang))
            return p, ang + k * dang
        wob = 0.10 * math.sin(2 * math.pi * 1.3 * t) * (1 - smooth((t - self.TC[0]) / 1.5))
        return self.A.copy(), self.a_att + wob

    def cam(self, t):
        return self.cam0

    def draw(self, cv, t):
        cv.add_full(cv.cam.zf, opd=self.baked[0], od=self.baked[1])
        A, ang = self.body_state(t)
        k = smooth((t - self.TC[0]) / (self.TC[1] - self.TC[0]))
        cy = smooth((t - self.TW[0]) / (self.TW[1] - self.TW[0]))
        c, s_ = math.cos(ang), math.sin(ang)
        Lb = CB_L * (1 - 0.30 * k)
        # la ventosa ventrale (u = 0,56) resta sul punto d'attacco: la giunzione coda-corpo si ricava da lì
        X = A - np.array([c, s_]) * (1 - 0.56) * Lb
        amp = 1.0 if t < self.TA else 1.25
        attached_tail = t < self.TD
        tm = tail_shape(t, freq=14.0, amp=amp) if attached_tail else None
        pose = CercPose(X, ang, tail_mid=tm, z=6.0, contract=k)
        render_cercaria(cv, pose, self.st, t, dark=1.0 - 0.55 * cy)
        if not attached_tail:
            # coda staccata: continua a battere per un po' e si allontana
            dt = t - self.TD
            amp2 = 1.25 * math.exp(-dt / 2.5)
            M = tail_shape(t, freq=14.0 * (0.6 + 0.4 * math.exp(-dt / 2.0)), amp=amp2)
            Xd = self.tail_base(dt)
            a2 = ang + 0.25 * dt
            c2, s2 = math.cos(a2), math.sin(a2)
            P = np.column_stack([Xd[0] - c2 * M[:, 0] + s2 * M[:, 1], Xd[1] - s2 * M[:, 0] - c2 * M[:, 1],
                                 np.full(len(M), 6.0)])
            render_tail(cv, Axis(P), self.st, 1.0, 6.0, 1.0)
        if cy > 0.01:
            self.cyst(cv, A, ang, cy, k)
        self.parts.render(cv, t, keep=lambda p: p[1] < self.leaf.ye(p[0]) - 6.0 or p[2] > 30)

    def tail_base(self, dt):
        X0 = self.tail_x0()
        # si allontana lentamente all'indietro (spinta della coda da sola)
        away = np.array([-math.cos(self.a_att), -math.sin(self.a_att)])
        return X0 + away * (60.0 * (1 - math.exp(-dt / 1.6)) + 18.0 * dt)

    def tail_x0(self):
        k = smooth((self.TD - self.TC[0]) / (self.TC[1] - self.TC[0]))
        Lb = CB_L * (1 - 0.30 * k)
        return self.A - np.array([math.cos(self.a_att), math.sin(self.a_att)]) * (1 - 0.56) * Lb

    def cyst(self, cv, A, ang, cy, k):
        cam = cv.cam
        c, s_ = math.cos(ang), math.sin(ang)
        Lb = CB_L * (1 - 0.30 * k)
        cen = np.array([A[0] + c * (0.56 - 0.5) * Lb, A[1] + s_ * (0.56 - 0.5) * Lb, 6.0])
        R = np.array([108.0, 104.0, 70.0])
        Rr = rotz(ang)
        th = 3.0 + 6.0 * cy
        po = ellipsoid(cam, cen, Rr, R * (0.92 + 0.08 * cy))
        pi = ellipsoid(cam, cen, Rr, R * (0.92 + 0.08 * cy) - th)
        add_shape(cv, 6.0, sub_patch(po, pi), dn=0.045 * cy, od=0.012 * cy, odc=CYST_ODC)
        # alone mucoso esterno
        add_shape(cv, 6.0, ellipsoid(cam, cen, Rr, R + 10.0), dn=0.006 * cy)
        # granuli del materiale cistogeno deposti nella parete
        n = int(2600 * cy)
        G = cen + (self.cyst_g[:n] * (R * (0.92 + 0.08 * cy) - th * 0.5)) @ Rr.T
        splat_groups(cv, G, 0.9, dn=0.09, od=2.2 * cy, odc=CYST_ODC, ngroups=4)

    def hud(self, t):
        return dict(kicker='8 · metacercaria', title='Incistamento',
                    text=['La cercaria si fissa all\'erba o a piante acquatiche, perde la coda',
                          'e si chiude in una cisti: la metacercaria, la forma infettante'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.5, self.dur - 0.3),
                    speed='tempo compresso', place='foglia in acqua · DIC', scale=self.S)
