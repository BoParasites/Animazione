"""
Inquadrature nell'ospite definitivo (pecora, bovino, uomo): excistamento della metacercaria, giovane
fasciola che attraversa la parete intestinale, crescita durante la migrazione nel fegato.

Come nel video di riferimento (Bennett e Barlow 2021) queste scene sono in DIC su fondo rosa-rossastro.
Sono ricostruzioni di osservazioni in vitro/ex vivo: excistamento in vitro (CO₂, 39 °C, bile),
attraversamento di un segmento di intestino ex vivo, crescita del giovane (sequenza indicativa).
"""
import math

import numpy as np

from .core import Cam, Canvas, CW, CH, MG, W, H, Field, ellipsoid, add_shape, granules, rotz, smooth, lerp
from .scena import Shot, kf
from .corpo import splat_groups
from .giovane import (JuvStatic, render_juv, juv_axis, Path2, Crawl, MetaCyst, JL0, U_OS, U_VS, smooth_arr)
from .lumaca import smin
from .ambiente import Particles, Dust
from .testi import fade_in_out

G_PINK = 503.0                 # ritardo di fondo: rosa-rossastro come nel video di riferimento
GUTW_ODC = (0.50, 1.05, 1.05)  # tessuto intestinale: bruno-rossastro sul fondo rosa
RBC_ODC = (0.12, 1.25, 1.05)   # emoglobina: assorbe soprattutto il verde


def bez(P0, P1, P2, P3, n=200):
    q = np.linspace(0, 1, n)[:, None]
    return (1 - q) ** 3 * P0 + 3 * (1 - q) ** 2 * q * P1 + 3 * (1 - q) * q ** 2 * P2 + q ** 3 * P3


# ============================================================================================ excistamento
class ShotExcistamento(Shot):
    name = 'excistamento'
    dur = 12.0
    S = 2.4
    T_ACT = (1.0, 3.3)        # attivazione: movimenti dentro la cisti
    T_OPEN = 3.9              # il tappo ventrale cede
    T_OUT = 8.0               # la coda è fuori

    def setup(self):
        self.field = Field(909)
        self.dust_od = Dust(29).od_map(self.field.vig.shape)
        self.st = JuvStatic(17)
        self.cyst = MetaCyst(5)
        self.C = np.array([0.0, 0.0])
        # stessa cisti, stesso orientamento e posizione sullo schermo della fine dell'incistamento
        # (dissolvenza 'a raccordo'), poi la camera si avvicina
        self.cang = -2.6 + math.pi
        self.cam_start = (self.C[0] - 89.9, self.C[1] - 83.9, 1.55)
        th = -1.1                                    # direzione del tappo (in alto, un po' a destra)
        self.eh = np.array([math.cos(th), math.sin(th)])
        eb = np.array([-self.eh[1], self.eh[0]])
        self.eb = eb
        Rin = float(self.cyst.Rin[0]) - 2.0
        self.Rin = Rin
        rho = 30.0
        # percorso: anello interno (dentro la cisti) -> tratto radiale -> foro -> fuori, curvando
        ph = np.linspace(2 * math.pi * 1.05, 0, 160)
        loop = np.column_stack([-8 - rho * np.sin(ph), rho - rho * np.cos(ph)])
        straight = np.column_stack([np.linspace(-8, Rin, 40), np.zeros(40)])
        out = bez(np.array([Rin, 0.0]), np.array([Rin + 230.0, 0.0]), np.array([Rin + 330.0, 200.0]),
                  np.array([Rin + 560.0, 760.0]), 220)
        loc = np.vstack([loop, straight[1:], out[1:]])
        world = self.C[None, :] + loc[:, :1] * self.eh[None, :] + loc[:, 1:2] * eb[None, :]
        self.path = Path2(world)
        # s del foro
        dH = np.linalg.norm(self.path.xy - (self.C + Rin * self.eh)[None, :], axis=1)
        self.sH = float(self.path.s[int(np.argmin(dH))])
        self.Lin = 0.80 * JL0
        self.Lout = 1.35 * JL0
        self.s_end = self.sH + self.Lout + 30.0           # testa quando la coda è fuori
        self.crawl = Crawl(self.path, s_vs0=self.s_end - (U_VS - U_OS) * self.Lout - U_OS * self.Lout,
                           period=1.7, Lc=0.74, Le=1.35, phase0=0.5 - self.T_OUT / 1.7, probe=22.0, seed=3)
        self.parts = Particles(91, box=(2400.0, 1500.0), dens=0.55,
                               kinds=dict(fine=240, bact=0, floc=14, alga=0, diatom=0),
                               drift=(1.5, 0.8), zr=(-150, 150))
        rng = np.random.default_rng(5)
        self.plug_g = rng.normal(0, 1, (60, 3)) * np.array([7.0, 9.0, 5.0])

    # ---------------------------------------------------------------------------------------- moto
    def body(self, t):
        """-> (s_head, L, lat, grip, alpha) ; alpha: rotazione del percorso interno attorno alla cisti"""
        if t < self.T_OPEN:
            a_act = smooth((t - self.T_ACT[0]) / 0.6) * (1 - smooth((t - (self.T_ACT[1] - 0.2)) / 0.7))
            alpha = 0.55 * a_act * math.sin(2 * math.pi * 0.42 * (t - self.T_ACT[0])) * \
                (1 + 0.3 * math.sin(2 * math.pi * 1.1 * t))
            # spinte antero-posteriori contro la parete ventrale (dopo la bile)
            thr = smooth((t - 2.6) / 0.6)
            push = thr * (6.0 + 10.0 * max(0.0, math.sin(2 * math.pi * 1.6 * (t - 2.6))) ** 2)
            s_head = self.sH - 26.0 + push + 4.0 * a_act * math.sin(2 * math.pi * 0.9 * t)
            L = self.Lin * (1 + 0.06 * a_act * math.sin(2 * math.pi * 0.75 * t))
            return s_head, L, None, (0.0, 0.0), alpha
        if t < self.T_OUT:
            u = (t - self.T_OPEN) / (self.T_OUT - self.T_OPEN)
            # avanzamento a scatti (contrazioni peristaltiche)
            e = u - 0.55 * math.sin(2 * math.pi * 4 * u) / (2 * math.pi * 4)
            e = smooth(e) * 0.85 + 0.15 * e
            s_head = (self.sH - 20.0) + (self.s_end - self.sH + 20.0) * e
            L = lerp(self.Lin, self.Lout, smooth(u * 1.2))
            amp = 18.0 * smooth((u - 0.15) / 0.2)

            def lat(uu, amp=amp, t=t):
                return amp * math.sin(2 * math.pi * 1.2 * t) * np.clip(1 - uu / 0.3, 0, 1) ** 2 * (uu >= 0)
            return s_head, L, lat, (0.0, 0.0), 0.0
        s_head, L, lat, grip = self.crawl.state(t)
        return s_head, L, lat, grip, 0.0

    def hole_r(self, t):
        return 21.0 * smooth((t - self.T_OPEN) / 0.35)

    def cam(self, t):
        # raccordo con l'inquadratura precedente, poi dalla cisti alla giovane che si allontana
        hx, hy = self.path.at(self.body(t)[0] - 0.5 * self.Lout)
        k = smooth((t - 5.2) / 4.5)
        k0 = smooth((t - 0.6) / 1.6)
        cx = lerp(self.C[0] + 40.0, 0.5 * (self.C[0] + hx) + 60, k)
        cy = lerp(self.C[1] - 15.0, 0.5 * (self.C[1] + hy), k)
        cx = lerp(self.cam_start[0], cx, k0)
        cy = lerp(self.cam_start[1], cy, k0)
        s = lerp(self.S, 1.75, smooth((t - 4.8) / 5.0))
        s = lerp(self.cam_start[2], s, k0)
        return Cam(cx=cx, cy=cy, s=s, zf=0.0, kdof=0.12, G0=G_PINK, Ggrad=(-8.0, 6.0))

    def draw(self, cv, t):
        cam = cv.cam
        s_head, L, lat, grip, alpha = self.body(t)
        path = self.path
        if alpha != 0.0:
            # prima dell'apertura il giovane ruota dentro la cisti
            c, s_ = math.cos(alpha), math.sin(alpha)
            xy = path.xy - self.C[None, :]
            xy = np.column_stack([c * xy[:, 0] - s_ * xy[:, 1], s_ * xy[:, 0] + c * xy[:, 1]]) + self.C[None, :]
            path = Path2(xy)
        ax, sv = juv_axis(path, s_head, L, lat, z=2.0)
        # strettoie: parete della cisti e foro del tappo
        d = np.linalg.norm(ax.P[:, :2] - self.C[None, :], axis=1)
        inside = sv < self.sH
        # dentro la cisti il corpo è ripiegato su sé stesso: larghezza costante (bordi lisci)
        cap_in = np.where(inside, 36.0, 1e4)
        hr = self.hole_r(t)
        if t >= self.T_OPEN:
            cap_h = max(hr, 4.0) - 1.5 + 0.80 * np.abs(sv - self.sH)
            wcap = np.minimum(cap_in, cap_h)          # continuo: dentro min(36, foro), fuori solo il foro
        else:
            wcap = cap_in
        render_juv(cv, ax, self.st, t, L, g=0.0, z=2.0, wcap=wcap, sucker=grip, dark=1.15)
        self.cyst.render(cv, self.C, self.cang, hole_dir=self.eh if t >= self.T_OPEN else None,
                         hole_r=hr, z=2.0, t=t)
        # tappo: materiale mucoso spinto fuori che si disperde
        if t >= self.T_OPEN - 0.05:
            k = t - self.T_OPEN
            P = self.C + self.eh * (self.Rin + 10 + 38 * (1 - math.exp(-k / 0.8))) + self.eb * (-22 * k / (1 + k))
            G = np.column_stack([P[0] + self.plug_g[:, 0] * (1 + 0.5 * k), P[1] + self.plug_g[:, 1] * (1 + 0.5 * k),
                                 2.0 + self.plug_g[:, 2]])
            fade = math.exp(-k / 3.0)
            splat_groups(cv, G, 1.2, dn=0.05 * fade, od=0.20 * fade, odc=(0.6, 0.85, 1.15), ngroups=1)
            granules(cv, 2.0, G[::4, 0], G[::4, 1], np.full(len(G[::4]), 6.0), dn=0.012 * fade)
        self.parts.render(cv, t)

    def hud(self, t):
        return dict(kicker='9 · ospite definitivo', title='Excistamento',
                    text=['Ingerita con l\'erba, la metacercaria si attiva (CO₂, ambiente riducente, circa 39 °C);',
                          'nel duodeno la bile stimola la giovane fasciola a uscire dal tappo ventrale della cisti'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.5, self.dur - 0.3),
                    speed='tempo compresso', place='in vitro, con bile · DIC', scale=self.cam(t).s)


# ============================================================================================ parete intestinale
class GutWall:
    """Margine di un segmento di intestino (ex vivo): mucosa con villi rivolti verso sinistra, di forma e
    lunghezza irregolari; alcuni villi più in profondità (fuori fuoco). Statico: pre-calcolato per una camera."""

    def __init__(self, seed, x0=330.0, gap_y=40.0):
        rng = np.random.default_rng(seed)
        self.x0 = x0
        self.ph = rng.uniform(0, 6.28, 2)
        self.gap_y = gap_y
        self.villi = []          # a fuoco: (punti (k,2), raggio)
        self.back = []           # fuori fuoco
        y = -950.0
        while y < 950.0:
            r = rng.uniform(30, 50)
            if abs(y - gap_y) > 85:
                self.villi.append(self._villus(rng, y, r))
            y += 2 * r + rng.uniform(8, 55)
        for k in range(9):
            yb = rng.uniform(-950, 950)
            self.back.append(self._villus(rng, yb, rng.uniform(34, 52), z=rng.uniform(-70, -40)))

    def _villus(self, rng, yb, r, z=0.0):
        B = np.array([float(self.xb(yb)) + 10.0, yb])
        Lv = rng.uniform(140, 320)
        a0 = math.pi + rng.normal(0, 0.2)
        kap = rng.normal(0, 0.0022)
        q = np.linspace(0, Lv, 6)
        ang = a0 + kap * q
        P = B + np.column_stack([np.cumsum(np.cos(ang) * Lv / 5) - np.cos(ang[0]) * Lv / 5,
                                 np.cumsum(np.sin(ang) * Lv / 5) - np.sin(ang[0]) * Lv / 5])
        rr = r * (1 + 0.12 * np.sin(np.linspace(0, math.pi, 6)))      # un po' più larghi a metà
        return P, rr, z

    def xb(self, y):
        y = np.asarray(y, float)
        return self.x0 + 20 * np.sin(y / 380 + self.ph[0]) + 6 * np.sin(y / 97 + self.ph[1])

    @staticmethod
    def _vd(X, Y, v):
        """distanza firmata (>0 dentro) da un villo (catena di capsule)."""
        P, rr, z = v
        d = None
        for i in range(len(P) - 1):
            A, Bp = P[i], P[i + 1]
            ab = Bp - A
            L2 = float(ab @ ab)
            q = np.clip(((X - A[0]) * ab[0] + (Y - A[1]) * ab[1]) / L2, 0, 1)
            dd = np.hypot(X - (A[0] + q * ab[0]), Y - (A[1] + q * ab[1]))
            di = (rr[i] + (rr[i + 1] - rr[i]) * q) - dd
            d = di if d is None else np.maximum(d, di)
        return d

    def depth(self, X, Y):
        """Profondità (µm) dentro il tessuto a fuoco (>0 dentro): base unita ai villi."""
        d = X - self.xb(Y)
        for v in self.villi:
            d = np.maximum(d, self._vd(X, Y, v))
        return d

    def entry(self):
        y = self.gap_y
        Q = np.array([float(self.xb(y)), y])
        n = np.array([1.0, -20 / 380 * math.cos(y / 380 + self.ph[0]) - 6 / 97 * math.cos(y / 97 + self.ph[1])])
        return Q, n / np.linalg.norm(n)

    def bake(self, cam):
        import cv2
        rng = np.random.default_rng(11)
        cv = Canvas(cam)
        xs = (np.arange(CW, dtype=np.float32) + 0.5 - (W / 2 + MG)) / cam.s + cam.cx
        ys = (np.arange(CH, dtype=np.float32) + 0.5 - (H / 2 + MG)) / cam.s + cam.cy
        X, Y = np.meshgrid(xs, ys)
        nz = rng.normal(0, 1, (CH // 22 + 3, CW // 22 + 3)).astype(np.float32)
        nz = cv2.resize(cv2.GaussianBlur(nz, (0, 0), 1.3), (CW, CH), interpolation=cv2.INTER_CUBIC)
        nz /= (np.abs(nz).max() + 1e-6)
        # villi in profondità (fuori fuoco, sotto)
        for v in self.back:
            dv = self._vd(X, Y, v)
            rm = float(np.max(v[1]))
            Tv = 2 * np.sqrt(np.clip(rm * rm - (rm - dv) ** 2, 0, None)) * (dv > 0)
            cv.add_full(v[2], opd=(Tv * 0.010 * 1000.0).astype(np.float32),
                        od=(Tv[..., None] * 0.0050 * np.asarray(GUTW_ODC, np.float32)).astype(np.float32))
        db = X - self.xb(Y)
        Tb = 220.0 * np.sqrt(np.clip(db / 110.0, 0, 1))
        Tv = np.zeros_like(X)
        for v in self.villi:
            dv = self._vd(X, Y, v)
            rm = float(np.max(v[1]))
            Tv = np.maximum(Tv, 2 * np.sqrt(np.clip(rm * rm - (rm - dv) ** 2, 0, None)) * (dv > 0))
        Tt = np.maximum(Tb, Tv)
        dep = self.depth(X, Y)
        mott = 1.0 + 0.30 * nz * np.clip(dep / 40.0, 0, 1)
        Tm = 6.0 * np.sqrt(np.clip((dep + 6.0) / 6.0, 0, 1)) * (dep < 1.5)
        cv.add_full(cam.zf, opd=((Tt * 0.010 + Tm * 0.004) * 1000.0).astype(np.float32),
                    od=(Tt[..., None] * 0.0060 * mott[..., None] * np.asarray(GUTW_ODC, np.float32)).astype(np.float32))
        # contorno dell'unione (base + villi a fuoco), normale verso l'interno
        pts = []
        y0v, y1v = cam.cy - (H / 2 + MG) / cam.s - 60, cam.cy + (H / 2 + MG) / cam.s + 60
        yy = np.arange(y0v, y1v, 2.0)
        pts.append(np.column_stack([self.xb(yy), yy]))
        for P, rr, z in self.villi:
            for i in range(len(P) - 1):
                A, Bp = P[i], P[i + 1]
                ab = Bp - A
                Lseg = np.linalg.norm(ab)
                e = ab / Lseg
                nrm = np.array([-e[1], e[0]])
                q = np.arange(0, Lseg, 2.0)
                r_ = rr[i] + (rr[i + 1] - rr[i]) * q / Lseg
                for sg in (-1, 1):
                    pts.append(A[None, :] + q[:, None] * e[None, :] + sg * r_[:, None] * nrm[None, :])
            A, Bp = P[-2], P[-1]
            e = (Bp - A) / np.linalg.norm(Bp - A)
            nrm = np.array([-e[1], e[0]])
            a = np.arange(-math.pi / 2, math.pi / 2, 2.0 / rr[-1])
            pts.append(Bp[None, :] + rr[-1] * (np.cos(a)[:, None] * e[None, :] + np.sin(a)[:, None] * nrm[None, :]))
        P = np.vstack(pts)
        x0, y0, x1, y1 = cam.view(60)
        P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
        dP = self.depth(P[:, 0], P[:, 1])
        P = P[np.abs(dP) < 0.8]
        e = 1.0
        gx = (self.depth(P[:, 0] + e, P[:, 1]) - self.depth(P[:, 0] - e, P[:, 1])) / (2 * e)
        gy = (self.depth(P[:, 0], P[:, 1] + e) - self.depth(P[:, 0], P[:, 1] - e)) / (2 * e)
        Nn = np.column_stack([gx, gy])
        Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-6)
        # orlo a spazzola: linea fine e brillante
        granules(cv, 0.0, P[:, 0] + 0.5 * Nn[:, 0], P[:, 1] + 0.5 * Nn[:, 1], np.full(len(P), 0.5), dn=0.11)
        # cellule colonnari: pareti ogni ~6 µm, nuclei basali
        sel = P[::3]
        Ns = Nn[::3]
        dd = np.linspace(0.8, 24.0, 16)
        bx = (sel[:, None, 0] + dd[None, :] * Ns[:, None, 0]).ravel()
        by = (sel[:, None, 1] + dd[None, :] * Ns[:, None, 1]).ravel()
        granules(cv, 0.0, bx, by, np.full(bx.size, 0.5), dn=-0.05)
        for k in range(len(sel)):
            if rng.random() < 0.85:
                c = sel[k] + Ns[k] * (17.0 + rng.normal(0, 1.5)) + rng.uniform(-1.5, 1.5) * np.array([-Ns[k, 1], Ns[k, 0]])
                ang = math.atan2(Ns[k, 1], Ns[k, 0])
                el = ellipsoid(cam, np.array([c[0], c[1], rng.normal(0, 2.0)]), rotz(ang), (4.2, 1.9, 2.0))
                add_shape(cv, 0.0, el, dn=0.035, od=0.020, odc=GUTW_ODC)
        # cellule caliciformi: vacuoli chiari a calice
        for k in range(0, len(sel), 7):
            if rng.random() < 0.6:
                c = sel[k] + Ns[k] * rng.uniform(6.0, 10.0)
                ang = math.atan2(Ns[k, 1], Ns[k, 0])
                el = ellipsoid(cam, np.array([c[0], c[1], 0.0]), rotz(ang), (6.5, 4.5, 4.0))
                add_shape(cv, 0.0, el, dn=-0.025)
        # lamina propria: cellule sparse
        n = int((x1 - x0) * (y1 - y0) / 1400)
        cx = rng.uniform(x0, x1, n)
        cy = rng.uniform(y0, y1, n)
        m = self.depth(cx, cy) > 28.0
        for k in np.nonzero(m)[0]:
            r = rng.uniform(2.5, 4.0)
            el = ellipsoid(cam, np.array([cx[k], cy[k], rng.normal(0, 20)]), rotz(rng.uniform(0, 6.28)),
                           (r * 1.3, r, r * 0.8))
            add_shape(cv, 0.0, el, dn=0.025, od=0.010, odc=GUTW_ODC)
        # capillari dei villi con qualche globulo rosso
        for P, rr, z in self.villi:
            q = np.linspace(0.03, 0.97, 60)
            idx = q * (len(P) - 1)
            Px = np.interp(idx, np.arange(len(P)), P[:, 0])
            Py = np.interp(idx, np.arange(len(P)), P[:, 1])
            Tg = np.gradient(np.column_stack([Px, Py]), axis=0)
            Tg /= np.linalg.norm(Tg, axis=1, keepdims=True)
            Nv = np.column_stack([-Tg[:, 1], Tg[:, 0]])
            rq = np.interp(idx, np.arange(len(P)), rr)
            for off in (-0.45, 0.4):
                Pc = np.column_stack([Px, Py]) + (off * rq + 4.0 * np.sin(q * 11 + off))[:, None] * Nv
                for P_ in Pc[rng.random(len(Pc)) < 0.22]:
                    el = ellipsoid(cam, np.array([P_[0], P_[1], rng.normal(0, 3)]), rotz(rng.uniform(0, 6.28)),
                                   (3.6, 3.6, 1.2))
                    add_shape(cv, 0.0, el, dn=0.04, od=0.06, odc=RBC_ODC)
                granules(cv, 0.0, Pc[:, 0], Pc[:, 1], np.full(len(Pc), 1.6), dn=-0.02)
        return cv.collapse()


class ShotGiovane(Shot):
    name = 'giovane'
    dur = 11.0
    S = 1.55

    def setup(self):
        self.field = Field(1010)
        self.dust_od = Dust(31).od_map(self.field.vig.shape)
        self.gut = GutWall(7, x0=330.0, gap_y=40.0)
        self.cam0 = Cam(cx=40.0, cy=60.0, s=self.S, zf=0.0, kdof=0.12, G0=G_PINK, Ggrad=(-6.0, 8.0))
        self.baked = self.gut.bake(self.cam0)
        self.st = JuvStatic(23)
        Q, n = self.gut.entry()
        self.Q = Q
        # percorso: da sinistra in basso fino al punto d'ingresso, poi dentro la mucosa
        P0 = Q + np.array([-760.0, 330.0])
        path = np.vstack([bez(P0, P0 + np.array([260.0, -40.0]), Q - n * 330.0 + np.array([0, 60.0]), Q, 260),
                          Q[None, :] + np.outer(np.linspace(0, 520, 80)[1:], n)])
        self.path = Path2(path)
        dQ = np.linalg.norm(self.path.xy - Q[None, :], axis=1)
        self.sQ = float(self.path.s[int(np.argmin(dQ))])
        self.crawl = Crawl(self.path, s_vs0=self.sQ - 440.0, period=1.3, Lc=0.72, Le=1.55, probe=30.0, seed=8)
        self.parts = Particles(101, box=(2400.0, 1500.0), dens=0.45,
                               kinds=dict(fine=220, bact=40, floc=10, alga=0, diatom=0),
                               drift=(1.2, -0.5), zr=(-150, 150))

    def cam(self, t):
        return self.cam0

    def draw(self, cv, t):
        cv.add_full(cv.cam.zf, opd=self.baked[0], od=self.baked[1])
        s_head, L, lat, grip = self.crawl.state(t)
        ax, sv = juv_axis(self.path, s_head, L, lat, z=0.0)
        # strettoia dove il corpo attraversa l'epitelio; dentro il tessuto il corpo è un po' compresso
        wcap = 14.0 + 0.50 * np.abs(sv - self.sQ)
        render_juv(cv, ax, self.st, t, L, g=0.0, z=0.0, wcap=wcap, sucker=grip)
        gut = self.gut
        self.parts.render(cv, t, keep=lambda p: gut.depth(np.array([p[0]]), np.array([p[1]]))[0] < -6.0 or p[2] > 40)

    def hud(self, t):
        return dict(kicker='10 · parete intestinale', title='Giovane fasciola',
                    text=['Si aggrappa con le ventose e le spine del tegumento e in 2–3 ore attraversa',
                          'la parete dell\'intestino; poi raggiunge il fegato attraverso la cavità addominale'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.6, self.dur - 0.3),
                    speed='tempo compresso', place='intestino ex vivo · DIC', scale=self.S)


# ============================================================================================ crescita
class ShotCrescita(Shot):
    """Time-lapse indicativo della crescita durante la migrazione nel fegato (~6-7 settimane)."""
    name = 'crescita'
    dur = 10.0
    hold = 3
    WEEKS = 7.0

    def setup(self):
        self.field = Field(1111)
        self.dust_od = Dust(37).od_map(self.field.vig.shape)
        self.st = JuvStatic(41)
        self.parts = Particles(111, box=(6000.0, 3600.0), dens=0.5,
                               kinds=dict(fine=200, bact=0, floc=16, alga=0, diatom=0),
                               drift=(0.0, 0.0), zr=(-120, 120))
        rng = np.random.default_rng(3)
        # globuli rossi sparsi nel mezzo (danno l'idea della scala all'inizio)
        n = 90
        self.rbc = np.column_stack([rng.uniform(-1400, 1400, n), rng.uniform(-800, 800, n), rng.normal(0, 30, n),
                                    rng.uniform(0, 6.28, n)])

    def g(self, t):
        return float(np.clip((t - 0.6) / (self.dur - 1.6), 0, 1))

    def week(self, t):
        return 1 + int(self.g(t) * (self.WEEKS - 1) + 1e-6)

    def size(self, t):
        return JL0 * (1 + 16.0 * self.g(t))

    def cam(self, t):
        L = self.size(t)
        rng = np.random.default_rng(3000 + int(t * 10))
        s = 2.05 * JL0 / L
        return Cam(cx=rng.normal(0, 0.2) / s, cy=rng.normal(0, 0.2) / s, s=s, zf=0.0, kdof=0.12, G0=G_PINK,
                   Ggrad=(-6.0, 4.0), illum=1.0 + rng.normal(0, 0.006))

    def draw(self, cv, t):
        g = self.g(t)
        L0 = self.size(t)
        # movimento lento: onde lungo il corpo e piccole rotazioni (nel time-lapse appaiono a scatti)
        ang = -0.15 + 0.25 * math.sin(0.9 * t) + 0.05 * math.sin(3.1 * t)
        L = L0 * (1 + 0.10 * math.sin(2.3 * t) * (1 - 0.6 * g))
        ca, sa = math.cos(ang), math.sin(ang)
        q = np.linspace(-1.2, 1.2, 60)
        bend = 0.06 * L * math.sin(1.7 * t)
        xy = np.column_stack([q * L, bend * np.sin(math.pi * (q + 1.2) / 2.4) * np.cos(1.3 * t)])
        xy = np.column_stack([ca * xy[:, 0] - sa * xy[:, 1], sa * xy[:, 0] + ca * xy[:, 1]])
        path = Path2(xy)
        ax, sv = juv_axis(path, path.L / 2 + L / 2, L, z=0.0)
        render_juv(cv, ax, self.st, t, L, g=g, z=0.0)
        # particelle e globuli rossi: visibili solo finché l'ingrandimento è alto
        vis = 1.0 - smooth(g / 0.35)
        if vis > 0.02:
            self.parts.render(cv, t, gain=vis)
            cam = cv.cam
            for x, y, z, a in self.rbc:
                if cam.visible(x, y, 5):
                    el = ellipsoid(cam, np.array([x, y, z]), rotz(a) @ np.array([[1, 0, 0], [0, 0.94, -0.34],
                                                                                [0, 0.34, 0.94]]), (3.7, 3.7, 1.1))
                    add_shape(cv, z, el, dn=0.05 * vis, od=0.08 * vis, odc=RBC_ODC)

    def hud(self, t):
        return dict(kicker='11 · fegato', title='Migrazione e crescita',
                    text=['Per circa 6–7 settimane scava nel tessuto del fegato, si nutre e cresce;',
                          'l\'intestino si ramifica. Poi entra nei dotti biliari, dove diventa adulta'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.5, self.dur - 0.3),
                    speed='time-lapse', speed2='settimana %d' % self.week(t),
                    note='sequenza e dimensioni indicative', place='giovane in crescita · DIC',
                    scale=self.cam(t).s)
