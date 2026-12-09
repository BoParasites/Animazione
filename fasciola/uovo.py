"""
Uovo di Fasciola hepatica.

  * ellissoidale, opercolato, 130-150 × 60-90 µm, giallo-bruno; emesso non embrionato con la bile e
    le feci (CDC, DPDx): qui 142 × 80 µm;
  * contiene lo zigote (polo opercolare) circondato da cellule vitelline ricche di granuli di tuorlo;
  * in acqua il miracidio si sviluppa in 13-15 giorni a 26 °C (Hussein et al. 2010);
  * schiusa (Schmidt 1998): le vescicole glicaniche delle cellule vitelline confluiscono in due vacuoli
    tra embrione e guscio; luce e lieve aumento di temperatura fanno salire la pressione idrostatica
    interna finché l'opercolo si apre e il miracidio esce.
Disposizione delle cellule, tempi delle divisioni e forma esatta dei vacuoli sono ricostruzioni.
"""
import math

import numpy as np

from .core import ellipsoid, add_shape, granules, rotz, rotx, smooth, smoother, lerp
from .corpo import Axis, ellipsoid_clip, sub_patch, resample, arclen
from .miracidio import render_mir, MIR_L, MIR_R, mir_profile, NAX

SHELL_ODC = (0.25, 0.55, 1.25)
YOLK_ODC = (0.30, 0.70, 1.50)


def smin(a, b, k=4.0):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


class Egg:
    def __init__(self, seed, pos, ang, tilt=0.0, scale=1.0, A=(71.0, 40.0, 37.0), ncells=34):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.A = np.array(A, float) * scale
        self.pos = np.array(pos, float)
        self.ang = ang
        self.R = rotz(ang) @ rotx(tilt)
        a, b, c = self.A
        self.xcut = -a + 4.6
        k = math.sqrt(1 - (self.xcut / a) ** 2)
        self.ring = (b * k, c * k)
        Ai = self.A - 2.4
        self.Ai = Ai
        # --- cellule vitelline: impacchettamento per repulsione
        n = ncells
        P = rng.uniform(-1, 1, (n * 4, 3)) * Ai * 0.8
        P = P[np.sum((P / Ai) ** 2, 1) < 0.64][:n]
        d0 = (4 / 3 * math.pi * np.prod(Ai) / n) ** (1 / 3) * 1.05
        for _ in range(80):
            D = P[:, None, :] - P[None, :, :]
            dist = np.linalg.norm(D, axis=2) + np.eye(len(P)) * 1e6
            push = np.clip(d0 - dist, 0, None)[..., None] * D / dist[..., None]
            P += 0.25 * push.sum(1)
            e = np.sqrt(np.sum((P / (Ai - 9)) ** 2, 1))
            P = np.where((e > 1)[:, None], P / e[:, None], P)
        dist = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) + np.eye(len(P)) * 1e6
        self.cells = []
        for i in range(len(P)):
            r = 0.52 * dist[i].min()
            # le cellule vicino al guscio sono schiacciate
            e = math.sqrt(np.sum((P[i] / Ai) ** 2))
            r = min(r, max(6.0, (1 - e) * min(Ai) * 1.1 + 4))
            Rc = rotz(rng.uniform(0, 6.28)) @ rotx(rng.uniform(0, 3.14))
            gn = int(70 + 40 * rng.random())
            g = rng.normal(0, 0.42, (gn * 2, 3))
            g = g[np.sum(g ** 2, 1) < 0.95][:gn] * r
            gr = rng.uniform(0.45, 1.05, len(g))
            nd = rng.integers(0, 4)
            dpos = rng.normal(0, 0.3, (nd, 3)) * r
            dr = rng.uniform(1.3, 2.5, nd)
            self.cells.append(dict(p=P[i], r=r, R=Rc, g=g, gr=gr, d=dpos, dr=dr, flat=rng.uniform(0.8, 1.0)))
        # granuli di tutte le cellule in coordinate locali (per spostarli durante lo sviluppo)
        G, Gr, D, Dr = [], [], [], []
        for cdef in self.cells:
            G.append(cdef['p'] + cdef['g'])
            Gr.append(cdef['gr'])
            D.append(cdef['p'] + cdef['d'])
            Dr.append(cdef['dr'])
        self.G = np.vstack(G)
        self.Gr = np.concatenate(Gr)
        self.D = np.vstack(D) if D else np.zeros((0, 3))
        self.Dr = np.concatenate(Dr) if Dr else np.zeros(0)
        self.gkeep = rng.random(len(self.G))     # soglia di consumo del tuorlo
        # destinazione dei granuli residui: verso la periferia e il polo abopercolare
        dirs = self.G / np.maximum(np.linalg.norm(self.G / Ai, axis=1, keepdims=True), 1e-6)
        rr = rng.uniform(0.80, 0.95, (len(self.G), 1))
        tgt = dirs * rr
        tgt[:, 0] = np.where(rng.random(len(self.G)) < 0.45, np.abs(tgt[:, 0]) * 0.6 + 0.35 * Ai[0], tgt[:, 0])
        self.Gt = tgt
        # --- embrione: albero di divisioni (fino a 64 cellule)
        c0 = np.array([self.xcut + 22.0, rng.normal(0, 3), rng.normal(0, 2)])
        gens = [[(c0, 10.0)]]
        for gi in range(6):
            nxt = []
            for (p, r) in gens[-1]:
                axv = rng.normal(0, 1, 3)
                axv /= np.linalg.norm(axv)
                rn = r * 2 ** (-1 / 3)
                nxt.append((p + axv * rn * 0.95, rn))
                nxt.append((p - axv * rn * 0.95, rn))
            gens.append(nxt)
        self.gens = gens
        self.c0 = c0
        self.mir_twitch_ph = rng.uniform(0, 6.28, 4)
        self.dust = rng.normal(0, 1, (60, 3))

    # ----------------------------------------------------------------- geometria
    def w(self, q):
        """locale -> mondo"""
        return self.pos + np.asarray(q) @ self.R.T

    def hinge_pose(self, theta):
        """Posa dell'opercolo ruotato di theta attorno alla cerniera (lato +y dell'anello)."""
        H = np.array([self.xcut, self.ring[0], 0.0])
        Rz = rotz(-theta)
        c_loc = H + Rz @ (-H)
        return self.w(c_loc), self.R @ Rz

    def path(self):
        """Percorso della linea mediana del miracidio: dentro l'uovo fino all'opercolo, poi fuori."""
        a = self.A[0]
        B = np.array([a - 16.0, 7.0, 0.0])
        C1 = np.array([0.0, 11.0, 0.0])
        O = np.array([self.xcut, 0.0, 0.0])
        q = np.linspace(0, 1, 40)[:, None]
        inner = (1 - q) ** 2 * B + 2 * (1 - q) * q * C1 + q ** 2 * O
        dout = np.array([-1.0, -0.22, 0.0])
        dout /= np.linalg.norm(dout)
        tin = O - C1
        tin /= np.linalg.norm(tin)
        q2 = np.linspace(0, 1, 60)[1:, None]
        # uscita che si raccorda con la tangente di ingresso
        outer = O + np.outer(q2[:, 0] * 260, dout) + np.outer(np.sin(q2[:, 0] * math.pi / 2) * 0 + (1 - q2[:, 0]) ** 6 * 0, tin)
        P = np.vstack([inner, outer])
        P = resample(P, 400)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        sO = float(d[np.argmin(np.linalg.norm(P - O, axis=1))])
        return P, d, sO

    def mir_axis(self, sig_head, L, t=0.0, wob=0.0):
        """Asse del miracidio con la papilla in sig_head lungo il percorso; restituisce (Axis, sigma)."""
        if not hasattr(self, '_path'):
            self._path = self.path()
        P, d, sO = self._path
        sig = np.linspace(sig_head, sig_head - L, NAX)
        Q = np.column_stack([np.interp(sig, d, P[:, k]) for k in range(3)])
        if wob:
            Q[:, 2] += wob * np.sin(np.linspace(0, math.pi, NAX))
        return Axis(Q @ self.R.T + self.pos), sig, sO

    # ----------------------------------------------------------------- disegno
    def render(self, cv, t, dev, op=0.0, em=None, after=0.0, twitch=0.0, spin=0.6, mst=None, light=1.0,
               cil_override=None, draw_mir=True):
        """dev: sviluppo 0..1; op: apertura opercolo 0..1; em: uscita del miracidio 0..1 (None = dentro);
        after: tempo (s) dopo l'uscita completa (svuotamento)."""
        cam = cv.cam
        R = self.R
        z0 = self.pos[2]
        theta = math.radians(108) * smoother(op) if op > 0 else 0.0
        if op > 0:
            # su un lato si vede la fessura della cerniera; leggero rimbalzo
            theta += math.radians(6) * math.sin(min(op, 1) * math.pi * 3) * (1 - min(op, 1)) * 0
        # ---- guscio
        if theta <= 1e-4:
            po = ellipsoid(cam, self.pos, R, self.A)
            pi = ellipsoid(cam, self.pos, R, self.A - 1.4)
            sh = sub_patch(po, pi)
            add_shape(cv, z0, sh, dn=0.17, od=0.030, odc=SHELL_ODC)
            self._seam(cv, 1.0)
        else:
            n_b, d_b = np.array([-1.0, 0, 0]), -self.xcut
            po = ellipsoid_clip(cam, self.pos, R, self.A, n_b, d_b)
            pi = ellipsoid_clip(cam, self.pos, R, self.A - 1.4, n_b, d_b)
            add_shape(cv, z0, sub_patch(po, pi), dn=0.17, od=0.030, odc=SHELL_ODC)
            cc, Rc = self.hinge_pose(theta)
            n_c, d_c = np.array([1.0, 0, 0]), self.xcut
            po = ellipsoid_clip(cam, cc, Rc, self.A, n_c, d_c)
            pi = ellipsoid_clip(cam, cc, Rc, self.A - 1.4, n_c, d_c)
            add_shape(cv, cc[2], sub_patch(po, pi), dn=0.17, od=0.030, odc=SHELL_ODC)

        # ---- contenuto medio
        empty = smooth(after / 4.0) if em is not None and em >= 1 else 0.0
        dn_mean = lerp(0.026, 0.010, smooth((dev - 0.5) / 0.5)) * (1 - 0.55 * empty)
        od_mean = lerp(0.0060, 0.0030, smooth((dev - 0.4) / 0.6)) * (1 - 0.4 * empty)
        if theta <= 1e-4:
            pc = ellipsoid(cam, self.pos, R, self.Ai)
        else:
            pc = ellipsoid_clip(cam, self.pos, R, self.Ai, np.array([-1.0, 0, 0]), -self.xcut - 1.5)
        add_shape(cv, z0, pc, dn=dn_mean, od=od_mean, odc=YOLK_ODC)

        # ---- miracidio / embrione
        mir_ax, msig, R_eff = None, None, None
        if dev >= 0.35:
            fade = smooth((dev - 0.35) / 0.15)
            grow = smooth((dev - 0.35) / 0.35)
            L = lerp(58, 114, grow)
            if em is None:
                tw = twitch * (0.6 * math.sin(2 * math.pi * 0.9 * t + self.mir_twitch_ph[0]) +
                               0.4 * math.sin(2 * math.pi * 2.3 * t + self.mir_twitch_ph[1]))
                P, d, sO = self.path() if not hasattr(self, '_path') else self._path
                head = sO - 9 + 3.5 * tw
                ax, sig, sO = self.mir_axis(head, L, t, wob=1.5 * tw)
                rsc = lerp(1.30, 1.13, grow)
                R_eff = MIR_R * mir_profile(ax.u) * rsc
            else:
                P, d, sO = self.path() if not hasattr(self, '_path') else self._path
                Lx = lerp(114, MIR_L, smooth(em))
                head = sO - 9 + em * (Lx + 14)
                ax, sig, sO = self.mir_axis(head, Lx, t)
                rsc = np.where(sig < sO, 1.13 - 0.10 * np.clip((sO - sig) / 30, 0, 1), 1.0)
                R0 = MIR_R * mir_profile(ax.u) * rsc
                dist = np.abs(sig - sO)
                rop = 0.80 * self.ring[0]
                R_eff = smin(R0, rop + 0.50 * dist, 3.0)
                # la parte appena uscita si gonfia un poco
                R_eff = R_eff * (1 + 0.16 * np.exp(-((sig - sO - 16) / 13) ** 2) * (sig > sO) * (1 - smooth((em - 0.75) / 0.25)))
            mir_ax, msig = ax, sig
            form = smooth((dev - 0.52) / 0.25)
            eye = smooth((dev - 0.62) / 0.16)
            cil = smooth((dev - 0.78) / 0.15) * (0.25 + 0.75 * (twitch if em is None else 1.0))
            if cil_override is not None:
                cil = cil_override
            if mst is not None and fade > 0.01 and draw_mir:
                render_mir(cv, ax, t, mst, spin=spin, R=R_eff, form=form * fade, cil=cil * fade, eye=eye * fade,
                           inner=fade, body_dn=0.028 * fade, beat=16.0 + 6 * twitch)
        if dev < 0.52:
            self._morula(cv, dev, t)

        # ---- vacuoli di schiusa
        vg = smooth((dev - 0.80) / 0.18) * (1 - smooth(after / 3.0) if (em is not None and em >= 1) else 1.0)
        vac = []
        if vg > 0.01:
            for (q, rad) in ((np.array([self.A[0] - 26, -6.0, 3.0]), np.array([19, 25, 22])),
                             (np.array([-8.0, -24.0, -4.0]), np.array([28, 11, 14]))):
                rad = rad * vg
                if em is not None:
                    rad = rad * (1 + 0.10 * smooth(em * 3))
                p = ellipsoid(cam, self.w(q), R, rad)
                add_shape(cv, self.w(q)[2], p, dn=-0.016)
                vac.append((q, rad))
        # ---- cuscinetto viscoso all'estremità opercolare
        cush = smooth((dev - 0.85) / 0.15)
        if cush > 0.01:
            if op <= 0:
                q, rad, dn = np.array([self.xcut + 3.5, 0, 0]), np.array([4.0, 13.0, 12.0]), 0.010
            else:
                k = smooth(op)
                fade_c = 1 - smooth((after + (em or 0) * 2.0) / 2.5)
                q = np.array([self.xcut + 3.5 - 14 * k, -2 * k, 0])
                rad = np.array([4 + 7 * k, 13 + 4 * k, 12 + 3 * k])
                dn = 0.010 * fade_c
            p = ellipsoid(cam, self.w(q), R, rad)
            add_shape(cv, self.w(q)[2], p, dn=dn * cush)

        # ---- cellule vitelline e granuli
        self._yolk(cv, t, dev, mir_ax, R_eff, vac, theta, after if (em is not None and em >= 1) else 0.0, em)
        return mir_ax

    def _seam(self, cv, k):
        """Linea di sutura dell'opercolo sul guscio."""
        ry, rz = self.ring
        ph = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        q = np.column_stack([np.full(ph.size, self.xcut), (ry + 0.6) * np.cos(ph), (rz + 0.6) * np.sin(ph)])
        X = self.w(q)
        zz = X[:, 2]
        for m in (zz >= self.pos[2] + 8, np.abs(zz - self.pos[2]) <= 8, zz < self.pos[2] - 8):
            if m.any():
                granules(cv, float(np.mean(zz[m])), X[m, 0], X[m, 1], 0.45, dn=-0.10 * k, od=0.05 * k, odc=SHELL_ODC)

    def _morula(self, cv, dev, t):
        cam = cv.cam
        fade = 1 - smooth((dev - 0.36) / 0.16)
        if fade <= 0.01:
            return
        g = float(np.interp(dev, [0.0, 0.05, 0.13, 0.36], [0.0, 1.0, 3.0, 6.0]))
        gi = min(int(g), 6)
        f = g - gi
        sc = 1 + 0.9 * smooth(dev / 0.36)
        cells = []
        if gi >= 6:
            cells = self.gens[6]
            f = 0
        else:
            par = self.gens[gi]
            ch = self.gens[gi + 1]
            k = smooth((f - 0.55) / 0.45)        # la divisione avviene nell'ultima parte dell'intervallo
            for j, (p, r) in enumerate(par):
                c1, r1 = ch[2 * j]
                c2, r2 = ch[2 * j + 1]
                if k <= 0:
                    cells.append((p, r))
                else:
                    cells.append((lerp(p, c1, k), lerp(r, r1, k) * (1 - 0.08 * math.sin(math.pi * k))))
                    cells.append((lerp(p, c2, k), lerp(r, r2, k) * (1 - 0.08 * math.sin(math.pi * k))))
        for (p, r) in cells:
            q = self.c0 + (p - self.c0) * sc
            rr = r * sc ** 0.95
            X = self.w(q)
            pe = ellipsoid(cam, X, self.R, (rr, rr * 0.95, rr * 0.92))
            add_shape(cv, X[2], pe, dn=0.016 * fade, od=0.0008 * fade, odc=YOLK_ODC)
            pn = ellipsoid(cam, X, self.R, (rr * 0.38, rr * 0.38, rr * 0.36))
            add_shape(cv, X[2], pn, dn=-0.010 * fade)
            granules(cv, X[2], np.array([X[0]]), np.array([X[1]]), np.array([max(0.5, rr * 0.08)]), dn=0.2 * fade)

    def _yolk(self, cv, t, dev, mir_ax, R_eff, vac, theta, after, em):
        cam = cv.cam
        kb = 1 - smooth((dev - 0.10) / 0.32)       # confini cellulari visibili
        if kb > 0.01:
            for cdef in self.cells:
                X = self.w(cdef['p'])
                r = cdef['r']
                pe = ellipsoid(cam, X, self.R @ cdef['R'], (r * 1.05, r, r * 0.92 * cdef['flat']))
                add_shape(cv, X[2], pe, dn=0.016 * kb, od=0.0022 * kb, odc=YOLK_ODC)
        # granuli: consumo e spostamento
        mv = smooth((dev - 0.15) / 0.65)
        keep = self.gkeep > 0.72 * smooth((dev - 0.25) / 0.7)
        G = self.G[keep] * (1 - mv) + self.Gt[keep] * mv
        Gr = self.Gr[keep]
        D = self.D
        # agitazione browniana lenta del materiale residuo
        jit = 0.6 + 2.0 * after
        G = G + jit * np.sin(np.outer(np.ones(len(G)), [1.3, 1.7, 1.1]) * t + self.G[keep] * 0.37) * 0.5
        # esclusione dal corpo del miracidio e dai vacuoli
        if mir_ax is not None and R_eff is not None:
            Pl = (mir_ax.P - self.pos) @ self.R
            for _ in range(2):
                dv = G[:, None, :] - Pl[None, :, :]
                dd = np.linalg.norm(dv, axis=2)
                j = np.argmin(dd - R_eff[None, :], axis=1)
                pen = R_eff[j] + 2.0 - dd[np.arange(len(G)), j]
                m = pen > 0
                if m.any():
                    G[m] += dv[np.where(m)[0], j[m]] / np.maximum(dd[np.where(m)[0], j[m]], 1e-6)[:, None] * pen[m][:, None]
            if len(D):
                dv = D[:, None, :] - Pl[None, :, :]
                dd = np.linalg.norm(dv, axis=2)
                j = np.argmin(dd - R_eff[None, :], axis=1)
                pen = R_eff[j] + 3.0 - dd[np.arange(len(D)), j]
                m = pen > 0
                D = D.copy()
                if m.any():
                    D[m] += dv[np.where(m)[0], j[m]] / np.maximum(dd[np.where(m)[0], j[m]], 1e-6)[:, None] * pen[m][:, None]
        for (q, rad) in vac:
            e = (G - q) / rad
            n = np.linalg.norm(e, axis=1)
            m = n < 1.08
            if m.any():
                G[m] = q + (e[m] / np.maximum(n[m], 1e-3)[:, None] * 1.08) * rad
        # i granuli restano nel guscio
        e = np.sqrt(np.sum((G / (self.Ai - 1.5)) ** 2, 1))
        G = np.where((e > 1)[:, None], G / e[:, None], G)
        if theta > 0:
            G[:, 0] = np.maximum(G[:, 0], self.xcut + 2)
        X = self.w(G)
        from .corpo import splat_groups
        splat_groups(cv, X, Gr * (0.85 + 0.15 * kb), dn=0.16, od=0.12, odc=YOLK_ODC, ngroups=6)
        if len(D):
            XD = self.w(D)
            splat_groups(cv, XD, self.Dr, dn=0.13, od=0.10, odc=(0.15, 0.45, 1.6), ngroups=2)
