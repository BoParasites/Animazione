"""
Inquadrature nella lumaca ospite: penetrazione del miracidio (tempo reale, ×4, ×20).
"""
import math

import numpy as np

from .core import Cam, Field, smooth, smoother, lerp, rotz
from .scena import Shot, kf
from .corpo import Axis, resample
from .miracidio import MirStatic, render_mir, mir_profile, straight_axis, MIR_L, MIR_R, TIER_S, NAX
from .lumaca import TissueEdge, PlateDebris, smin
from .ambiente import Particles, Dust
from .testi import fade_in_out


def smooth_arr(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def bezier(P0, P1, P2, P3, n=400):
    q = np.linspace(0, 1, n)[:, None]
    return (1 - q) ** 3 * P0 + 3 * (1 - q) ** 2 * q * P1 + 3 * (1 - q) * q ** 2 * P2 + q ** 3 * P3


class ShotPenetrazione(Shot):
    name = 'penetrazione'
    dur = 12.5
    T1, T2 = 2.0, 5.0          # cambi di velocità: tempo reale -> ×4 -> ×20
    S = 3.1
    YQ = 30.0

    def tau(self, t):
        if t < self.T1:
            return t
        if t < self.T2:
            return self.T1 + 4.0 * (t - self.T1)
        return self.T1 + 4.0 * (self.T2 - self.T1) + 20.0 * (t - self.T2)

    def setup(self):
        self.field = Field(404)
        self.dust_od = Dust(11).od_map(self.field.vig.shape)
        self.tis = TissueEdge(3, x0=150.0)
        self.cam0 = Cam(cx=float(self.tis.xe(self.YQ)) - 70.0, cy=self.YQ + 25.0, s=self.S, zf=0.0, kdof=0.12)
        self.baked = self.tis.bake(self.cam0)
        self.mst = MirStatic(5)
        self.deb = PlateDebris(self.mst, seed=4)
        yq = self.YQ
        self.Q = np.array([float(self.tis.xe(yq)), yq, 0.0])
        n = self.tis.normal(yq)
        self.n = np.array([n[0], n[1], 0.0])
        Q2 = self.Q[:2]
        path = bezier(Q2 + np.array([-560.0, -250.0]), Q2 + np.array([-330.0, -220.0]),
                      Q2 - n * 200.0, Q2)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        self.app = (path, d)
        self.t_arr = 1.15
        L = MIR_L
        self.pen_tau = (self.tau(self.T2), self.tau(self.dur))
        # istanti (reali) di distacco degli ordini di placche
        taus = np.linspace(*self.pen_tau, 2000)
        pens = np.array([self.pen(x) for x in taus])
        det = []
        for k in range(5):
            if k == 0:
                det.append(self.tau(3.6))
                continue
            sig_need = TIER_S[k] * L - 4.0
            p_need = (sig_need - 2.0) / (L + 25.0)
            i = np.searchsorted(pens, p_need)
            det.append(float(taus[min(i, len(taus) - 1)]) if i < len(taus) else None)
        self.det = det
        self._cache = {}
        self.parts = Particles(41, dens=0.6, kinds=dict(fine=240, bact=80, floc=8, alga=2, diatom=2),
                               drift=(1.0, 0.5), zr=(-150, 150))

    def pen(self, tr):
        a, b = self.pen_tau
        u = np.clip((tr - a) / (b - a), 0, 1)
        u = u - 0.7 * math.sin(2 * math.pi * 5 * u) / (2 * math.pi * 5)
        return float(np.clip(u, 0, 1)) * 0.98

    def spin(self, tr):
        if tr < self.t_arr:
            return 2 * math.pi * 1.5 * tr
        s0 = 2 * math.pi * 1.5 * self.t_arr
        dt = tr - self.t_arr
        # rallenta: 1,5 giri/s -> ~0,1 giri/s (stima)
        return s0 + 2 * math.pi * (0.1 * dt + 1.4 * 0.35 * (1 - math.exp(-dt / 0.35)))

    def pose(self, tr):
        """-> (Axis, R_eff, plates mask)"""
        key = round(tr, 4)
        if key in self._cache:
            return self._cache[key]
        L = MIR_L
        n2 = self.n[:2]
        if tr < self.t_arr:
            path, d = self.app
            # velocità: 1,6 mm/s, poi frenata negli ultimi 120 µm
            total = d[-1]
            v = 1600.0
            t_brake = 0.22
            s_lin = v * (tr - (self.t_arr - (total - 120.0) / v - t_brake))
            s_head = min(s_lin, total - 120.0) if s_lin < total - 120 else total - 120.0 + 120.0 * smooth(
                (tr - (self.t_arr - t_brake)) / t_brake)
            s_head = float(np.clip(s_head, -400.0, total))
            if s_head < 0:
                head = path[0] + (path[1] - path[0]) / np.linalg.norm(path[1] - path[0]) * s_head
                dirv = (path[1] - path[0])
            else:
                head = np.array([np.interp(s_head, d, path[:, 0]), np.interp(s_head, d, path[:, 1])])
                i = min(np.searchsorted(d, s_head), len(d) - 2)
                dirv = path[i + 1] - path[max(i - 3, 0)]
            dirv = dirv / np.linalg.norm(dirv)
            ax = straight_axis(np.array([head[0], head[1], 0.0]), np.array([dirv[0], dirv[1], 0.0]))
            R = MIR_R * mir_profile(ax.u)
            out = (ax, R, np.ones(5))
        else:
            plates = np.array([0.0 if (self.det[k] is not None and tr >= self.det[k]) else 1.0 for k in range(5)])
            if tr < self.pen_tau[0]:
                # attaccato: oscillazioni, papilla premuta
                w = 0.16 * math.sin(2 * math.pi * 1.7 * tr) * math.exp(-(tr - self.t_arr) / 3.0) + \
                    0.05 * math.sin(2 * math.pi * 0.3 * tr)
                c, s_ = math.cos(w), math.sin(w)
                dirv = np.array([c * n2[0] - s_ * n2[1], s_ * n2[0] + c * n2[1], 0.0])
                push = 1.0 + 1.5 * smooth((tr - self.t_arr) / 4.0) + 0.8 * math.sin(2 * math.pi * 0.45 * tr) ** 2
                head = self.Q + dirv * push
                ax = straight_axis(head, dirv)
                pulse = 1 + 0.05 * math.sin(2 * math.pi * 0.45 * tr)
                R0 = MIR_R * mir_profile(ax.u) * pulse
                R = smin(R0, 7.0 + 0.6 * np.abs(np.linspace(0, -L, NAX) + push), 2.0)
                out = (ax, R, plates)
            else:
                p = self.pen(tr)
                sig_h = 2.5 + p * (L + 25.0)
                sig = sig_h - np.linspace(0, L, NAX)
                P = self.Q[None, :] + sig[:, None] * self.n[None, :]
                # dentro il tessuto il corpo si allunga e si assottiglia un poco
                ax = Axis(P)
                inside = np.clip(sig / 20.0, 0, 1)
                R0 = MIR_R * mir_profile(ax.u) * (1 - 0.18 * inside) * (1 - 0.05 * (1 - plates[np.clip(np.searchsorted(TIER_S, ax.u) - 1, 0, 4)]))
                R = smin(R0, 7.0 + 0.55 * np.abs(sig), 2.5)
                out = (ax, R, plates)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = out
        return out

    def cam(self, t):
        return self.cam0

    def draw(self, cv, t):
        tr = self.tau(t)
        cv.add_full(cv.cam.zf, opd=self.baked[0], od=self.baked[1])
        ax, R, plates = self.pose(tr)
        attached = tr >= self.t_arr
        render_mir(cv, ax, tr if not attached else t, self.mst, spin=self.spin(tr), R=R, plates=plates,
                   beat=18.0 if not attached else 6.0, cil=1.0 if tr < self.pen_tau[0] + 30 else 0.6)
        self.deb.render(cv, tr, self.det, lambda x: self.pose(x)[:2], self.spin)
        xe = self.tis.xe
        self.parts.render(cv, tr, keep=lambda p: p[0] < xe(p[1]) - 8.0)

    def hud(self, t):
        sp = 'tempo reale' if t < self.T1 else ('×4' if t < self.T2 else '×20')
        return dict(kicker='4 · lumaca ospite', title='Penetrazione',
                    text=['Il miracidio si fissa con la papilla all\'epitelio di _Galba truncatula_,',
                          'perde le placche ciliate ed entra nei tessuti'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.6, self.dur - 0.3),
                    speed=sp, place='_Galba truncatula_ · DIC', scale=self.S)


# ------------------------------------------------------------------------------------------ sporocisti
from .larve import Sporocyst, Redia
from .cercaria import CercPose, CercStatic, render_cercaria, tail_shape, CercSwim, CB_L, CT_L
from .corpo import resample


class ShotSporocisti(Shot):
    """Sporocisti estratta dalla lumaca, in acqua: time-lapse dello sviluppo delle masse germinali."""
    name = 'sporocisti'
    dur = 9.0
    hold = 3
    S = 3.0

    def setup(self):
        self.field = Field(505)
        self.dust_od = Dust(13).od_map(self.field.vig.shape)
        self.sp = Sporocyst(3)
        self.parts = Particles(51, dens=0.7, kinds=dict(fine=260, bact=60, floc=22, alga=0, diatom=0),
                               drift=(0.5, 0.3), zr=(-120, 120))

    def g(self, t):
        return float(np.clip(0.05 + 0.95 * t / (self.dur - 0.6), 0, 1))

    def cam(self, t):
        k = int(t * 10)
        rng = np.random.default_rng(2000 + k)
        return Cam(cx=95.0 + rng.normal(0, 0.3), cy=-30.0 + rng.normal(0, 0.3), s=self.S - 0.35 * smooth(t / self.dur),
                   zf=rng.normal(0, 0.6), kdof=0.12, illum=1 + rng.normal(0, 0.01))

    def draw(self, cv, t):
        g = self.g(t)
        self.sp.render(cv, t, g, (250.0 + 40 * g, -40.0 - 10 * g), 0.10)
        self.parts.render(cv, 13.0 * int(t * 10) % 997)

    def hud(self, t):
        return dict(kicker='5 · sporocisti', title='Sporocisti',
                    text=['Nella lumaca il miracidio diventa un sacco senza ciglia:',
                          'le sue cellule germinali formano, senza fecondazione, le redie'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.4, self.dur - 0.3),
                    speed='time-lapse', speed2='estratta dalla lumaca', place='_Galba truncatula_ · DIC',
                    scale=self.cam(t).s)


# ------------------------------------------------------------------------------------------ redia
class ShotRedia(Shot):
    """Redia che striscia; una cercaria esce dal poro di nascita e si allontana."""
    name = 'redia'
    dur = 11.0
    S = 1.05
    TE = (1.6, 7.6)          # uscita della cercaria
    SC = 0.86                # scala della cercaria che esce

    def setup(self):
        self.field = Field(606)
        self.dust_od = Dust(17).od_map(self.field.vig.shape)
        self.rd = Redia(4)
        self.cst = CercStatic(77)
        self.parts = Particles(61, dens=0.6, kinds=dict(fine=220, bact=60, floc=16, alga=0, diatom=0),
                               drift=(0.5, 0.3), zr=(-150, 150))
        # nuoto libero dopo l'uscita: si parte dalla posa finale
        X, ang = self.exit_pose(self.TE[1])[:2]
        sw = CercSwim(X, ang, freq=11.0, amp=0.0, seed=3, gain=2.0)
        dt = 1 / 240
        n = int((self.dur - self.TE[1]) / dt) + 4
        Xs, As, Ms = [], [], []
        for i in range(n):
            tt = i * dt
            amp = smooth(tt / 0.6)
            Xi, Ai, Mi = sw.step(dt, amp=amp, freq=11.0, steer=0.25 * math.sin(1.3 * tt))
            Xs.append(Xi)
            As.append(Ai)
            Ms.append(Mi)
        self.swim = (dt, np.array(Xs), np.array(As), np.array(Ms))

    def head(self, t):
        # striscia lentamente in avanti (verso destra)
        return np.array([520.0 + 6.0 * t, -60.0 + 1.0 * t]), 0.10

    def geom(self, t):
        h, a = self.head(t)
        ax = self.rd.axis(t, h, a)
        R = self.rd.radius(ax.u, t)
        return ax, R

    def exit_path(self, t):
        """Percorso della cercaria: dentro la redia lungo l'asse (lato del poro), curva verso il poro di
        nascita, poi fuori lungo la normale. -> (punti (n,2), lunghezze cumulate, sigma del poro)"""
        ax, R = self.geom(t)
        pp, pn, pt = self.rd.pore(ax, R)
        n2 = pn[:2] / np.linalg.norm(pn[:2])
        uu = np.linspace(0.62, 0.24, 30)
        P, T, N1, N2 = ax.at(uu)
        r = np.interp(uu, ax.u, R)
        inner = P[:, :2] + N1[:, :2] * (0.30 * r)[:, None]
        # raccordo (Bezier) fino al poro, poi all'esterno
        A = inner[-1]
        tin = inner[-1] - inner[-2]
        tin /= np.linalg.norm(tin)
        B = pp[:2]
        C1 = A + tin * 45.0
        C2 = B - n2 * 45.0
        q = np.linspace(0, 1, 30)[1:, None]
        mid = (1 - q) ** 3 * A + 3 * (1 - q) ** 2 * q * C1 + 3 * (1 - q) * q ** 2 * C2 + q ** 3 * B
        # fuori: esce lungo la normale e poi piega verso la parte anteriore della redia
        td = pt[:2] / np.linalg.norm(pt[:2])
        ang0 = math.atan2(n2[1], n2[0])
        dang = math.atan2(n2[0] * td[1] - n2[1] * td[0], n2[0] * td[0] + n2[1] * td[1]) * 0.75
        ss = np.linspace(0, 1500.0, 200)[1:]
        aa = ang0 + dang * smooth_arr(np.clip((ss - 180.0) / 450.0, 0, 1))
        ds = ss[1] - ss[0] if len(ss) > 1 else 1.0
        out = B + np.cumsum(np.column_stack([np.cos(aa), np.sin(aa)]) * ds, axis=0)
        Pth = np.vstack([inner, mid, out])
        Pth = resample(Pth, 900)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pth, axis=0), axis=1))])
        sp = float(d[np.argmin(np.linalg.norm(Pth - B, axis=1))])
        return Pth, d, sp

    def exit_pose(self, t):
        """Posa della cercaria che esce: (X giunzione, angolo, coda nel riferimento del corpo, squeeze, e)."""
        Pth, d, sp = self.exit_path(t)
        Lb = CB_L * self.SC
        Lt = CT_L * self.SC
        e = smooth((t - self.TE[0]) / (self.TE[1] - self.TE[0]))
        e = float(np.clip(e - 0.05 * math.sin(2 * math.pi * 4 * e) * (1 - e), 0, 1))
        s_tip = lerp(sp - 30.0, sp + Lb + Lt + 25.0, e)
        f = lambda sg: np.column_stack([np.interp(sg, d, Pth[:, 0]), np.interp(sg, d, Pth[:, 1])])
        tip = f(np.array([s_tip]))[0]
        X = f(np.array([s_tip - Lb]))[0]
        v = tip - X
        a = math.atan2(v[1], v[0])
        # coda: segue il percorso dietro la giunzione
        sg = s_tip - Lb - np.linspace(0, Lt, 48)
        W = f(sg)
        c, s_ = math.cos(a), math.sin(a)
        dx, dy = W[:, 0] - X[0], W[:, 1] - X[1]
        tm = np.column_stack([-(c * dx + s_ * dy), s_ * dx - c * dy])
        # strizzato mentre il corpo passa dal poro
        mid = s_tip - 0.5 * Lb
        squeeze = 0.85 * math.exp(-((mid - sp) / (0.45 * Lb)) ** 2)
        return X, a, tm, squeeze, e

    def cam(self, t):
        return Cam(cx=60.0 + 10 * t, cy=-330.0 - 6 * t, s=self.S, zf=0.6 * math.sin(0.9 * t), kdof=0.12)

    def draw(self, cv, t):
        h, a = self.head(t)
        self.rd.render(cv, t, h, a)
        if t < self.TE[1]:
            X, ang, tm, sq, e = self.exit_pose(t)
            pose = CercPose(X, ang, tail_mid=tm, z=0.0, sc=self.SC, squeeze=sq)
            render_cercaria(cv, pose, self.cst, t)
        else:
            dt, Xs, As, Ms = self.swim
            i = min(int((t - self.TE[1]) / dt), len(Xs) - 1)
            pose = CercPose(Xs[i], As[i], tail_mid=Ms[i] * np.array([self.SC, self.SC]), z=0.0, sc=self.SC)
            render_cercaria(cv, pose, self.cst, t)
        self.parts.render(cv, t)

    def hud(self, t):
        return dict(kicker='6 · redia', title='Redia',
                    text=['Ha una faringe e un intestino; dentro si formano le cercarie,',
                          'che escono dal poro di nascita dietro il collare'],
                    alpha_title=fade_in_out(t, self.dur, 0.8, 0.8, 0.4, self.dur - 0.3),
                    speed='tempo compresso', speed2='estratta dalla lumaca', place='_Galba truncatula_ · DIC',
                    scale=self.S)
