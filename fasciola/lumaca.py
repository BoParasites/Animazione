"""
Lumaca ospite (Galba truncatula): margine di tessuto visto al microscopio e penetrazione del miracidio.

Riferimento visivo: nel video di Bennett e Barlow il tessuto della lumaca appare bruno-violaceo su
fondo DIC blu; il miracidio si attacca con la papilla, perde le placche ciliate ed entra (×4, ×20).
Struttura dell'epitelio, pigmento e tempi di distacco delle singole placche sono ricostruiti.
"""
import math

import numpy as np

from .core import (Cam, Canvas, CW, CH, MG, W, H, ellipsoid, add_shape, granules, splat_patch, blur_patch, rotz,
                   rotx, smooth, smoother, lerp)
from .corpo import Axis, splat_groups, resample
from .miracidio import (MirStatic, render_mir, mir_profile, straight_axis, MIR_L, MIR_R, TIER_S, TIER_N, NAX)

TISSUE_ODC = (0.75, 1.25, 1.05)       # assorbe soprattutto il verde: bruno-violaceo sul fondo blu
PIGMENT_ODC = (0.55, 0.85, 1.35)      # melanina: bruno


def smin(a, b, k=4.0):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


class TissueEdge:
    """Margine di un tessuto spesso (tentacolo/piede della lumaca), statico: pre-calcolato per una camera."""

    def __init__(self, seed, x0=150.0, T0=170.0, w=90.0, dn=0.012, od=0.0105):
        self.rng = np.random.default_rng(seed)
        self.x0, self.T0, self.w, self.dn, self.od = x0, T0, w, dn, od
        self.ph = self.rng.uniform(0, 6.28, 3)

    def xe(self, y):
        y = np.asarray(y, float)
        return self.x0 + 55 * np.sin(y / 310 + self.ph[0]) + 14 * np.sin(y / 83 + self.ph[1]) + 5 * np.sin(y / 31 + self.ph[2])

    def dxe(self, y):
        e = 1e-2
        return (self.xe(y + e) - self.xe(y - e)) / (2 * e)

    def normal(self, y):
        n = np.array([1.0, -float(self.dxe(y))])
        return n / np.linalg.norm(n)

    def bake(self, cam):
        """Disegna il tessuto su una tela propria e restituisce (opd, od) già sfocati."""
        rng = np.random.default_rng(7)
        cv = Canvas(cam)
        xs = (np.arange(CW, dtype=np.float32) + 0.5 - (W / 2 + MG)) / cam.s + cam.cx
        ys = (np.arange(CH, dtype=np.float32) + 0.5 - (H / 2 + MG)) / cam.s + cam.cy
        X, Y = np.meshgrid(xs, ys)
        d = (X - self.xe(Y)) / np.sqrt(1 + self.dxe(Y) ** 2)
        # spessore: bordo arrotondato
        T = self.T0 * np.sqrt(np.clip(d / self.w, 0, 1)) * (1 + 0.04 * np.sin(Y / 47.0) * np.sin(X / 61.0))
        # chiazze di densità diversa (lobuli, ghiandole) nella massa del tessuto
        import cv2
        nz = rng.normal(0, 1, (CH // 24 + 3, CW // 24 + 3)).astype(np.float32)
        nz = cv2.resize(cv2.GaussianBlur(nz, (0, 0), 1.4), (CW, CH), interpolation=cv2.INTER_CUBIC)
        nz /= (np.abs(nz).max() + 1e-6)
        mott = 1.0 + 0.30 * nz * np.clip(d / 60.0, 0, 1)
        # muco: velo trasparente fuori dall'epitelio
        Tm = 7.0 * np.sqrt(np.clip((d + 7.0) / 7.0, 0, 1)) * (d < 2)
        opd = (T * self.dn + Tm * 0.004) * 1000.0
        od = T * self.od * mott
        cv.add_full(cam.zf, opd=opd.astype(np.float32),
                    od=(od[..., None] * np.asarray(TISSUE_ODC, np.float32)[None, None, :]).astype(np.float32))
        # --- epitelio: cellule colonnari lungo il bordo
        y0, y1 = cam.cy - (H / 2 + MG) / cam.s - 40, cam.cy + (H / 2 + MG) / cam.s + 40
        yy = np.arange(y0, y1, 6.5) + rng.uniform(-1.2, 1.2, int(np.ceil((y1 - y0) / 6.5)))
        bx, by = [], []
        nxs, nys = [], []
        for yc in yy:
            n = self.normal(yc)
            base = np.array([float(self.xe(yc)), yc])
            dd = np.linspace(0.5, 17, 14)
            tilt = rng.normal(0, 0.06)
            dirv = np.array([n[0] - tilt * n[1], n[1] + tilt * n[0]])
            pts = base[None, :] + dd[:, None] * dirv[None, :]
            bx.append(pts[:, 0])
            by.append(pts[:, 1])
            nc = base + (9.0 + rng.normal(0, 1.2)) * n + rng.uniform(1.5, 4.5) * np.array([-n[1], n[0]])
            nxs.append(nc[0])
            nys.append(nc[1])
        bx = np.concatenate(bx)
        by = np.concatenate(by)
        granules(cv, 0.0, bx, by, np.full(bx.size, 0.55), dn=-0.06)
        for k in range(len(nxs)):
            ang = math.atan2(*self.normal(nys[k])[::-1])
            e = ellipsoid(cam, np.array([nxs[k], nys[k], rng.normal(0, 1.5)]), rotz(ang), (3.6, 1.9, 2.0))
            add_shape(cv, 0.0, e, dn=0.035, od=0.012, odc=TISSUE_ODC)
        # superficie (orlo dell'epitelio) e microvilli: linea fine e brillante
        ye = np.arange(y0, y1, 0.8)
        xe = self.xe(ye)
        granules(cv, 0.0, xe + 0.6, ye, np.full(ye.size, 0.45), dn=0.10)
        # --- tessuto connettivo e muscoli sotto l'epitelio
        x_far = cam.cx + (W / 2 + MG) / cam.s + 40
        n_cells = int((y1 - y0) * (x_far - self.x0) / 900)
        cy_ = rng.uniform(y0, y1, n_cells)
        cx_ = self.xe(cy_) + 24 + rng.exponential(120, n_cells)
        cz_ = rng.normal(0, 30, n_cells)
        for k in range(n_cells):
            if cx_[k] > x_far:
                continue
            r = rng.uniform(3.5, 7.5)
            e = ellipsoid(cam, np.array([cx_[k], cy_[k], cz_[k]]), rotz(rng.uniform(0, 6.28)),
                          (r * rng.uniform(1.0, 1.8), r, r * 0.8))
            add_shape(cv, cz_[k], e, dn=0.018, od=0.006, odc=TISSUE_ODC)
            e = ellipsoid(cam, np.array([cx_[k], cy_[k], cz_[k]]), np.eye(3), (r * 0.4, r * 0.4, r * 0.4))
            add_shape(cv, cz_[k], e, dn=0.02)
        # fibre muscolari: lunghe e sottili, quasi parallele al bordo
        for k in range(int((y1 - y0) / 25)):
            yc = rng.uniform(y0, y1)
            dist = 20 + rng.exponential(90)
            n = self.normal(yc)
            base = np.array([float(self.xe(yc)), yc]) + dist * n
            tdir = np.array([-n[1], n[0]]) * (1 if rng.random() < 0.5 else -1)
            tdir = tdir + rng.normal(0, 0.15, 2)
            q = np.linspace(-1, 1, 40)[:, None] * rng.uniform(60, 160)
            pts = base[None, :] + q * tdir[None, :]
            z = rng.normal(0, 25)
            granules(cv, z, pts[:, 0], pts[:, 1], np.full(len(pts), 1.3), dn=0.035)
        # cellule pigmentate (melanina) ramificate
        for k in range(int((y1 - y0) / 55)):
            yc = rng.uniform(y0, y1)
            dist = 14 + rng.exponential(70)
            n = self.normal(yc)
            c = np.array([float(self.xe(yc)), yc]) + dist * n
            m = int(rng.integers(60, 160))
            arms = rng.integers(3, 6)
            g = []
            for a in range(arms):
                ang = rng.uniform(0, 6.28)
                L = rng.uniform(8, 22)
                q = rng.uniform(0, 1, m // arms) ** 0.7
                g.append(np.column_stack([c[0] + np.cos(ang) * L * q + rng.normal(0, 1.0, q.size),
                                          c[1] + np.sin(ang) * L * q + rng.normal(0, 1.0, q.size)]))
            g = np.vstack(g)
            z = rng.normal(0, 15)
            granules(cv, z, g[:, 0], g[:, 1], np.full(len(g), 0.6), dn=0.05, od=0.9, odc=PIGMENT_ODC)
        return cv.collapse()


class PlateDebris:
    """Placche epidermiche ciliate staccate: gusci sottili che si allontanano lentamente."""

    def __init__(self, st, seed=0):
        rng = np.random.default_rng(seed)
        self.items = []
        for k in range(5):
            for j in range(TIER_N[k]):
                phi = st.tier_off[k] + 2 * math.pi * (j + 0.5) / TIER_N[k]
                self.items.append(dict(k=k, j=j, phi=phi, sm=0.5 * (TIER_S[k] + TIER_S[k + 1]),
                                       vout=rng.uniform(14, 30), vback=rng.uniform(-6, 10),
                                       rot=rng.normal(0, 0.35, 3), bph=rng.uniform(0, 6.28),
                                       br=rng.normal(0, 1, (3, 3)) * 0.0 + rng.normal(0, 1.0, 3)[None, :],
                                       hb=rng.uniform(-0.8, 0.8, (16, 2))))

    def render(self, cv, t_real, det, pose_at, spin_at):
        """det[k]: istante reale di distacco dell'ordine k (o None). pose_at(tr) -> (Axis, R)."""
        cam = cv.cam
        for it in self.items:
            td = det[it['k']]
            if td is None or t_real < td:
                continue
            dt = t_real - td
            ax, R = pose_at(td)
            spin = spin_at(td)
            P, T, N1, N2 = ax.at(np.array([it['sm']]))
            P, T, N1, N2 = P[0], T[0], N1[0], N2[0]
            r = float(np.interp(it['sm'], ax.u, R))
            a = it['phi'] + spin
            nrm = math.cos(a) * N1 + math.sin(a) * N2
            circ = np.cross(T, nrm)
            c0 = P + r * nrm
            # deriva: verso l'esterno e all'indietro, rallentata dalla viscosità; moto browniano lento
            tau = 3.0
            disp = (1 - math.exp(-dt / tau)) * tau
            c = c0 + nrm * it['vout'] * disp - T * it['vback'] * disp
            c = c + 2.5 * np.array([math.sin(0.5 * dt + it['bph']), math.cos(0.37 * dt + it['bph']), 0.3 * math.sin(0.23 * dt)])
            ang = it['rot'] * min(dt, 30.0) * 0.25
            Rr = rotz(ang[2]) @ rotx(ang[0])
            Rp = Rr @ np.column_stack([T, circ, nrm])
            Lk = (TIER_S[it['k'] + 1] - TIER_S[it['k']]) * MIR_L
            wk = 2 * math.pi * r / TIER_N[it['k']]
            e = ellipsoid(cam, c, Rp, (Lk * 0.5, wk * 0.5, 1.6))
            add_shape(cv, c[2], e, dn=0.06, od=0.004, odc=(0.6, 0.8, 1.1))
            # ciglia sulla faccia esterna: battono ancora per qualche secondo
            act = math.exp(-dt / 4.0)
            hb = it['hb']
            base = c[None, :] + (hb[:, 0:1] * Lk * 0.5) * Rp[:, 0][None, :] + (hb[:, 1:2] * wk * 0.5) * Rp[:, 1][None, :] \
                + 1.1 * Rp[:, 2][None, :]
            beat = 0.9 * act * np.sin(2 * math.pi * 14 * (td + dt) + hb[:, 0] * 3 + it['bph'])
            q = np.linspace(0.1, 1.0, 7)
            pts = []
            for qq in q:
                dvec = np.cos(beat)[:, None] * Rp[:, 2][None, :] + np.sin(beat)[:, None] * Rp[:, 0][None, :]
                pts.append(base + 8.0 * qq * dvec)
            pts = np.vstack(pts)
            px, py = cam.px(pts[:, 0], pts[:, 1])
            p = blur_patch(splat_patch(px, py, 0.75 * 6.0 / len(q) * 260.0 * cam.s), max(0.5, 0.18 * cam.s))
            if p is not None:
                cv.add(c[2], p[0], p[1], opd=p[2])
