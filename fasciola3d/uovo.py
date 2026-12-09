"""Uovo di Fasciola hepatica.

Guscio ellissoidale opercolato, giallo-bruno, 140 x 78 x 74 µm (CDC DPDx: 130-150 x 60-90 µm). Emesso non
embrionato: una cellula germinale vicino all'opercolo e una trentina di cellule vitelline granulose (numero
stimato). Nello sviluppo (13-15 giorni a 26 °C, Hussein et al. 2010) l'embrione si divide, cresce e consuma
le cellule vitelline; alla fine il miracidio occupa quasi tutto l'uovo e due vacuoli (Schmidt 1998) si
formano tra embrione e guscio. Spessore del guscio e misure dell'opercolo sono stime.

L'opercolo è un oggetto a sé (si apre su una cerniera); il resto dell'uovo ha già il foro, nascosto dalla
calotta finché è chiusa. Il piano del taglio non deve brillare: lo spegne il canale SURF.
"""
import math

import numpy as np

from . import campi as C
from .vr import Obj, rotation

EGG_R = np.array([39.0, 37.0, 70.0])
SHELL = 1.3
Z_OP = 61.5           # piano del bordo dell'opercolo (lato +z)
H_EGG = 0.6


def egg_shape(z):
    """L'estremità opercolare è appena più stretta."""
    t = np.clip(z / EGG_R[2], -1, 1)
    return 1.0 - 0.05 * np.clip(t, 0, 1) ** 2


def egg_sdf(B):
    s = egg_shape(B.z)
    d = C.ellipsoid(B.x / s, B.y / s, B.z, (0, 0, 0), EGG_R) * s
    return C.renorm(d.astype(np.float32), B.h)


def open_radius():
    s = float(egg_shape(Z_OP))
    k = math.sqrt(max(0.0, 1 - (Z_OP / EGG_R[2]) ** 2))
    return k * EGG_R[0] * s, k * EGG_R[1] * s


HINGE = np.array([-open_radius()[0] - 0.4, 0.0, Z_OP])    # cerniera sul bordo, lato -x


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class EggContent:
    """Contenuto dell'uovo in funzione dello sviluppo tau (0 appena emesso, 1 miracidio formato)."""

    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        inner = EGG_R - SHELL - 1.0
        self.germ = np.array([2.0, -3.0, 46.0])
        vit = []
        for _ in range(60000):
            if len(vit) >= 34:
                break
            p = rng.uniform(-1, 1, 3) * inner * 0.9
            if ((p / inner) ** 2).sum() > 0.80:
                continue
            if np.linalg.norm(p - self.germ) < 15:
                continue
            if all(np.linalg.norm(p - q) > 12.0 for q in vit):
                vit.append(p)
        self.vit = np.array(vit)
        self.vit_r = rng.uniform(12.0, 14.5, len(self.vit))
        dist = np.linalg.norm(self.vit - self.germ, axis=1)
        order = np.argsort(dist + rng.uniform(0, 25, len(dist)))
        self.vit_tau = np.empty(len(self.vit))
        self.vit_tau[order] = np.linspace(0.25, 0.95, len(self.vit))
        # quelle all'estremità abopercolare restano come residuo
        self.vit_keep = self.vit[:, 2] < -44
        e = []
        for _ in range(300000):
            if len(e) >= 220:
                break
            p = rng.uniform(-1, 1, 3)
            if (p ** 2).sum() < 0.90 and all(np.linalg.norm(p - q) > 0.09 for q in e):
                e.append(p)
        self.emb = np.array(e)

    def embryo(self, tau):
        """Centro, semiassi e numero di cellule dell'embrione."""
        g = smooth((tau - 0.04) / 0.76)
        c = self.germ * (1 - g) + np.array([0.0, 0.0, 4.0]) * g
        a = np.array([8.5, 8.5, 9.0]) * (1 - g) + np.array([18.0, 18.0, 56.0]) * g
        n = int(round(np.clip(2 ** (tau / 0.075), 1, len(self.emb))))
        return c, a, n

    def build(self, tau, embryo_fade=1.0, vacuoles=0.0, h=H_EGG):
        B = C.Builder(-EGG_R - 1.5, EGG_R + 1.5, h)
        d0 = egg_sdf(B)
        z = B.z
        cut = (z - Z_OP).astype(np.float32) + 0 * d0
        d = np.maximum(d0, cut)
        B.ch[C.SDF] = d
        # il piano del taglio dentro la cavità non è una superficie vera
        B.ch[C.SURF] = np.where((d0 < -SHELL - 0.3) & (np.abs(cut) < 3.0), -1.0, 0.0).astype(np.float32)
        dsh = -(d0 + SHELL)
        shellm = ((d0 < 0.2) & (d0 > -SHELL - 0.2)).astype(np.float32)
        B.ch[C.AMB] = C.blur(shellm, 0.5)
        dim = dsh.copy()
        kim = np.ones(B.shape, np.float32)
        cav = d0 < -SHELL - 0.3
        ce, ae, ne = self.embryo(tau)
        cen, rad, nuc, typ, amp = [], [], [], [], []
        for i, (p, r) in enumerate(zip(self.vit, self.vit_r)):
            k = 1 - smooth((tau - self.vit_tau[i] + 0.10) / 0.10)
            if self.vit_keep[i]:
                k = max(k, 0.6)
            if k <= 0.02:
                continue
            q = p.copy()
            rel = (q - ce) / ae
            m = np.linalg.norm(rel)
            if m < 1.3:
                q = ce + rel / max(m, 1e-6) * 1.3 * ae
                lim = EGG_R - SHELL - 7
                q = q / max(1.0, np.linalg.norm(q / lim))
            cen.append(q)
            rad.append(r * (0.55 + 0.45 * k))
            nuc.append(2.2 * k)
            typ.append(0)
            amp.append(k)
        if embryo_fade > 0:
            emb_pts = ce + self.emb[:ne] * ae if ne > 1 else self.germ[None, :]
            er = 0.66 * float(np.cbrt(np.prod(ae) / max(ne, 1))) if ne > 1 else 8.6
            for p in emb_pts:
                cen.append(p)
                rad.append(er)
                nuc.append(max(0.9, 0.42 * er) if ne > 1 else 3.8)
                typ.append(1)
                amp.append(embryo_fade)
        cen = np.array(cen)
        typ = np.array(typ)
        amp = np.array(amp)
        dc, lab = C.cells(B, cav, cen, np.array(rad), gap=0.55, k=2.6, nuclei=np.array(nuc))
        inside_cell = (lab >= 0) & (dc < 0)
        t_ = np.where(lab >= 0, typ[np.maximum(lab, 0)], -1)
        a_ = np.where(lab >= 0, amp[np.maximum(lab, 0)], 0.0)
        sel = np.abs(dc) < np.abs(dim)
        dim = np.where(sel, dc, dim)
        kim = np.where(sel, np.where(t_ == 1, 0.8 * a_, 0.45 * a_), kim)
        # vacuoli di schiusa (Schmidt 1998)
        if vacuoles > 0:
            for cz, rz in ((50.0, 9.0), (-50.0, 12.0)):
                dv = C.ellipsoid(B.x, B.y, z, (0, 0, cz), (26.0 * vacuoles + 1, 24.0 * vacuoles + 1, rz * vacuoles + 1))
                sel = (np.abs(dv) < np.abs(dim)) & cav
                dim = np.where(sel, dv, dim)
                kim = np.where(sel, 0.35 * vacuoles, kim)
        B.ch[C.DIM] = dim.astype(np.float32)
        B.ch[C.KIM] = kim.astype(np.float32)
        scat = np.where(inside_cell & (t_ == 0), 1.0 * a_, 0.0) + np.where(inside_cell & (t_ == 1), 0.25 * a_, 0.0)
        B.ch[C.SCAT] = scat.astype(np.float32)
        B.ch[C.FILL] = (np.where(inside_cell, 0.3 + 0.35 * (t_ == 1) * a_ + 0.25 * (t_ == 0) * a_, 0.06) * cav).astype(np.float32)
        B.ch[C.AMB] += np.where(inside_cell & (t_ == 0), 0.05 * a_, 0.0).astype(np.float32)
        return B.grid()

    @staticmethod
    def cap(h=H_EGG):
        """La calotta dell'opercolo: guscio sottile, oggetto a sé."""
        ro = open_radius()
        lo = np.array([-ro[0] - 3, -ro[1] - 3, Z_OP - 2.5])
        hi = np.array([ro[0] + 3, ro[1] + 3, EGG_R[2] + 1.5])
        B = C.Builder(lo, hi, h)
        d0 = egg_sdf(B)
        z = B.z
        sh = np.maximum(d0, -d0 - SHELL)
        d = np.maximum(sh, (Z_OP - z) + 0 * d0)
        B.ch[C.SDF] = d.astype(np.float32)
        B.ch[C.AMB] = C.blur(((d0 < 0.2) & (d0 > -SHELL - 0.2)).astype(np.float32), 0.5)
        return B.grid()


def cap_pose(open_ang, Rw, Tw, S):
    """Posa della calotta aperta di open_ang radianti attorno alla cerniera (asse y locale)."""
    Rl = rotation((0, 1, 0), -open_ang)
    R = Rw @ Rl
    T = Rw @ (S * (HINGE - Rl @ HINGE)) + Tw
    return R, T


EGG_MAT = dict(kmem=1.0, cmem=(1.0, 0.84, 0.52), f0=0.05, pang=1.5, wb=0.42, wbi=0.45,
               kim=0.30, cim=(1.0, 0.92, 0.74), ksc=0.55, csc=(1.0, 0.88, 0.64), gs=2.1, gr=0.48,
               kfill=0.05, cfill=(0.95, 0.88, 0.72), ln=40, aamb=(0.5, 1.5, 3.8), a0=0.7,
               a0rgb=(0.8, 1.0, 1.3), kspec=2.2, pspec=90, kspec2=0.12, pspec2=10, stepin=0.6)
CAP_MAT = dict(EGG_MAT, a0=0.0)
