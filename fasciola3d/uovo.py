"""Uovo di Fasciola hepatica.

Guscio ellissoidale opercolato, giallo-bruno (pigmenti biliari), 140 x 78 x 74 µm (CDC DPDx:
130-150 x 60-90 µm). Emesso non embrionato: una cellula germinale vicino all'opercolo e una
trentina di cellule vitelline granulose (numero stimato). Nello sviluppo (13-15 giorni a 26 °C,
Hussein et al. 2010) l'embrione si divide, cresce e consuma le cellule vitelline; alla fine
il miracidio occupa quasi tutto l'uovo e due vacuoli riempiono lo spazio tra embrione e guscio
(Schmidt 1998). Spessore del guscio e misure dell'opercolo sono stime.
"""
import math

import numpy as np

from . import campi as C
from .vr import Grid

EGG_R = np.array([39.0, 37.0, 70.0])
SHELL = 1.3
Z_OP = 62.5           # piano del bordo dell'opercolo (lato +z)
H_EGG = 0.6


def egg_radii_at(z):
    """L'estremità opercolare è appena più stretta."""
    t = np.clip(z / EGG_R[2], -1, 1)
    return 1.0 - 0.05 * np.clip(t, 0, 1) ** 2


def egg_sdf(B):
    x, y, z = B.x, B.y, B.z
    s = egg_radii_at(z)
    d = C.ellipsoid(x / s, y / s, z, (0, 0, 0), EGG_R) * s
    return C.renorm(d, B.h)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class EggContent:
    """Contenuto dell'uovo in funzione dello sviluppo tau (0 appena emesso, 1 miracidio formato)."""

    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        inner = EGG_R - SHELL - 1.5
        self.germ = np.array([2.0, -3.0, 44.0])
        vit = []
        for _ in range(40000):
            if len(vit) >= 30:
                break
            p = rng.uniform(-1, 1, 3) * inner * 0.86
            if ((p / inner) ** 2).sum() > 0.74:
                continue
            if np.linalg.norm(p - self.germ) < 17:
                continue
            if all(np.linalg.norm(p - q) > 12.2 for q in vit):
                vit.append(p)
        self.vit = np.array(vit)
        self.vit_r = rng.uniform(8.5, 10.5, len(self.vit))
        # ordine in cui vengono consumate: prima quelle vicine all'embrione
        dist = np.linalg.norm(self.vit - self.germ, axis=1)
        order = np.argsort(dist + rng.uniform(0, 25, len(dist)))
        self.vit_tau = np.empty(len(self.vit))
        self.vit_tau[order] = np.linspace(0.30, 0.97, len(self.vit))
        # alcune restano come residuo all'estremità abopercolare
        self.vit_keep = self.vit[:, 2] < -38
        # punti dell'embrione (sequenza fissa nella sfera unitaria, in ordine di comparsa)
        e = []
        for _ in range(200000):
            if len(e) >= 260:
                break
            p = rng.uniform(-1, 1, 3)
            if (p ** 2).sum() < 0.92 and all(np.linalg.norm(p - q) > 0.085 for q in e):
                e.append(p)
        self.emb = np.array(e)
        self.rng = rng

    def embryo(self, tau):
        """Centro, semiassi e numero di cellule dell'embrione."""
        g = smooth((tau - 0.05) / 0.80)
        c = self.germ * (1 - g) + np.array([0.0, 0.0, 2.0]) * g
        a = np.array([9.0, 9.0, 9.5]) * (1 - g) + np.array([19.0, 19.0, 58.0]) * g
        n = int(round(np.clip(2 ** (tau / 0.07), 1, len(self.emb))))
        return c, a, n

    def build(self, tau, embryo_fade=1.0, vacuoles=0.0, open_cap=False, h=H_EGG):
        B = C.Builder(-EGG_R - 1.5, EGG_R + 1.5, h)
        d = egg_sdf(B)
        z = B.z
        if open_cap:
            d = np.maximum(d, -(Z_OP - z) + 0 * d)          # tolgo la calotta oltre il piano
        B.ch[C.SDF] = d
        dsh = -(d + SHELL)                                  # superficie interna del guscio
        shellm = ((d < 0.2) & (d > -SHELL - 0.2)).astype(np.float32)
        B.ch[C.AMB] = C.blur(shellm, 0.5)
        B.ch[C.TINT] = 1.0
        # solco dell'opercolo: un sottile anello nel guscio
        seam = np.sqrt((z - Z_OP) ** 2 + (d + SHELL / 2) ** 2) - 0.45
        dim = C.closest(dsh, seam.astype(np.float32))
        kim = np.where(np.abs(seam) < np.abs(dsh), 0.55, 1.0).astype(np.float32)
        cav = d < -SHELL - 0.4
        # cellule: vitelline + embrione
        ce, ae, ne = self.embryo(tau)
        cen, rad, nuc, typ, amp = [], [], [], [], []
        for i, (p, r) in enumerate(zip(self.vit, self.vit_r)):
            k = 1 - smooth((tau - self.vit_tau[i] + 0.10) / 0.10)
            if self.vit_keep[i]:
                k = max(k, 0.55)
            if k <= 0.02:
                continue
            q = p.copy()
            # spinte via dall'embrione che cresce
            rel = (q - ce) / ae
            m = np.linalg.norm(rel)
            if m < 1.25:
                q = ce + rel / max(m, 1e-6) * 1.25 * ae
                q = np.clip(q, -(EGG_R - SHELL - 6), EGG_R - SHELL - 6)
            cen.append(q)
            rad.append(r * (0.45 + 0.55 * k))
            nuc.append(1.8 * k)
            typ.append(0)
            amp.append(k)
        emb_pts = ce + self.emb[:ne] * ae
        if tau < 0.06:
            emb_pts = self.germ[None, :]
        er = 0.62 * float(np.cbrt(np.prod(ae) / max(ne, 1)))
        for p in emb_pts:
            cen.append(p)
            rad.append(er if ne > 1 else 8.8)
            nuc.append(max(0.9, 0.42 * er) if ne > 1 else 3.6)
            typ.append(1)
            amp.append(embryo_fade)
        cen = np.array(cen)
        dc, lab = C.cells(B, cav, cen, np.array(rad), gap=0.55, k=2.4, nuclei=np.array(nuc))
        typ = np.array(typ)
        amp = np.array(amp)
        inside_cell = (lab >= 0) & (dc < 0)
        t_ = np.where(lab >= 0, typ[np.maximum(lab, 0)], -1)
        a_ = np.where(lab >= 0, amp[np.maximum(lab, 0)], 0.0)
        # spazio libero (fluido) fuori dalle cellule: niente membrane lì
        dim = C.closest(dim, np.where(cav, dc, 1e3).astype(np.float32))
        kim = np.where(np.abs(dc) <= np.abs(dsh), np.where(t_ == 1, 0.75 * a_, 0.9 * np.maximum(a_, 0.3)), kim)
        # vacuoli di schiusa (Schmidt 1998): due grandi spazi chiari tra embrione e guscio
        if vacuoles > 0:
            for cz, rz in ((49.0, 16.0), (-50.0, 15.0)):
                dv = C.ellipsoid(B.x, B.y, z, (0, 0, cz), (30.0 * vacuoles + 1, 28.0 * vacuoles + 1, rz * vacuoles + 1))
                sel = (np.abs(dv) < np.abs(dim)) & cav
                dim = np.where(sel, dv, dim)
                kim = np.where(sel, 0.5 * vacuoles, kim)
        B.ch[C.DIM] = dim.astype(np.float32)
        B.ch[C.KIM] = kim.astype(np.float32)
        scat = np.where(inside_cell & (t_ == 0), 0.85 * a_, 0.0) + np.where(inside_cell & (t_ == 1), 0.22 * a_, 0.0)
        B.ch[C.SCAT] = scat.astype(np.float32)
        B.ch[C.FILL] = (np.where(inside_cell, 0.35 + 0.4 * (t_ == 1), 0.08) * cav).astype(np.float32)
        B.ch[C.AMB] += (np.where(inside_cell & (t_ == 0), 0.06 * a_, 0.0)).astype(np.float32)
        return B.grid()

    def cap(self, h=H_EGG):
        """La calotta dell'opercolo come oggetto a sé (per aprirla)."""
        lo = np.array([-EGG_R[0] * 0.6, -EGG_R[1] * 0.6, Z_OP - 3.0])
        hi = np.array([EGG_R[0] * 0.6, EGG_R[1] * 0.6, EGG_R[2] + 1.5])
        B = C.Builder(lo, hi, h)
        d = egg_sdf(B)
        z = B.z
        d = np.maximum(d, (Z_OP - z) + 0 * d)
        B.ch[C.SDF] = d
        dsh = -(d + SHELL)
        B.ch[C.DIM] = dsh.astype(np.float32)
        B.ch[C.KIM] = 1.0
        B.ch[C.AMB] = C.blur(((d < 0.2) & (d > -SHELL - 0.2)).astype(np.float32), 0.5)
        B.ch[C.TINT] = 1.0
        return B.grid()


EGG_MAT = dict(kmem=1.0, cmem=(1.0, 0.84, 0.52), f0=0.05, pang=1.5, wb=0.42, wbi=0.45,
               kim=0.30, cim=(1.0, 0.92, 0.74), ksc=0.50, csc=(1.0, 0.88, 0.64), gs=2.1, gr=0.48,
               kfill=0.05, cfill=(0.95, 0.88, 0.72), ln=40, aamb=(0.5, 1.5, 3.8), a0=0.7,
               a0rgb=(0.8, 1.0, 1.3), kspec=2.2, pspec=90, kspec2=0.25, pspec2=10, stepin=0.6,
               ktint=0.0)
