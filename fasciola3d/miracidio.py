"""Miracidio di Fasciola hepatica in 3D.

Misure e anatomia come nel primo video (vedi fasciola/miracidio.py): ~135 µm, conico-allungato con
papilla apicale senza ciglia; 21 placche epidermiche ciliate in 5 ordini (6, 6, 3, 4, 2: la
ripartizione non è verificata); macchie oculari a X, dorsali, nel terzo anteriore; ghiandola apicale
e ghiandole laterali; massa cerebrale; cellule germinali nella metà posteriore; due paia di cellule a
fiamma. Stimati: spessore delle placche (1,6 µm), lunghezza delle ciglia (9 µm), numero e misura delle
cellule germinali.

Coordinate di riposo: asse z, parte anteriore verso +z, s = 0 all'apice e s = 1 all'estremità posteriore.
Le placche sono oggetti a sé (stessa spina del corpo) per poterle perdere nella trasformazione in sporocisti.
"""
import math

import numpy as np

from . import campi as C
from .vr import Obj, make_spine, rotation

L = 135.0
R = 20.0
H = 0.5
TIER_S = [0.052, 0.23, 0.45, 0.62, 0.80, 1.0]
TIER_N = [6, 6, 3, 4, 2]
TH = 1.6
GAP = 0.45
CILT = 9.0


def profile(s):
    """Raggio relativo lungo l'asse: papilla apicale, spalla anteriore larga, coda che si assottiglia."""
    s = np.asarray(s, float)
    pap = 0.30 * np.sqrt(np.clip(1 - ((0.045 - s) / 0.045) ** 2, 0, 1))
    k = np.clip((s - 0.045) / 0.17, 0, 1)
    shoulder = 0.30 + 0.70 * np.sqrt(np.clip(1 - (1 - k) ** 2, 0, 1)) ** 0.8
    u = np.clip((s - 0.215) / 0.785, 0, 1)
    tail = (1 - 0.66 * u ** 1.25) * np.sqrt(np.clip(1 - ((s - 0.90) / 0.10) ** 2, 0, 1) * (s > 0.90) + (s <= 0.90))
    body = np.where(s < 0.215, shoulder, tail)
    return np.where(s < 0.045, pap, np.maximum(body, pap))


def z_of(s):
    return L / 2 - np.asarray(s, float) * L


def s_of(z):
    return (L / 2 - np.asarray(z, float)) / L


def body_sdf(B, scale=1.0):
    s = np.linspace(0, 1, 600)
    zs = z_of(s)[::-1]
    r = (R * profile(s) * scale)[::-1]
    r = np.maximum(r, 0.05)
    d = C.revolution(B.x, B.y, B.z, zs, r, r)
    return C.renorm(d.astype(np.float32), B.h)


def plate_field(B, s0, s1, phc, half, tier, d=None):
    """Campo di una placca: distanza con segno della lamina, maschera delle ciglia, distanza dal corpo."""
    zt, zb = float(z_of(s0)), float(z_of(s1))
    x, y, z = B.x, B.y, B.z
    if d is None:
        d = body_sdf(B)
    rho = np.sqrt(x * x + y * y) + 1e-6
    ph = np.arctan2(y, x)
    dphi = np.abs((ph - phc + math.pi) % (2 * math.pi) - math.pi)
    dsec_phi = (dphi - half) * np.maximum(rho, 2.0) + GAP
    top = zt - (GAP if tier > 0 else 0.0)
    bot = zb + (GAP if s1 < 0.999 else -3.0)
    dz = np.maximum(bot - z, z - top)
    dsec = np.maximum(dsec_phi, dz)
    slab = np.maximum(d, -d - TH)
    dp = C.smax(slab, dsec, 0.7).astype(np.float32)
    cil = (C.inside(dsec, 0.6) * ((d > -0.6) & (d < CILT + 1.5))).astype(np.float32)
    return dp, cil, d


def plate_layout():
    out = []
    for k in range(5):
        n = TIER_N[k]
        off = (0.5 * (k % 2)) * 2 * math.pi / n + 0.35
        for j in range(n):
            out.append((TIER_S[k], TIER_S[k + 1], off + 2 * math.pi * (j + 0.5) / n, math.pi / n, k))
    return out


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Miracidium:
    def __init__(self, seed=5):
        self.rng = np.random.default_rng(seed)
        self.lo = np.array([-R - CILT - 2, -R - CILT - 2, -L / 2 - CILT - 2])
        self.hi = np.array([R + CILT + 2, R + CILT + 2, L / 2 + 3])
        self.body, self.full = self._body()
        self.plates = self._plates()

    # ------------------------------------------------------------------ corpo (sotto le placche)
    def _body(self):
        rng = self.rng
        B = C.Builder(self.lo, self.hi, H)
        x, y, z = B.x, B.y, B.z
        d = body_sdf(B)
        s = s_of(z)
        wpl = smoothstep(0.040, 0.060, s)
        din = d + TH * wpl
        B.ch[C.SDF] = din
        # ghiandola apicale a fiasco, sull'asse
        ss = np.linspace(0.035, 0.31, 40)
        ga = 1.2 + 3.6 * np.sin(np.clip((ss - 0.035) / 0.275, 0, 1) * math.pi * 0.62) ** 1.5
        sl, dg = C.tube(B, np.stack([0 * ss, 0.8 + 0 * ss, z_of(ss)], 1), ga, k=1.0)
        C.put_closest(B, C.DIM, sl, dg, 0.85, C.KIM)
        ins = dg < 0
        B.ch[C.SCAT][sl][ins] = 0.95
        B.ch[C.FILL][sl][ins] = 0.55
        B.ch[C.TINT][sl][ins] = 0.6
        # ghiandole laterali
        for sx_ in (-1, 1):
            ss = np.linspace(0.04, 0.24, 24)
            ga = 0.8 + 2.0 * np.sin(np.clip((ss - 0.04) / 0.2, 0, 1) * math.pi * 0.7) ** 1.3
            px = sx_ * (2.0 + 5.5 * np.clip((ss - 0.04) / 0.12, 0, 1))
            sl, dg = C.tube(B, np.stack([px, -1.5 + 0 * ss, z_of(ss)], 1), ga, k=0.8)
            C.put_closest(B, C.DIM, sl, dg, 0.7, C.KIM)
            ins = dg < 0
            B.ch[C.SCAT][sl][ins] = 0.7
            B.ch[C.FILL][sl][ins] = 0.4
        # massa cerebrale: un anello spesso attorno al collo della ghiandola
        zb = float(z_of(0.285))
        dbr = C.ellipsoid(x, y, z, (0, -0.5, zb), (12.5, 11.0, 6.5))
        dbr = C.smax(dbr, -(C.ellipsoid(x, y, z, (0, 0.8, zb), (4.0, 4.0, 12.0))), 1.0)
        dbr = C.renorm(dbr.astype(np.float32), H)
        C.put_closest(B, C.DIM, (slice(None),) * 3, dbr, 0.55, C.KIM)
        inb = dbr < 0
        B.ch[C.FILL][inb] = 0.85
        B.ch[C.SCAT][inb] = 0.06
        # macchie oculari a X, dorsali, sopra il cervello
        ze = float(z_of(0.262))
        for sx_ in (-1, 1):
            c = np.array([sx_ * 2.4, 9.2, ze])
            Rm = rotation((0, 1, 0), sx_ * 0.6)
            lo, hi = c - 6, c + 6
            sl = B.box(lo, hi)
            xx, yy, zz = B.coords(sl)
            q = np.stack(np.broadcast_arrays(xx - c[0], yy - c[1], zz - c[2]), -1) @ Rm
            de = C.ellipsoid(q[..., 0], q[..., 1], q[..., 2], (0, 0, 0), (2.9, 2.3, 5.2))
            cup = C.ellipsoid(q[..., 0], q[..., 1], q[..., 2], (sx_ * 2.0, -1.1, 0), (1.8, 1.6, 3.8))
            de = C.smax(de, -cup, 0.4)
            pig = C.inside(de, 0.4)
            np.maximum(B.ch[C.DARK][sl], pig * 3.0, out=B.ch[C.DARK][sl])
            B.ch[C.SCAT][sl] *= (1 - pig)
            B.ch[C.FILL][sl] *= (1 - pig)
            C.put_closest(B, C.DIM, sl, de.astype(np.float32), 0.6, C.KIM)
            C.splat(B, C.REFR, [c + Rm @ np.array([sx_ * 1.7, -1.0, 0.0])], 1.0, 0.9)
        # cellule germinali nella metà posteriore
        cen, rad = [], []
        for _ in range(30000):
            if len(cen) >= 22:
                break
            sc = rng.uniform(0.44, 0.92)
            rr = R * float(profile(sc))
            r0 = rng.uniform(3.6, 5.0)
            lim = rr - TH - r0 - 1.5
            if lim <= 0:
                continue
            ph = rng.uniform(0, 2 * math.pi)
            rho = lim * math.sqrt(rng.uniform(0, 1))
            p = np.array([rho * math.cos(ph), rho * math.sin(ph), float(z_of(sc))])
            if all(np.linalg.norm(p - q) > r0 + rq + 0.8 for q, rq in zip(cen, rad)):
                cen.append(p)
                rad.append(r0)
        self.germ = np.array(cen)
        self.germ_r = np.array(rad)
        for p, r0 in zip(cen, rad):
            sl = B.box(p - r0 - 2, p + r0 + 2)
            xx, yy, zz = B.coords(sl)
            dc = C.sphere(xx, yy, zz, p, r0).astype(np.float32)
            nuc = C.sphere(xx, yy, zz, p + rng.normal(0, 0.6, 3), 0.45 * r0).astype(np.float32)
            C.put_closest(B, C.DIM, sl, dc, 0.75, C.KIM)
            C.put_closest(B, C.DIM, sl, nuc, 0.5, C.KIM)
            ins = dc < 0
            B.ch[C.SCAT][sl][ins] = 0.22
            B.ch[C.FILL][sl][ins] = 0.5
            C.splat(B, C.REFR, [p + rng.normal(0, 0.5, 3)], 0.55, 0.7)
        # cellule a fiamma (due paia): ciuffi rifrangenti vicino alla parete
        self.flames = []
        for sc in (0.37, 0.63):
            for sx_ in (-1, 1):
                rr = R * float(profile(sc)) - TH - 3.0
                p = np.array([sx_ * rr * 0.92, -rr * 0.35, float(z_of(sc))])
                self.flames.append(p)
                C.splat(B, C.REFR, [p + np.array([0, 0, k]) for k in (-1.2, 0, 1.2)], 0.7, 0.35)
        # parenchima
        inside = din < 0
        B.ch[C.SCAT] = np.where(inside & (B.ch[C.SCAT] == 0), 0.10, B.ch[C.SCAT])
        B.ch[C.FILL] = np.where(inside, np.maximum(B.ch[C.FILL], 0.22), 0)
        B.ch[C.SCAT] *= inside
        body = B.grid()
        # versione completa: placche e ciglia nella stessa griglia (un solo oggetto, molto più veloce)
        dpl = np.full(B.shape, 1e3, np.float32)
        cil = np.zeros(B.shape, np.float32)
        for a in plate_layout():
            dp, cm, _ = plate_field(B, *a, d=d)
            np.minimum(dpl, dp, out=dpl)
            np.maximum(cil, cm, out=cil)
        full = B.ch.copy()
        full[C.SDF] = np.minimum(din, dpl)
        sel = (np.abs(din) < np.abs(full[C.DIM])) & (wpl > 0.5)
        full[C.DIM] = np.where(sel, din, full[C.DIM])
        full[C.KIM] = np.where(sel, 0.2, full[C.KIM])
        full[C.CIL] = C.blur(cil, 1.5)
        inpl = (dpl < 0) & (din >= 0)
        full[C.SCAT] = np.where(inpl, 0.3, full[C.SCAT])
        full[C.FILL] = np.where(inpl, 0.35, full[C.FILL])
        B.ch = full
        return body, B.grid()

    # ------------------------------------------------------------------ placche ciliate
    def _plates(self):
        return [self._plate(*a) for a in plate_layout()]

    def _plate(self, s0, s1, phc, half, tier):
        zt, zb = float(z_of(s0)), float(z_of(s1))
        ss = np.linspace(s0, s1, 30)
        rr = R * profile(ss)
        phs = np.linspace(phc - half, phc + half, 24)
        P = np.array([[r * math.cos(p), r * math.sin(p)] for r in np.concatenate([rr - TH - 1, rr + CILT + 2])
                      for p in phs])
        lo = np.array([P[:, 0].min(), P[:, 1].min(), zb - CILT - 1])
        hi = np.array([P[:, 0].max(), P[:, 1].max(), zt + 1.5])
        B = C.Builder(lo, hi, H, pad=3)
        dp, cil, d = plate_field(B, s0, s1, phc, half, tier)
        B.ch[C.SDF] = dp
        B.ch[C.CIL] = C.blur(cil, 1.5)
        ins = dp < 0
        B.ch[C.SCAT] = np.where(ins, 0.35, 0).astype(np.float32)
        B.ch[C.FILL] = np.where(ins, 0.4, 0).astype(np.float32)
        g = B.grid()
        sc = 0.5 * (s0 + s1)
        r0 = R * float(profile(sc))
        c = np.array([r0 * math.cos(phc), r0 * math.sin(phc), float(z_of(sc))])
        nrm = np.array([math.cos(phc), math.sin(phc), 0.25])
        return dict(grid=g, center=c, normal=nrm / np.linalg.norm(nrm), tier=tier, phc=phc,
                    s0=s0, s1=s1, half=half)

    # ------------------------------------------------------------------ oggetti per un fotogramma
    def objects(self, spine, Rw, Tw, S, cilw=0.0, plates=None, kbody=1.0, kplate=1.0, body_grid2=None, wa=0.0,
                wb=0.0, fade=1.0, cil=1.0):
        """plates=None: placche attaccate (una sola griglia). Altrimenti una voce per placca:
        intensità (0 = sparita) oppure (intensità, dR, dT), spostamento rigido nello spazio locale."""
        if plates is None:
            m = dict(MIR_FULL, fade=fade, cilw=cilw, kcil=MIR_FULL['kcil'] * cil)
            return [Obj(self.full, m, spine=spine, R=Rw, T=Tw, S=S)]
        objs = []
        mb = dict(MIR_BODY, kmem=MIR_BODY['kmem'] * kbody, fade=fade)
        objs.append(Obj(self.body, mb, grid2=body_grid2, wa=wa, wb=wb, spine=spine, R=Rw, T=Tw, S=S))
        for i, p in enumerate(self.plates):
            st = plates[i]
            if isinstance(st, tuple):
                amp, dR, dT = st
            else:
                amp, dR, dT = st, None, None
            if amp <= 0.003:
                continue
            m = dict(MIR_PLATE, fade=fade * amp * kplate, cilw=cilw, kcil=MIR_PLATE['kcil'] * cil)
            if dR is None:
                objs.append(Obj(p['grid'], m, spine=spine, R=Rw, T=Tw, S=S))
            else:
                c = p['center']
                Rp = Rw @ dR
                Tp = Rw @ (S * (c - dR @ c + dT)) + Tw
                objs.append(Obj(p['grid'], m, spine=spine, R=Rp, T=Tp, S=S))
        return objs


def straight(z0=-L / 2 - 14, z1=L / 2 + 14, n=72, bend=0.0, ph=0.0, shift=0.0, squeeze=None):
    """Spina del miracidio: dritta, con una lieve flessione e (per la schiusa) uno strozzamento."""
    zr = np.linspace(z0, z1, n)
    u = (zr - z0) / (z1 - z0)
    P = np.stack([bend * np.sin(math.pi * u + ph) * u, 0 * zr, zr + shift], 1)
    sx = np.ones(n)
    if squeeze is not None:
        zc, amt, wid = squeeze
        sx = 1 - amt * np.exp(-((zr + shift - zc) / wid) ** 2)
    return make_spine(P, zr, sx=sx, sy=sx)


MIR_BODY = dict(kmem=0.9, cmem=(1.0, 0.97, 0.91), f0=0.04, pang=1.6, wb=0.40, wbi=0.42, kim=0.55,
                cim=(1.0, 0.97, 0.92), ksc=0.9, csc=(1.0, 0.96, 0.88), gs=2.0, gr=0.42, kfill=0.08,
                cfill=(0.95, 0.93, 0.88), ln=30, a0=0.15, a0rgb=(1.0, 1.0, 1.0), adark=(9.0, 10.0, 11.5),
                kref=2.2, cref=(1.0, 0.96, 0.85), kspec=1.2, pspec=80, kspec2=0.15, pspec2=8,
                ktint=0.4, ctint=(1.0, 0.93, 0.8), stepin=0.5)
MIR_PLATE = dict(kmem=0.75, cmem=(1.0, 0.97, 0.92), f0=0.06, pang=1.4, wb=0.38, ksc=0.5, csc=(1.0, 0.96, 0.9),
                 gs=1.8, gr=0.38, kfill=0.08, cfill=(0.95, 0.93, 0.9), ln=30, a0=0.05, kspec=1.5, pspec=90,
                 kspec2=0.2, pspec2=8, kcil=2.2, ccil=(0.85, 0.92, 1.0), cilk=0.55, cilt=CILT, stepin=0.5)
MIR_FULL = dict(MIR_BODY, kcil=2.2, ccil=(0.85, 0.92, 1.0), cilk=0.55, cilt=CILT)
