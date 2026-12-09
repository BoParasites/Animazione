"""Redia di Fasciola hepatica in 3D (unità normalizzate: lunghezza 150, asse z, bocca verso +z).

Anatomia (manuali di parassitologia; misure stimate): corpo cilindrico con faringe muscolare all'apice,
collare poco dietro, poro di nascita laterale appena dietro il collare, intestino a sacco con contenuto
scuro (tessuto della lumaca digerito), due appendici posteriori (processi ambulacrali), cavità del corpo
con masse germinali e cercarie in sviluppo. Lunghezza della redia matura stimata ~1,25 mm.
"""
import math

import numpy as np

from . import campi as C
from .vr import make_spine

H = 0.5
LO = np.array([-25.0, -25.0, -78.0])
HI = np.array([25.0, 25.0, 78.0])
Z_COLLAR = 51.0
Z_PORE = 46.0
PORE_DIR = np.array([1.0, 0.0, 0.0])


def profile(z, r0, collar=1.0):
    """Raggio lungo l'asse: apice arrotondato, collare, corpo, coda conica arrotondata."""
    z = np.asarray(z, float)
    head = np.sqrt(np.clip(1 - ((z - 60) / 15.5) ** 2, 0, 1)) * (r0 * 0.78)
    body = r0 * np.ones_like(z)
    tail = r0 * np.sqrt(np.clip(1 - ((z + 30) / 45.5) ** 2, 0, 1)) ** 0.8
    r = np.where(z > 60, head, np.where(z < -30, tail, body))
    r = np.where((z > 40) & (z <= 60), r0 * (0.92 + 0.08 * np.cos((z - 40) / 20 * math.pi / 2)), r)
    r = r + collar * 2.6 * np.exp(-((z - Z_COLLAR) / 2.4) ** 2)
    return r


class Redia:
    def __init__(self, seed=11):
        self.rng = np.random.default_rng(seed)
        self.young = self.build(0.0)
        self.mature = self.build(1.0)

    def build(self, m):
        """m = maturità (0 giovane appena uscita dalla sporocisti, 1 matura con cercarie)."""
        rng = np.random.default_rng(int(17 + 100 * m))
        B = C.Builder(LO, HI, H)
        x, y, z = B.x, B.y, B.z
        r0 = 11.5 + 3.5 * m
        zs = np.linspace(-75.5, 75.5, 500)
        rr = profile(zs, r0, collar=0.6 + 0.4 * m)
        # leggere gobbe dove spingono le cercarie (redia matura)
        if m > 0:
            rr = rr * (1 + 0.05 * m * np.sin(zs / 9.0) * (zs < 40) * (zs > -60))
        d = C.body_of_revolution(B, zs, rr, rr * 0.96, noise=0.35, seed=3)
        # appendici posteriori (processi ambulacrali): due coni laterali
        for sx_ in (-1, 1):
            zc = -36.0
            a = np.array([sx_ * (r0 * 0.75), 0.0, zc + 3])
            b = np.array([sx_ * (r0 + 5.5), 0.0, zc - 5])
            sl, dt = C.tube(B, np.linspace(a, b, 8), np.linspace(4.0, 1.6, 8), k=0.0)
            if dt is not None:
                d[sl] = C.smin(d[sl], dt, 2.0)
        # poro di nascita: una piccola fossetta (si apre con una sfera di scavo quando serve)
        pore = np.array([profile(np.array([Z_PORE]), r0)[0], 0.0, Z_PORE])
        dp = C.sphere(x, y, z, pore + np.array([1.2, 0, 0]), 2.4)
        d = C.smax(d, -dp, 1.0)
        d = C.renorm(d.astype(np.float32), H)
        B.ch[C.SDF] = d
        inside = d < 0
        wall = 1.6
        dw = -(d + wall)
        C.merge_dim(B, dw.astype(np.float32), 0.45)
        # faringe muscolare
        zph = 63.5
        rph = 5.2 + 1.6 * m
        dph = C.ellipsoid(x, y, z, (0, 0, zph), (rph, rph, rph * 1.15))
        lumen = C.ellipsoid(x, y, z, (0, 0, zph + 1.0), (1.2, 0.8, rph * 1.3))
        C.merge_dim(B, C.renorm(dph.astype(np.float32), H), 0.9)
        C.merge_dim(B, C.renorm(lumen.astype(np.float32), H), 0.5)
        mph = (dph < 0) & (lumen > 0)
        B.ch[C.FILL][mph] = 0.9
        B.ch[C.SCAT][mph] = 0.15
        B.ch[C.TINT][mph] = 0.8
        # fibre radiali della faringe: gusci concentrici deboli
        for k in (0.45, 0.72):
            dk = C.ellipsoid(x, y, z, (0, 0, zph), (rph * k, rph * k, rph * 1.15 * k))
            C.merge_dim(B, C.renorm(dk.astype(np.float32), H), 0.25, region=mph)
        # intestino a sacco: contenuto scuro e granuloso
        zg0, zg1 = zph - rph - 0.5, 38.0 - 33.0 * m
        gz = np.linspace(zg1, zg0, 30)
        gr = (3.2 + 2.6 * m) * np.sqrt(np.clip(np.sin((gz - zg1) / (zg0 - zg1) * math.pi * 0.95 + 0.08), 0, 1))
        gr = np.maximum(gr, 1.2)
        wob = 0.8 * np.sin(gz / 5.0)
        sl, dg = C.tube(B, np.stack([wob, 0.6 + 0 * gz, gz], 1), gr, k=1.5)
        full = np.full(B.shape, 1e3, np.float32)
        full[sl] = dg
        C.merge_dim(B, full, 0.6)
        ing = full < 0
        B.ch[C.DARK][ing] = 0.55 + 0.45 * m
        B.ch[C.AMB][ing] = 1.2
        B.ch[C.SCAT][ing] = 0.6
        B.ch[C.TINT][ing] = 1.0
        # collare: anello muscolare sotto la superficie
        dcol = np.sqrt((np.sqrt(x * x + y * y) - (r0 - 0.8)) ** 2 + (z - Z_COLLAR) ** 2) - 1.6
        C.merge_dim(B, dcol.astype(np.float32), 0.6)
        # cavità del corpo: masse germinali e (redia matura) cercarie in sviluppo
        specs = []
        nb = 3 + int(4 * m)
        for i in range(nb):
            zc = rng.uniform(-60, 20)
            rb = rng.uniform(3.5, 6.5) * (0.8 + 0.4 * m)
            ph = rng.uniform(0, 2 * math.pi)
            rho = max(0.0, r0 - wall - rb - 1.5) * rng.uniform(0.2, 1.0)
            specs.append(((rho * math.cos(ph), rho * math.sin(ph), zc), rb))
        if m > 0:
            # embrioni di cercaria: corpo ovale con abbozzo di coda (zone lontane dal poro)
            self._cercaria_embryos(B, rng, r0, m)
            specs = [s for s in specs if s[0][2] < -20 or s[0][2] > 30]
        C.balls(B, specs, rng, cell_r=(1.3, 2.0), kim=0.5, scat=0.3, fill=0.5, kball=0.6)
        # parete e cavità
        wallm = inside & (dw > 0)
        B.ch[C.SCAT][wallm] = np.maximum(B.ch[C.SCAT][wallm], 0.22)
        B.ch[C.FILL][wallm] = np.maximum(B.ch[C.FILL][wallm], 0.35)
        cav = inside & (dw <= 0)
        B.ch[C.FILL][cav] = np.maximum(B.ch[C.FILL][cav], 0.08)
        B.ch[C.TINT] = np.where(inside, np.maximum(B.ch[C.TINT], 0.55), 0)
        B.ch[C.SCAT] *= inside
        B.ch[C.FILL] *= inside
        self.r0 = r0
        self.pore = pore
        return B.grid()

    def _cercaria_embryos(self, B, rng, r0, m):
        x, y, z = B.x, B.y, B.z
        for zc, ph, ln in ((-8.0, 2.2, 1.0), (-42.0, -1.0, 0.8), (20.0, 3.6, 0.65)):
            ax = np.array([0.25 * math.cos(ph), 0.25 * math.sin(ph), 1.0])
            ax /= np.linalg.norm(ax)
            c = np.array([0.35 * r0 * math.cos(ph), 0.35 * r0 * math.sin(ph), zc])
            bl, bw = 9.0 * ln, 5.0 * ln
            # corpo: ellissoide orientato lungo ax
            Rm = _frame(ax)
            sl = B.box(c - bl - 2, c + bl + 2)
            xx, yy, zz = B.coords(sl)
            q = np.stack(np.broadcast_arrays(xx - c[0], yy - c[1], zz - c[2]), -1) @ Rm
            db = C.ellipsoid(q[..., 0], q[..., 1], q[..., 2], (0, 0, 0), (bw, bw * 0.55, bl))
            full = np.full(B.shape, 1e3, np.float32)
            full[sl] = db
            C.merge_dim(B, full, 0.75)
            ins = full < 0
            B.ch[C.SCAT][ins] = 0.45
            B.ch[C.FILL][ins] = 0.6
            B.ch[C.AMB][ins] = 0.35
            B.ch[C.DARK][ins] = 0.08
            # ventose abbozzate
            for zz0, rs in ((bl * 0.62, bw * 0.38), (-bl * 0.05, bw * 0.42)):
                p = c + ax * zz0
                ds = C.sphere(x, y, z, p, rs).astype(np.float32)
                C.merge_dim(B, ds, 0.55, region=np.abs(ds) < 3)
            # coda ripiegata accanto al corpo
            t0 = c - ax * bl * 0.9
            side = Rm[:, 0]
            pts = [t0 + side * (bw * 0.7) * math.sin(k / 6 * math.pi) - ax * (k * 3.2 * ln) for k in range(9)]
            sl, dt = C.tube(B, np.array(pts), np.linspace(2.6, 1.0, 9) * ln, k=0.5)
            if dt is not None:
                full = np.full(B.shape, 1e3, np.float32)
                full[sl] = dt
                C.merge_dim(B, full, 0.6)
                ins = full < 0
                B.ch[C.SCAT][ins] = 0.3
                B.ch[C.FILL][ins] = 0.45


def _frame(ax):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    t = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(ax, t)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    return np.stack([u, v, ax], 1)


def spine(t, crawl=1.0, n=90, bend=0.0, bend_ph=0.0):
    """Spina con onde di contrazione peristaltica che vanno dalla coda alla testa."""
    zr = np.linspace(LO[2] - 2, HI[2] + 2, n)
    w = np.sin(0.075 * zr - 2.4 * t)
    sx = 1 + 0.10 * crawl * w
    # dove il corpo si stringe si allunga un poco (volume circa costante)
    stretch = 1 + 0.06 * crawl * (-w)
    zz = np.concatenate([[0], np.cumsum(np.diff(zr) * 0.5 * (stretch[1:] + stretch[:-1]))])
    zz = zz - zz[np.argmin(np.abs(zr))]
    u = (zr - zr[0]) / (zr[-1] - zr[0])
    P = np.stack([bend * np.sin(math.pi * u + bend_ph) * np.sin(math.pi * u), 0 * zr, zz], 1)
    return make_spine(P, zr, sx=sx, sy=sx)


REDIA_MAT = dict(kmem=0.95, cmem=(1.0, 0.95, 0.86), f0=0.05, pang=1.5, wb=0.42, wbi=0.45, kim=0.55,
                 cim=(1.0, 0.95, 0.88), ksc=0.8, csc=(1.0, 0.93, 0.82), gs=1.4, gr=0.30, kfill=0.10,
                 cfill=(0.95, 0.9, 0.82), ln=22, a0=0.12, aamb=(0.25, 0.6, 1.3), adark=(4.0, 4.6, 5.2),
                 kref=1.6, cref=(1.0, 0.95, 0.85), kspec=1.0, pspec=70, kspec2=0.12, pspec2=8, ktint=0.6,
                 ctint=(1.0, 0.82, 0.58), stepin=0.5)
