"""Sporocisti di Fasciola hepatica, nelle coordinate di riposo del miracidio (stessa griglia, per la
trasformazione). Dopo la perdita delle placche il corpo diventa un sacco a parete sottile; le macchie
oculari restano a lungo; le cellule germinali si dividono in masse germinali che diventano redie
(Manuali di parassitologia; misura della sporocisti matura stimata ~330 µm: qui la griglia resta la
stessa e cambia la scala reale, da ~135 a ~330 µm).
"""
import math

import numpy as np

from . import campi as C
from . import miracidio as M

STAGES = (dict(rmax=17.5, z0=-60.0, z1=60.0, eye=1.0, kind='young'),
          dict(rmax=22.5, z0=-66.0, z1=64.0, eye=0.6, kind='mid'),
          dict(rmax=27.0, z0=-69.0, z1=65.0, eye=0.25, kind='mature'))

# redia che uscirà (oggetto a sé): posizione e direzione nella sporocisti matura
EXIT_C = np.array([5.0, 1.0, 8.0])
EXIT_DIR = np.array([0.62, 0.0, 0.78])
EXIT_SCALE = 0.48       # unità della redia -> unità della sporocisti


def sac_profile(z, st):
    z0, z1, rm = st['z0'], st['z1'], st['rmax']
    u = (np.asarray(z, float) - z0) / (z1 - z0)         # 0 coda, 1 testa
    e = np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))
    q = np.abs(2 * u - 1) ** 6
    r = e ** 0.62 * (1 - q) + e * q                     # estremità arrotondate (ellittiche)
    r = r * (0.82 + 0.18 * u)                            # parte anteriore un poco più larga
    return rm * r


def build(mir, k, seed=21):
    st = STAGES[k]
    rng = np.random.default_rng(seed + k)
    B = C.Builder(mir.lo, mir.hi, M.H)
    x, y, z = B.x, B.y, B.z
    zs = C.zspace(st['z0'] - 0.3, st['z1'] + 0.3, 900)
    rr = np.maximum(sac_profile(zs, st), 0.2)
    d = C.body_of_revolution(B, zs, rr, rr * 0.95, noise=0.35 + 0.35 * k, seed=7 + k, nscale=10.0)
    B.ch[C.SDF] = d
    inside = d < 0
    wall = 1.4 + 0.3 * k
    C.merge_dim(B, -(d + wall), 0.5)
    wallm = inside & (d > -wall)
    # macchie oculari (restano a lungo, poi si frammentano)
    if st['eye'] > 0:
        ze = float(M.z_of(0.262)) * (st['z1'] / 60.0)
        for sx_ in (-1, 1):
            c = np.array([sx_ * 2.4, min(9.2, st['rmax'] * 0.5), ze])
            sl = B.box(c - 7, c + 7)
            xx, yy, zz = B.coords(sl)
            de = C.ellipsoid(xx, yy, zz, c, (2.6, 2.1, 4.6)) + (1 - st['eye']) * 1.6 * (C.vnoise(xx, yy, zz, 1.3, 3 + sx_) - 0.3)
            pig = C.inside(de, 0.4) * st['eye'] ** 0.5
            np.maximum(B.ch[C.DARK][sl], pig * 3.0, out=B.ch[C.DARK][sl])
    # contenuto
    cav = inside & (d < -wall - 0.5)
    if st['kind'] == 'young':
        cen = mir.germ.copy()
        cen[:, 0:2] *= 0.8
        cen[:, 2] = np.clip(cen[:, 2] * 1.02, st['z0'] + 8, st['z1'] - 8)
        C.add_cells(B, cav, cen, mir.germ_r * 1.05, nuclei=mir.germ_r * 0.45, kim=0.75, scat=0.25, fill=0.55,
                    gap=0.5, k=1.5, refr=0.7, rng=rng)
        # le celle di Voronoi riempirebbero tutta la cavità: tengo solo le cellule vere
    else:
        specs = []
        nb = 8 if st['kind'] == 'mid' else 5
        for i in range(400):
            if len(specs) >= nb:
                break
            zc = rng.uniform(st['z0'] + 14, st['z1'] - 12)
            rb = rng.uniform(5.0, 8.5) if st['kind'] == 'mid' else rng.uniform(4.5, 7.0)
            lim = sac_profile(zc, st) - wall - rb - 1.5
            if lim <= 0:
                continue
            ph = rng.uniform(0, 2 * math.pi)
            rho = lim * math.sqrt(rng.uniform(0, 1))
            c = np.array([rho * math.cos(ph), rho * math.sin(ph), zc])
            if st['kind'] == 'mature' and np.linalg.norm(c - EXIT_C) < 30:
                continue
            if all(np.linalg.norm(c - np.array(s[0])) > rb + s[1] + 1.0 for s in specs):
                specs.append((c, rb))
        C.balls(B, specs, rng, cell_r=(1.6, 2.4), kim=0.55, scat=0.3, fill=0.55, kball=0.75)
        if st['kind'] == 'mature':
            _redia_embryos(B, rng, st)
        # cellule germinali lungo la parete
        P, idx = C.mask_points(B, inside & (np.abs(d + wall + 1.5) < 0.5))
        sel = rng.choice(len(P), size=60, replace=False)
        C.splat(B, C.REFR, P[sel], 1.0, 0.5)
        C.splat(B, C.FILL, P[sel], 1.6, 0.6, mode='max')
    B.ch[C.SCAT][wallm] = 0.3
    B.ch[C.FILL][wallm] = np.maximum(B.ch[C.FILL][wallm], 0.4)
    B.ch[C.FILL][cav] = np.maximum(B.ch[C.FILL][cav], 0.08)
    B.ch[C.TINT][inside] = 0.5
    for ch in (C.SCAT, C.FILL, C.TINT, C.DARK, C.REFR):
        B.ch[ch] *= inside
    return B.grid()


def _redia_embryos(B, rng, st):
    """Redie in sviluppo: corpi allungati con faringe e intestino abbozzati."""
    x, y, z = B.x, B.y, B.z
    for c, ax, ln in (((-9.0, -4.0, -30.0), (0.2, 0.15, 1.0), 26.0), ((8.0, 6.0, -38.0), (-0.3, 0.1, 1.0), 20.0),
                      ((-10.0, 5.0, 30.0), (0.25, -0.2, 1.0), 22.0), ((12.0, -6.0, -8.0), (-0.1, 0.4, 1.0), 16.0)):
        c = np.array(c)
        ax = np.array(ax) / np.linalg.norm(ax)
        a, b = c - ax * ln / 2, c + ax * ln / 2
        rad = ln * 0.2
        db = C.capsule(x, y, z, a, b, rad).astype(np.float32)
        C.merge_dim(B, db, 0.8)
        ins = db < 0
        B.ch[C.SCAT][ins] = 0.4
        B.ch[C.FILL][ins] = 0.6
        dph = C.sphere(x, y, z, b - ax * rad * 0.7, rad * 0.5).astype(np.float32)
        C.merge_dim(B, dph, 0.7, region=ins | (np.abs(dph) < 1))
        B.ch[C.FILL][dph < 0] = 0.9
        dg = C.capsule(x, y, z, b - ax * rad * 1.3, c - ax * ln * 0.05, rad * 0.35).astype(np.float32)
        C.merge_dim(B, dg, 0.5, region=ins)
        B.ch[C.DARK][(dg < 0) & ins] = 0.25
        B.ch[C.AMB][(dg < 0) & ins] = 0.6


SPOR_MAT = dict(kmem=0.95, cmem=(1.0, 0.96, 0.9), f0=0.05, pang=1.5, wb=0.42, wbi=0.45, kim=0.55,
                cim=(1.0, 0.96, 0.9), ksc=0.7, csc=(1.0, 0.95, 0.86), gs=1.8, gr=0.40, kfill=0.09,
                cfill=(0.95, 0.92, 0.86), ln=26, a0=0.10, adark=(9.0, 10.0, 11.5), aamb=(0.3, 0.7, 1.5),
                kref=2.0, cref=(1.0, 0.96, 0.85), kspec=1.1, pspec=80, kspec2=0.12, pspec2=8, ktint=0.45,
                ctint=(1.0, 0.9, 0.74), stepin=0.55)
