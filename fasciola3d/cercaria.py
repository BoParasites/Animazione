"""Cercaria (coda e nuoto) e cisti della metacercaria, nelle unità normalizzate di platelminta
(corpo della cercaria lungo 150 unità = 280 µm, quindi 1 unità = 1,87 µm).

Coda semplice, ~560 µm (stima) = 300 unità, attaccata all'estremità posteriore del corpo (z = -75).
Cisti: ~0,25 mm (fonti divulgative), strato esterno granuloso (secreto delle cellule cistogene) e strati
interni sottili; tappo ventrale da cui uscirà la giovane fasciola (Dixon 1965). Spessori stimati.
"""
import math

import numpy as np

from . import campi as C
from .vr import make_spine

UM = 280.0 / 150.0          # µm per unità
TAIL_L = 300.0
Z0 = -75.0                  # attacco della coda
H_TAIL = 0.6
CYST_R = (66.0, 63.0, 62.0)     # esterno (unità)
CYST_IN = 54.0


def tail_radius(s):
    """s = 0 alla base, 1 alla punta."""
    s = np.asarray(s, float)
    return 9.0 * (1 - 0.72 * s ** 1.1) * np.sqrt(np.clip(1 - ((s - 0.985) / 0.015) ** 2, 0, 1) * (s > 0.985) + (s <= 0.985))


def tail_grid(seed=4):
    rng = np.random.default_rng(seed)
    lo = np.array([-11.0, -11.0, Z0 - TAIL_L - 2])
    hi = np.array([11.0, 11.0, Z0 + 4.0])
    B = C.Builder(lo, hi, H_TAIL)
    x, y, z = B.x, B.y, B.z
    zs = np.linspace(Z0 - TAIL_L, Z0 + 3.0, 700)
    s = np.clip((Z0 - zs) / TAIL_L, 0, 1)
    r = tail_radius(s)
    r = np.where(zs > Z0 - 1.5, r * np.sqrt(np.clip(1 - ((zs - (Z0 - 1.5)) / 4.5) ** 2, 0, 1)), r)
    d = C.body_of_revolution(B, zs, np.maximum(r, 0.2), np.maximum(r * 0.92, 0.2))
    B.ch[C.SDF] = d
    inside = d < 0
    C.merge_dim(B, -(d + 1.0), 0.35)
    # anelli muscolari sotto la superficie
    ring = np.abs(((z - Z0) % 4.2) - 2.1) - 0.35
    sub = inside & (d > -2.6)
    C.merge_dim(B, ring.astype(np.float32), 0.20, region=sub)
    # canale escretore centrale
    sl, dc = C.tube(B, np.array([[0, 0, Z0 + 1], [0, 0, Z0 - TAIL_L * 0.95]]), 0.9)
    full = np.full(B.shape, 1e3, np.float32)
    full[sl] = dc
    C.merge_dim(B, full, 0.45)
    # nuclei sparsi
    P, idx = C.mask_points(B, inside & (d < -1.5))
    sel = rng.choice(len(P), size=140, replace=False)
    C.splat(B, C.REFR, P[sel], 0.6, 0.4)
    B.ch[C.SCAT][inside] = 0.16
    B.ch[C.FILL][inside] = 0.3
    B.ch[C.TINT][inside] = 0.4
    return B.grid()


def swim_spine(t, freq=3.0, amp=1.0, n=150, curl=0.0, body_yaw=1.0, contract=None):
    """Spina condivisa da corpo e coda. Onda che corre dalla base alla punta della coda, ampiezza crescente.
    contract = (sx, sy, sz) scale del corpo (per la contrazione nella cisti)."""
    zr = np.linspace(Z0 - TAIL_L - 4, 80.0, n)
    s = np.clip((Z0 - zr) / TAIL_L, 0, 1)            # 0 sul corpo, 1 in punta
    k = 2 * math.pi * 0.95 / TAIL_L
    ph = 2 * math.pi * freq * t
    env = amp * (8.0 + 46.0 * s ** 1.3) * (zr < Z0 + 2)
    lat = env * np.sin(k * (Z0 - zr) - ph)
    # il corpo oscilla appena, in controfase
    lat += body_yaw * amp * 3.5 * np.sin(-ph + 0.6) * (zr >= Z0) * (zr - Z0) / 150.0
    lat += curl * 60 * s ** 2
    # coda inestensibile: dove si piega, l'avanzamento lungo z si accorcia
    dl = np.gradient(lat, zr)
    dz = np.sqrt(np.clip(1 - dl ** 2, 0.15, 1))
    Pz = np.concatenate([[0], np.cumsum(0.5 * (dz[1:] + dz[:-1]) * np.diff(zr))]) + zr[0]
    Pz -= np.interp(0.0, zr, Pz)
    sx = np.ones(n)
    sy = np.ones(n)
    if contract is not None:
        cx, cy, cz = contract
        Pz = np.where(zr > Z0, Pz * cz, Pz - Z0 * (1 - cz) * 0 + (-Z0) * (1 - cz))
        w = np.clip((zr - (Z0 - 3)) / 3, 0, 1)
        sx = 1 + (cx - 1) * w
        sy = 1 + (cy - 1) * w
        lat = lat * (1 - w) + lat * w * cz
    P = np.stack([lat, 0 * zr, Pz], 1)
    return make_spine(P, zr, sx=sx, sy=sy)


def cyst_grid(seed=9):
    """Cisti: strato esterno spesso e granuloso, strati interni sottili, tappo ventrale (verso -y)."""
    rng = np.random.default_rng(seed)
    R = np.array(CYST_R)
    B = C.Builder(-R - 3, R + 3, 0.6)
    x, y, z = B.x, B.y, B.z
    # base un poco appiattita (lato ventrale, dove era attaccata)
    d = C.ellipsoid(x, y, z, (0, 0, 0), R).astype(np.float32)
    d = C.smax(d, (-y - R[1] * 0.80).astype(np.float32) + 0 * d, 6.0)
    d = d + 0.8 * (C.fbm(x, y, z, 9.0, 5) - 0.5) * 2
    d = C.renorm(d.astype(np.float32), 0.6)
    # cavità interna
    di = C.ellipsoid(x, y, z, (0, 2.0, 0), (CYST_IN, CYST_IN * 0.88, CYST_IN * 0.95)).astype(np.float32)
    di = C.renorm(di, 0.6)
    shell = np.maximum(d, -di)
    B.ch[C.SDF] = shell
    ins = shell < 0
    # strati: esterno granuloso (da d=0 a d=-7), interni lamellari (vicino alla cavità)
    lam = np.full(B.shape, 1e3, np.float32)
    for k, off in enumerate((1.2, 2.4, 3.8)):
        lam = C.closest(lam, (di - off).astype(np.float32))
    C.merge_dim(B, lam, 0.5, region=ins)
    C.merge_dim(B, (d + 7.5).astype(np.float32), 0.35, region=ins)
    outer = ins & (d > -7.5)
    B.ch[C.SCAT][outer] = 0.9
    B.ch[C.AMB][outer] = 0.65
    B.ch[C.FILL][ins] = 0.25
    B.ch[C.FILL][outer] = 0.4
    B.ch[C.TINT][ins] = 1.0
    # tappo ventrale: zona più chiara e spessa nello strato interno, verso -y
    plug = C.ellipsoid(x, y, z, (0, -CYST_IN * 0.86, 0), (16.0, 6.0, 16.0)).astype(np.float32)
    C.merge_dim(B, plug, 0.6, region=ins)
    B.ch[C.SCAT][(plug < 0) & ins] = 0.1
    g = B.grid()
    g.plug = np.array([0.0, -CYST_IN * 0.88, 0.0])
    return g


TAIL_MAT = dict(kmem=0.95, cmem=(1.0, 0.96, 0.9), f0=0.05, pang=1.5, wb=0.45, wbi=0.45, kim=0.5,
                cim=(1.0, 0.96, 0.9), ksc=0.6, csc=(1.0, 0.95, 0.88), gs=1.6, gr=0.36, kfill=0.08,
                cfill=(0.95, 0.92, 0.86), ln=20, a0=0.08, kref=1.5, cref=(1.0, 0.95, 0.85), kspec=1.0, pspec=70,
                kspec2=0.12, pspec2=8, ktint=0.5, ctint=(1.0, 0.88, 0.7), stepin=0.6)
CYST_MAT = dict(kmem=0.9, cmem=(1.0, 0.88, 0.66), f0=0.05, pang=1.5, wb=0.5, wbi=0.45, kim=0.5,
                cim=(1.0, 0.9, 0.72), ksc=0.9, csc=(1.0, 0.86, 0.62), gs=1.8, gr=0.42, kfill=0.09,
                cfill=(0.95, 0.85, 0.66), ln=20, a0=0.25, a0rgb=(0.8, 1.0, 1.3), aamb=(0.25, 0.7, 1.6),
                kspec=1.6, pspec=80, kspec2=0.15, pspec2=8, ktint=0.6, ctint=(1.0, 0.82, 0.55), stepin=0.6)
