"""Larve a sacco (sporocisti e redia): parete che avvolge il contenuto, masse germinali, embrioni e cercarie in
sviluppo.

La parete è una catena di coni arrotondati lungo un asse, unita con raccordo morbido a sfere attorno al
contenuto: dove una redia o una massa germinale preme, la parete si gonfia, come nelle larve vere piene di
progenie. Le masse germinali sono gruppi di cellule poliedriche accostate (morule).
"""
import math

import numpy as np

from .. import core, sdf


def sac_mesh(axis_pts, axis_r, contents=(), h=1.5, wall=4.0, k_body=10.0, k_bulge=14.0, extra=None,
             smooth=10, shell=None):
    """contents: lista di (centro, raggio) che spingono la parete; extra(grid): aggiunte (collare, processi).
    shell: spessore della parete; se dato, la mesh è un guscio chiuso (superficie esterna e interna) e la
    cavità resta vuota (liquido trasparente)."""
    P = np.asarray(axis_pts, dtype=np.float64)
    R = np.asarray(axis_r, dtype=np.float64)
    pad = float(R.max()) + 2 * k_body + 6
    lo = P.min(0) - pad
    hi = P.max(0) + pad
    for c, r in contents:
        c = np.asarray(c, dtype=np.float64)
        lo = np.minimum(lo, c - r - wall - k_bulge - 4)
        hi = np.maximum(hi, c + r + wall + k_bulge + 4)
    g = sdf.Grid(lo, hi, h)
    sdf.path(P, R, g, k=k_body)
    for c, r in contents:
        sdf.add(g, sdf.sphere(np.asarray(c, dtype=np.float64), r + wall), k=k_bulge)
    if extra is not None:
        extra(g)
    if shell is not None:
        g.d[...] = np.maximum(g.d, -g.d - shell)
    v, f = g.mesh()
    v = sdf.taubin(v, f, iters=smooth)
    return v, f


def morula(center, radii, n, rng, h=0.7, gap=0.9, R=None):
    """Massa germinale: n cellule poliedriche accostate in un ellissoide."""
    semi = np.asarray(radii, dtype=np.float64)
    P = rng.normal(size=(n, 3)) * semi * 0.4
    P = core.relax_in_ellipsoid(P, semi, iters=60)

    def inside(X, Y, Z):
        k0 = np.sqrt((X / semi[0]) ** 2 + (Y / semi[1]) ** 2 + (Z / semi[2]) ** 2)
        return (k0 - 1.0) * semi.min()
    v, f, lab = sdf.voronoi_cells(P, inside, -semi - 1.5, semi + 1.5, h, gap=gap, smooth=6)
    return core.xform(v, R, center), f


def curled_path(start, direction, normal, length, curl, n=40, twist=0.0):
    """Percorso che parte da start nella direzione data e si arrotola (curl = angolo totale, radianti) nel piano
    di direction e normal; twist lo fa uscire dal piano."""
    d = np.asarray(direction, dtype=np.float64)
    d /= np.linalg.norm(d)
    nn = np.asarray(normal, dtype=np.float64)
    nn = nn - (nn @ d) * d
    nn /= np.linalg.norm(nn)
    b = np.cross(d, nn)
    s = np.linspace(0, 1, n)
    th = curl * s
    ds = length / (n - 1)
    P = [np.asarray(start, dtype=np.float64)]
    for i in range(1, n):
        a = th[i - 1]
        step = math.cos(a) * d + math.sin(a) * nn + twist * math.sin(math.pi * s[i]) * b * 0.3
        step /= np.linalg.norm(step)
        P.append(P[-1] + ds * step)
    return np.asarray(P)


def developing_cercaria(center, axis, side, body_len, maturity, rng, curl=2.6):
    """Cercaria in sviluppo dentro una redia: corpo ellissoidale e coda ripiegata lungo il corpo.
    maturity 0–1: la coda cresce da un abbozzo a ~1,6 volte il corpo. Restituisce (corpo, coda) come (V, F)."""
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    sd = np.asarray(side, dtype=np.float64)
    sd = sd - (sd @ ax) * ax
    sd /= np.linalg.norm(sd)
    up = np.cross(ax, sd)
    Rm = np.stack([sd, ax, up], 1)                     # locale: X = lato, Y = asse anteriore, Z = dorso
    bl = body_len
    body = core.uv_ellipsoid((0, 0, 0), (0.36 * bl, 0.5 * bl, 0.2 * bl), nu=18, nv=26)
    bV = core.xform(body[0], Rm, center)
    tl = bl * (0.15 + 1.45 * maturity)
    start = np.asarray(center) - ax * 0.46 * bl
    P = curled_path(start, -ax, sd * (1 if rng.uniform() < 0.5 else -1), tl, curl * maturity + 0.3,
                    n=36, twist=rng.uniform(-1, 1))
    s = np.linspace(0, 1, len(P))
    r = bl * (0.09 * (1 - 0.7 * s) + 0.01) * (0.6 + 0.4 * maturity)
    tail = core.tube(P, r, nv=10)
    return (bV, body[1]), tail
