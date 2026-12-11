"""Redia madre matura, con cercarie in sviluppo.

Dati: le redie della prima generazione (R1b) arrivano a ~3,0 mm al giorno 49 a 20 °C, le figlie (R2a) a ~1,0 mm;
lume della faringe ~49 µm nelle R1b, parete di ~23 µm (Augot et al. 1999); nelle R1b la distanza fra punta
anteriore e collare è 0,14 della lunghezza e 0,80 del diametro del collare (Dar et al. 2003); superficie con
microvilli o brevi lamelle (Køie et al. 1977). Dai manuali: intestino a sacco con contenuto scuro (tessuto della
lumaca digerito), poro di nascita appena dietro il collare, due processi posteriori (procrusculi), cavità del
corpo con masse germinali, embrioni e cercarie a vari stadi.

Stime mie: lunghezza 2,6 mm (verso la R1b) e larghezza circa 0,43 mm, scelte perché le cercarie mature, che
sono copie della cercaria libera alla scala 0,75–0,9, stiano dentro con agio: corpo largo circa metà della redia
(la cercaria che esce non cresce, nel film nuota alla stessa scala); forma e posizione dei procrusculi, lunghezza
dell'intestino, numero e disposizione del contenuto (4 cercarie quasi mature con la coda poco piegata, 2 giovani,
3 embrioni, 8 masse germinali).
"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .. import core, gn, mat, sdf
from . import cercaria as CE
from .sacco import developing_cercaria, morula, sac_mesh

APERTURA = 0.06   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

K = 1.3                        # la forma è disegnata su 2 mm e ingrandita a 2,6 mm; il contenuto non si ingrandisce
L = 2000.0 * K
S_COLLAR = 0.86                # 0 = punta posteriore, 1 = anteriore: collare a 0,14 L dalla punta
S_PORE = 0.835
S_PROC = 0.2

_R = PchipInterpolator([0.0, 0.03, 0.08, 0.2, 0.4, 0.6, 0.76, 0.83, 0.86, 0.9, 0.95, 0.98, 1.0],
                       [K * r for r in (15.0, 85.0, 125.0, 155.0, 165.0, 166.0, 162.0, 155.0, 150.0, 140.0, 115.0,
                                        80.0, 25.0)])


def axis_point(s):
    s = np.asarray(s, dtype=np.float64)
    x = K * (30.0 * np.sin(math.pi * s * 1.3 + 0.4) - 30.0 * math.sin(0.4))
    y = -L / 2 + L * s
    z = K * 10.0 * np.sin(2 * math.pi * s)
    return np.stack([x, y, z], -1)


def radius(s):
    return _R(np.clip(s, 0, 1))


def squeeze_inside(P, margin):
    """Riporta dentro la parete i punti di un percorso che sporgerebbero."""
    P = np.asarray(P, dtype=np.float64).copy()
    s = np.clip((P[:, 1] + L / 2) / L, 0.03, 0.97)
    a = axis_point(s)
    d = P - a
    d[:, 1] = 0
    rho = np.linalg.norm(d, axis=1) + 1e-9
    lim = radius(s) - margin
    k = np.where(rho > lim, lim / rho, 1.0)
    P[:, 0] = a[:, 0] + d[:, 0] * k
    P[:, 2] = a[:, 2] + d[:, 2] * k
    return P


# contenuto (coordinate della redia, µm)
MATURE = [  # centro, asse anteriore, scala, ricciolo della coda, fase
    # le code (3,5 volte il corpo) stanno distese lungo l'asse della redia, appena ondulate
    ((-55.0, 430.0, 10.0), (-0.1, 1.0, 0.0), 0.9, 0.25, 0.4),
    ((65.0, 170.0, -25.0), (0.06, 1.0, 0.08), 0.85, -0.3, 2.1),
    ((-45.0, -640.0, 30.0), (0.05, -1.0, -0.06), 0.8, 0.3, 4.0),
    ((70.0, -300.0, -60.0), (-0.05, -1.0, 0.1), 0.75, -0.25, 5.3),
]
YOUNG = [((95.0, 380.0, 60.0), (0.1, 1.0, 0.2), (1.0, 0.0, 0.0), 110.0, 0.35),
         ((-70.0, -720.0, -40.0), (0.2, -1.0, 0.1), (0.0, 0.0, 1.0), 140.0, 0.5)]
EMBRYOS = [((-90.0, -150.0, -60.0), (25.0, 45.0, 25.0)), ((100.0, -300.0, 50.0), (28.0, 50.0, 26.0)),
           ((0.0, 620.0, -95.0), (24.0, 40.0, 22.0))]
BALLS = [((0.0, -880.0, 0.0), 32.0), ((-70.0, -790.0, 55.0), 22.0), ((85.0, -830.0, -30.0), 26.0),
         ((-95.0, -620.0, -70.0), 18.0), ((110.0, -470.0, 70.0), 16.0), ((-110.0, 60.0, 80.0), 20.0),
         ((110.0, 560.0, -70.0), 18.0), ((-20.0, 780.0, 100.0), 15.0)]
# il disegno del contenuto è sulla redia di 2 mm: le posizioni si allargano con la redia, le dimensioni no
MATURE = [(tuple(K * v for v in c), a, sc, cu, ph) for (c, a, sc, cu, ph) in MATURE]
YOUNG = [(tuple(K * v for v in c), a, sd, bl, m) for (c, a, sd, bl, m) in YOUNG]
EMBRYOS = [(tuple(K * v for v in c), r) for (c, r) in EMBRYOS]
BALLS = [(tuple(K * v for v in c), r) for (c, r) in BALLS]


def build(coll, parent=None, seed=5, materials=None, name='Redia', contents=True):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    root = core.empty(name, coll, parent=parent, size=300)
    s = np.linspace(0, 1, 49)
    A = axis_point(s)
    Rr = radius(s)

    bulges = [(np.array(c), 0.3 * CE.L * sc) for (c, a, sc, cu, ph) in MATURE]
    bulges += [(np.array(c), 0.36 * bl) for (c, a, sd, bl, m) in YOUNG]
    bulges += [(np.array(c), max(r) * 0.8) for (c, r) in EMBRYOS]
    bulges += [(np.array(c), r) for (c, r) in BALLS]

    def extra(g):
        sc = S_COLLAR                                             # collare
        ca = axis_point(sc)
        tng = axis_point(sc + 0.01) - axis_point(sc - 0.01)
        sdf.add(g, sdf.torus(ca, float(radius(sc)) - 2.0, 24.0 * K, core.rot_between((0, 0, 1), tng)), k=14.0 * K)
        pa = axis_point(S_PROC)                                   # procrusculi: lobi corti e smussati
        rp = float(radius(S_PROC))
        for sgn in (-1, 1):
            base = pa + np.array([sgn * 0.7 * rp, 0.0, 0.0])
            tip = pa + K * np.array([sgn * 42.0, -55.0, 8.0]) + np.array([sgn * rp, 0.0, 0.0])
            sdf.add(g, sdf.capsule(base, tip, 42.0 * K, 24.0 * K), k=22.0 * K)
        pp = axis_point(S_PORE) + np.array([-float(radius(S_PORE)) - 3.0, 0.0, 0.0])   # poro di nascita
        sdf.add(g, sdf.torus(pp, 14.0, 6.0, core.rot_between((0, 0, 1), (1, 0, 0))), k=6.0)
        sdf.add(g, sdf.sphere(pp + np.array([-3.0, 0, 0]), 9.0), op='subtract', k=4.0)

    V, F = sac_mesh(A, Rr, bulges, h=2.0, wall=6.0, k_body=16.0, k_bulge=26.0, extra=extra, shell=13.0)
    V = core.surface_bumps(V, F, rng, spacing=30.0, amp=4.0)
    core.mesh_object('redia · corpo', V, F, coll, parent=root, material=M['corpo'])

    # faringe: ellissoide muscolare con il lume
    pc = axis_point(0.966)
    g = sdf.Grid(pc - 60, pc + 60, 1.0)
    sdf.add(g, sdf.ellipsoid(pc, (47.0, 52.0, 47.0)))
    sdf.add(g, sdf.capsule(pc - np.array([0, 70.0, 0]), pc + np.array([0, 70.0, 0]), 24.0), op='subtract', k=4.0)
    v, f = g.mesh()
    v = sdf.taubin(v, f, iters=6)
    core.mesh_object('redia · faringe', v, f, coll, parent=root, material=M['faringe'])
    root['lunghezza_um'] = L
    if not contents:
        return root

    # intestino a sacco, contenuto scuro e irregolare
    gs = np.linspace(0.935, 0.66, 16)
    gP = axis_point(gs)
    gr = 52.0 * K * (0.7 + 0.3 * np.sin(np.linspace(0.2, math.pi, len(gs)))) * rng.uniform(0.85, 1.12, len(gs))
    gV, gF = sac_mesh(gP, gr, (), h=1.5, k_body=14.0)
    gV = core.surface_bumps(gV, gF, rng, spacing=16.0, amp=4.0, sharp=1.5)
    core.mesh_object('redia · intestino', gV, gF, coll, parent=root, material=M['intestino'])

    # cercarie quasi mature: una costruita, le altre copie con i dati condivisi
    CM = CE.make_materials()
    first = None
    for i, (c, a, sc, cu, ph) in enumerate(MATURE):
        nm = 'redia · cercaria %d' % (i + 1)
        if first is None:
            cr, _ = CE.build(coll, parent=root, spines=False, materials=CM, name=nm)
            first = cr
        else:
            cr = core.linked_copy_tree(first, nm, coll)
        Rm = core.frame_from(a, (0.0, 0.0, 1.0) if i % 2 == 0 else (1.0, 0.0, 0.3))
        core.set_transform(cr, Rm, c, sc)
        # la coda si piega verso l'asse della redia, non contro la parete
        ax = axis_point((c[1] + L / 2) / L)
        off = np.array(c) - ax
        off[1] = 0.0
        sign = -1.0 if (Rm[:, 0] @ off) > 0 else 1.0
        for ob in cr.children:
            m = ob.modifiers.get('onda')
            if m is not None:
                gn.set_input(m, 'Ricciolo', sign * abs(cu))
                gn.set_input(m, 'Angolo', 0.18)
                gn.set_input(m, 'Fase', ph)

    # cercarie giovani, embrioni e masse germinali
    bodies, tails = [], []
    for (c, a, sd, bl, m) in YOUNG:
        (bV, bF), (tV, tF) = developing_cercaria(np.array(c), a, sd, bl, m, rng)
        bodies.append((bV, bF))
        tails.append((squeeze_inside(tV, 12.0), tF))
    V, F = core.join_arrays(bodies)
    core.mesh_object('redia · cercarie giovani', V, F, coll, parent=root, material=M['cercaria giovane'])
    V, F = core.join_arrays(tails)
    core.mesh_object('redia · code delle cercarie giovani', V, F, coll, parent=root, material=M['coda'])
    parts = []
    for (c, r) in EMBRYOS:
        Rm = core.rot_axis(rng.normal(size=3), rng.uniform(0, math.pi))
        parts.append(morula(np.array(c), r, int(14 + 0.015 * np.prod(r) ** (2 / 3)), rng, R=Rm))
    for (c, r) in BALLS:
        parts.append(morula(np.array(c), (r, r * rng.uniform(0.85, 1.15), r * rng.uniform(0.85, 1.1)),
                            int(6 + (r / 7.0) ** 2), rng))
    V, F = core.join_arrays(parts)
    core.mesh_object('redia · masse germinali', V, F, coll, parent=root, material=M['morula'])
    return root


def make_materials():
    return {
        # parete di cellule, opaca: grana e chiazze a una scala che si vede in un'inquadratura di 2 mm
        'corpo': mat.tissue('redia · parete', density=0.007, color=(0.92, 0.86, 0.72), roughness=0.6, gloss=0.05,
                            absorption=(0.86, 0.76, 0.56), granules=(4.0, 2.5), cells=(14.0, 0.12),
                            mottle=(35.0, 0.85), rim=(0.004, (0.95, 0.92, 0.85), 0.15)),
        'faringe': mat.organ('redia · faringe', density=0.03, color=(0.93, 0.9, 0.85), absorption=(0.85, 0.8, 0.72),
                             granules=(1.5, 1.5)),
        'intestino': mat.organ('redia · contenuto intestinale', density=0.05, color=(0.34, 0.22, 0.1),
                               absorption=(0.16, 0.09, 0.03), granules=(5.0, 4.0), mottle=(20.0, 0.6)),
        'cercaria giovane': mat.organ('redia · cercarie giovani', density=0.008, color=(0.92, 0.9, 0.85),
                                      absorption=(0.85, 0.8, 0.72), granules=(1.2, 3.0)),
        'coda': mat.organ('redia · code', density=0.004, color=(0.93, 0.92, 0.9), absorption=(0.9, 0.88, 0.84)),
        'morula': mat.organ('redia · masse germinali', density=0.012, color=(0.9, 0.88, 0.8),
                            absorption=(0.82, 0.76, 0.62), granules=(1.2, 3.0)),
    }


def small_redia(Lr, rng, h=1.0, gut=True):
    """Redia giovane (dentro la sporocisti o appena uscita), in coordinate locali: asse Y, bocca verso +Y.
    Corpo pieno di cellule con faringe all'apice, abbozzo di collare e intestino corto. Restituisce un dizionario
    di (V, F): 'corpo', 'faringe', 'intestino'."""
    s = np.linspace(0, 1, 25)
    A = np.stack([4.0 * np.sin(math.pi * s * 1.2) * Lr / 200, -Lr / 2 + Lr * s, 0 * s], -1)
    R = Lr * 0.16 * np.interp(s, [0, 0.05, 0.15, 0.5, 0.8, 0.9, 0.97, 1.0], [0.2, 0.6, 0.85, 1.0, 0.95, 0.85, 0.6, 0.25])
    sc = 0.86

    def extra(g):
        i = int(sc * (len(s) - 1))
        tng = A[min(i + 1, len(s) - 1)] - A[max(i - 1, 0)]
        sdf.add(g, sdf.torus(A[i], float(R[i]) - 1.0, 0.035 * Lr, core.rot_between((0, 0, 1), tng)), k=0.04 * Lr)
        for sgn in (-1, 1):
            pa = A[int(0.2 * (len(s) - 1))]
            rp = float(R[int(0.2 * (len(s) - 1))])
            sdf.add(g, sdf.capsule(pa + np.array([sgn * 0.6 * rp, 0, 0]),
                                   pa + np.array([sgn * (rp + 0.12 * Lr), -0.1 * Lr, 0]), 0.07 * Lr, 0.04 * Lr),
                    k=0.06 * Lr)
    out = {}
    out['corpo'] = sac_mesh(A, R, (), h=h, k_body=0.05 * Lr, extra=extra)
    pc = A[-3] + np.array([0, -0.01 * Lr, 0])
    out['faringe'] = core.uv_ellipsoid(pc, (0.07 * Lr, 0.08 * Lr, 0.07 * Lr), nu=14, nv=20)
    if gut:
        gs = np.linspace(0.9, 0.7, 8)
        gP = np.stack([np.interp(gs, s, A[:, 0]), -Lr / 2 + Lr * gs, 0 * gs], -1)
        gr = 0.05 * Lr * (0.8 + 0.2 * np.sin(np.linspace(0.3, math.pi, len(gs))))
        out['intestino'] = sac_mesh(gP, gr, (), h=h * 0.8, k_body=0.03 * Lr)
    return out
