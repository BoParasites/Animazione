"""Sporocisti matura, con redie in formazione.

Dati: dopo la penetrazione nella lumaca le cellule ciliate cadono e il sincizio fra le placche forma il tegumento
della sporocisti; dopo pochi giorni il tegumento ha proiezioni simili a microvilli e la papilla apicale e le
strutture sensoriali scompaiono (Køie et al. 1976); le ghiandole apicale e laterali restano visibili per alcuni
giorni (Buzzell 1983); dal giorno 4 le sporocisti si fermano attorno a rene e cuore (Préveraud-Sindou et al. 1994);
a 20 °C le redie escono dalle sporocisti dal giorno 11 (Wilson e Draskau 1976). Dai manuali: sacco a parete
sottile con cellule germinali che formano masse germinali e redie; le macchie oculari del miracidio restano a lungo.

Stime mie: lunghezza ~330 µm e diametro ~115 µm; spessore della parete (~8 µm); numero e dimensione del
contenuto (3 redie di 95–200 µm, 4 masse germinali, ~20 cellule germinali); resti delle macchie oculari.
"""
import math

import numpy as np

from .. import core, mat
from .redia import small_redia
from .sacco import morula, sac_mesh

APERTURA = 0.09   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

L = 330.0


def axis_point(s):
    s = np.asarray(s, dtype=np.float64)
    return np.stack([10.0 * np.sin(math.pi * s * 1.1 + 0.3) - 10.0 * math.sin(0.3), -L / 2 + L * s,
                     4.0 * np.sin(2 * math.pi * s)], -1)


def radius(s):
    return np.interp(s, [0, 0.03, 0.08, 0.2, 0.5, 0.75, 0.9, 0.97, 1.0], [6, 26, 38, 50, 57, 54, 44, 28, 8])


REDIAE = [  # centro, asse (bocca), lunghezza
    ((5.0, 45.0, 0.0), (0.12, 1.0, 0.05), 150.0),
    ((-18.0, -60.0, 6.0), (-0.15, -1.0, 0.1), 110.0),
    ((20.0, -110.0, -10.0), (0.3, 0.8, -0.2), 80.0),
]
BALLS = [((-30.0, 100.0, 22.0), 13.0), ((-30.0, -5.0, -28.0), 15.0), ((2.0, -142.0, 18.0), 11.0),
         ((32.0, 112.0, -22.0), 10.0)]


def build(coll, parent=None, seed=11, materials=None, name='Sporocisti', contents=True, eyes=True):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    root = core.empty(name, coll, parent=parent, size=60)
    s = np.linspace(0, 1, 33)
    bulges = [(np.array(c), 0.16 * lr) for (c, a, lr) in REDIAE]
    bulges += [(np.array(c), r) for (c, r) in BALLS]
    V, F = sac_mesh(axis_point(s), radius(s), bulges, h=0.9, wall=4.0, k_body=8.0, k_bulge=12.0, shell=8.0)
    V = core.surface_bumps(V, F, rng, spacing=12.0, amp=1.6)
    core.mesh_object('sporocisti · parete', V, F, coll, parent=root, material=M['parete'])
    # la cavità non è vuota: è piena di cellule germinali e di liquido torbido (una sporocisti matura è un sacco
    # pieno, non una capsula trasparente)
    V, F = sac_mesh(axis_point(s), np.maximum(radius(s) - 9.0, 2.0), bulges, h=1.2, wall=-5.0, k_body=8.0,
                    k_bulge=12.0)
    core.mesh_object('sporocisti · cavità', V, F, coll, parent=root, material=M['cavita'])
    root['lunghezza_um'] = L
    if eyes:
        # resti delle macchie oculari del miracidio: granuli di pigmento sparsi, dorsali, verso la parte anteriore
        parts = []
        for sgn in (-1, 1):
            c0 = np.array([sgn * 8.0, 128.0, 26.0])
            for k in range(6):
                c = c0 + rng.normal(size=3) * np.array([3.0, 3.5, 1.5])
                parts.append(core.uv_ellipsoid(c, rng.uniform(2.0, 3.5, 3), nu=8, nv=10))
        V, F = core.join_arrays(parts)
        core.mesh_object('sporocisti · resti delle macchie oculari', V, F, coll, parent=root,
                         material=M['pigmento'])
    if not contents:
        return root
    bodies, phar, guts = [], [], []
    for i, (c, a, lr) in enumerate(REDIAE):
        Rm = core.frame_from(a, rng.normal(size=3))
        parts = small_redia(lr, rng, h=0.8)
        if i == 0:
            # la redia più grande è un oggetto a sé (centro e orientamento nell'Empty): può uscire dalla parete
            e = core.empty('sporocisti · redia 1', coll, parent=root, size=20)
            core.set_transform(e, Rm, c)
            e['lunghezza_um'] = lr
            for k, nome in (('corpo', 'corpo'), ('faringe', 'faringe'), ('intestino', 'intestino')):
                core.mesh_object('sporocisti · redia 1 · ' + nome, parts[k][0], parts[k][1], coll, parent=e,
                                 material=M['redia' if k == 'corpo' else k])
            continue
        bodies.append((core.xform(parts['corpo'][0], Rm, c), parts['corpo'][1]))
        phar.append((core.xform(parts['faringe'][0], Rm, c), parts['faringe'][1]))
        guts.append((core.xform(parts['intestino'][0], Rm, c), parts['intestino'][1]))
    V, F = core.join_arrays(bodies)
    core.mesh_object('sporocisti · redie', V, F, coll, parent=root, material=M['redia'])
    V, F = core.join_arrays(phar)
    core.mesh_object('sporocisti · faringi delle redie', V, F, coll, parent=root, material=M['faringe'])
    V, F = core.join_arrays(guts)
    core.mesh_object('sporocisti · intestini delle redie', V, F, coll, parent=root, material=M['intestino'])
    parts = [morula(np.array(c), (r, r * rng.uniform(0.85, 1.15), r * rng.uniform(0.85, 1.1)), int(5 + (r / 4.5) ** 2),
                    rng, h=0.5) for (c, r) in BALLS]
    # cellule germinali: lungo la parete e sparse in tutta la cavità (una sporocisti matura è piena di cellule e
    # di masse germinali, come nelle foto a fresco)
    cells, centri = [], []
    for _ in range(4000):
        if len(cells) >= 170:
            break
        sv = rng.uniform(0.06, 0.94)
        a = axis_point(sv)
        ang = rng.uniform(0, 2 * math.pi)
        rmax = float(radius(sv)) - 8.0 - 5.0
        rr = rmax if len(cells) < 30 else rmax * math.sqrt(rng.uniform(0.0, 1.0))
        p = a + np.array([rr * math.cos(ang), 0.0, rr * math.sin(ang)])
        if any(np.linalg.norm(p - q_) < 7.0 for q_ in centri):
            continue
        if all(np.linalg.norm(p - np.array(c)) > r + 8 for (c, r) in BALLS) and \
                all(np.linalg.norm(p - np.array(c)) > 0.5 * lr for (c, ax, lr) in REDIAE):
            cells.append(core.uv_ellipsoid(p, rng.uniform(3.0, 5.0, 3), nu=8, nv=10))
            centri.append(p)
    V, F = core.join_arrays(parts + cells)
    core.mesh_object('sporocisti · masse e cellule germinali', V, F, coll, parent=root, material=M['morula'])
    return root


def make_materials():
    return {
        # sacco traslucido come nel video: parete sottile e granulosa che si illumina di taglio, cavità di liquido
        # appena torbido; dentro si leggono le cellule germinali, le masse e le redie con l'intestino scuro
        'parete': mat.tissue('sporocisti · parete', density=0.0045, color=(0.93, 0.88, 0.76), roughness=0.35,
                             gloss=0.15, absorption=(0.85, 0.76, 0.56), granules=(2.5, 2.2), cells=(9.0, 0.35),
                             mottle=(14.0, 0.5), rim=(0.014, (0.95, 0.93, 0.87), 0.35)),
        'cavita': mat.organ('sporocisti · cavità', density=0.0006, color=(0.92, 0.88, 0.78),
                            absorption=(0.86, 0.78, 0.6), granules=(2.0, 2.0), cells=(8.0, 0.1),
                            mottle=(20.0, 0.6)),
        'pigmento': mat.organ('sporocisti · pigmento', density=0.4, color=(0.12, 0.07, 0.03),
                              absorption=(0.08, 0.04, 0.02)),
        'redia': mat.organ('sporocisti · redie', density=0.005, color=(0.92, 0.89, 0.8),
                           absorption=(0.82, 0.76, 0.62), granules=(1.0, 3.0), cells=(6.0, 0.25)),
        'faringe': mat.organ('sporocisti · faringi', density=0.03, color=(0.94, 0.92, 0.87),
                             absorption=(0.8, 0.74, 0.64)),
        'intestino': mat.organ('sporocisti · intestini', density=0.07, color=(0.55, 0.37, 0.16),
                               absorption=(0.42, 0.27, 0.1)),
        'morula': mat.organ('sporocisti · masse germinali', density=0.012, color=(0.9, 0.88, 0.8),
                            absorption=(0.8, 0.73, 0.58), granules=(1.0, 3.0)),
    }
