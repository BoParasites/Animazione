"""Giovane appena uscita dalla cisti (NEJ).

Dati: tegumento con spine semplici a una punta (Køie et al. 1977); circa 3000 spine, davanti alla ventosa ventrale
disposte ad anelli (Bennett 1975, J Parasitol 61:892); recettori sensoriali fra le spine e sopra le ventose, sei
fossette ai lati della ventosa orale; si muove attaccando e staccando a turno le due ventose, con onde
peristaltiche (Bennett 1975, J Parasitol 61:886). Intestino a due rami semplici.

Stime mie: lunghezza 290 µm, larghezza 116 µm, spessore 49 µm; posizione e dimensione delle ventose; dimensione
delle spine (3 µm); numero di anelli (45 × 55 spine) e di spine sparse (500).
"""
import math

import numpy as np

from .. import core, gn, mat, sdf
from .verme import Leaf, spine_mesh, spine_points

L = 290.0


def make_leaf():
    leaf = Leaf(L,
                halfwidth=[(0, 0.0), (0.01, 0.06), (0.04, 0.11), (0.12, 0.155), (0.3, 0.19), (0.5, 0.2),
                           (0.65, 0.19), (0.8, 0.16), (0.9, 0.125), (0.96, 0.085), (0.99, 0.045), (1.0, 0.0)],
                thickness=[(0, 0.0), (0.01, 0.05), (0.05, 0.1), (0.2, 0.15), (0.5, 0.17), (0.8, 0.16),
                           (0.95, 0.12), (0.99, 0.06), (1.0, 0.0)],
                dorsal=0.55, edge_exp=1.15)
    leaf.add_sucker(0.935, 0.0, 22.0, 8.0, 3.5)       # ventosa orale, subterminale
    leaf.add_sucker(0.62, 0.0, 27.0, 10.0, 6.0)       # ventosa ventrale
    return leaf


def build(coll, parent=None, seed=11, spines=True, materials=None, name='Giovane'):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    leaf = make_leaf()
    root = core.empty(name, coll, parent=parent, size=60)
    V, F = leaf.mesh(nu=220, nv=144)
    body = core.mesh_object('giovane · corpo', V, F, coll, parent=root, material=M['corpo'])

    parts = []
    for (ts, xs, R, depth, rim, side) in leaf.suckers:
        y = float(leaf.y(ts))
        zb = float(leaf.z_bot(ts, xs))
        Rm = R * 0.62
        rr = R * 0.36
        parts.append(core.torus_mesh((xs, y, zb + rr + 1.5), Rm, rr))
    V, F = core.join_arrays(parts)
    core.mesh_object('giovane · ventose', V, F, coll, parent=root, material=M['muscolo'])

    # faringe, esofago, ciechi
    tp = 0.865
    V, F = core.uv_ellipsoid((0, float(leaf.y(tp)), float(leaf.mid_z(tp, 0, -0.1))), (8.5, 11.0, 8.0), nu=14, nv=20)
    core.mesh_object('giovane · faringe', V, F, coll, parent=root, material=M['muscolo'])
    gut = []
    tb = 0.78
    P = np.array([[0, leaf.y(tp - 0.03), leaf.mid_z(tp - 0.03, 0)], [0, leaf.y(tb), leaf.mid_z(tb, 0, 0.15)]])
    gut.append(core.tube(core.smooth_path(P, 10), 3.2, nv=10))
    for sgn in (-1, 1):
        ts = np.linspace(tb, 0.07, 26)
        xs = sgn * (0.42 * leaf.w(ts) * np.clip((tb - ts) / 0.06, 0, 1) ** 0.6)
        xs += sgn * 2.5 * np.sin(ts * 70) * (ts < tb - 0.05)
        zs = leaf.mid_z(ts, xs, 0.25)
        P = np.stack([xs, leaf.y(ts), zs], -1)
        R = 7.5 * np.clip((tb - ts) / 0.05, 0.45, 1) * np.clip(ts / 0.1, 0.5, 1)
        gut.append(core.tube(core.smooth_path(P, 60), np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(R)), R),
                             nv=12))
    V, F = core.join_arrays(gut)
    core.mesh_object('giovane · intestino', V, F, coll, parent=root, material=M['intestino'])

    if spines:
        tmpl_V, tmpl_F = spine_mesh(3.0, 1.6, points=1)
        tmpl = core.mesh_object('forma · spina semplice', tmpl_V, tmpl_F, coll, smooth=False,
                                material=M['spine'])
        tmpl.location = (-500, 0, 0)
        tmpl.hide_render = True
        t_vs = 0.62
        rings = [(t, 55) for t in np.linspace(t_vs + 0.05, 0.925, 45)]
        p, rot, scl, ph, _ = spine_points(leaf, rng, rings=rings, scattered=500, scatter_t=(0.03, t_vs + 0.03),
                                          avoid=[(s[0], s[1], s[2] * 0.55) for s in leaf.suckers],
                                          size=(0.85, 1.1))
        pc = core.point_cloud('giovane · spine', coll, p, parent=root, rot=rot, scl=scl, ph=ph)
        gn.add_instancer(pc, tmpl)
    root['lunghezza_um'] = L
    return root, leaf


def make_materials():
    return {
        'corpo': mat.tissue('giovane · tessuto', density=0.0045, color=(0.9, 0.88, 0.82),
                            absorption=(0.86, 0.8, 0.7), granules=(1.4, 1.6), ior=1.38,
                            rim=(0.012, (0.95, 0.93, 0.88))),
        'muscolo': mat.organ('giovane · muscolo', density=0.02, color=(0.93, 0.91, 0.87), absorption=(0.85, 0.8, 0.75)),
        'intestino': mat.organ('giovane · intestino', density=0.009, color=(0.82, 0.74, 0.58),
                               absorption=(0.7, 0.58, 0.4), granules=(1.2, 1.5)),
        'spine': mat.translucent('giovane · spine', color=(0.96, 0.94, 0.86), scatter=0.15, roughness=0.2),
    }
