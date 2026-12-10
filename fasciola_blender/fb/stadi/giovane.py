"""Giovane appena uscita dalla cisti (NEJ).

Dal video di riferimento (Bennett & Barlow 2021, 3:02–3:31): appena uscita è allungata e molto contrattile,
passa da un ovale di circa 2:1 a un nastro di 5–6:1 con la testa arrotondata (ventosa orale) e la parte
posteriore che si assottiglia; è traslucida, grigio chiaro, con molti granuli rotondi rifrangenti, scuri al bordo,
che si vedono già dentro la cisti in due fasce ai lati del corpo ripiegato.

Dati: tegumento con spine semplici a una punta (Køie et al. 1977); circa 3000 spine, davanti alla ventosa ventrale
disposte ad anelli (Bennett 1975, J Parasitol 61:892); recettori sensoriali fra le spine e sopra le ventose, sei
fossette ai lati della ventosa orale; si muove attaccando e staccando a turno le due ventose, con onde
peristaltiche (Bennett 1975, J Parasitol 61:886). Intestino a due rami semplici.

Stime mie: lunghezza a riposo 330 µm, larghezza 80 µm (4:1), spessore 36 µm; posizione e dimensione delle
ventose; 150 granuli di 5–11 µm (i granuli sono i corpi del sistema escretore: la posizione in due fasce è presa
dal video); dimensione delle spine (2,2 µm); numero di anelli (45 × 55 spine) e di spine sparse (500).

Il corpo si piega con il modificatore "onda" (gruppo "Flessione a onda", Angolo 0 a riposo) su tutte le parti;
l'allungamento e l'accorciamento si fanno scalando la radice (più lunga e più stretta, a volume costante).
"""
import math

import numpy as np

from .. import core, gn, mat, sdf
from .verme import Leaf, spine_mesh, spine_points

APERTURA = 0.07   # raggio dell'apertura / dimensione dell'oggetto: profondità di campo (vedi anima_stadi.fuoco)

L = 330.0
T_VS = 0.66


def make_leaf():
    leaf = Leaf(L,
                halfwidth=[(0, 0.0), (0.01, 0.035), (0.05, 0.055), (0.15, 0.075), (0.3, 0.095), (0.5, 0.11),
                           (0.65, 0.12), (0.78, 0.118), (0.86, 0.108), (0.93, 0.1), (0.97, 0.08), (0.99, 0.05),
                           (1.0, 0.0)],
                thickness=[(0, 0.0), (0.01, 0.035), (0.05, 0.06), (0.2, 0.085), (0.5, 0.105), (0.8, 0.11),
                           (0.95, 0.09), (0.99, 0.05), (1.0, 0.0)],
                dorsal=0.55, edge_exp=1.15)
    leaf.add_sucker(0.945, 0.0, 20.0, 7.0, 3.5)       # ventosa orale, subterminale
    leaf.add_sucker(T_VS, 0.0, 22.0, 8.0, 5.0)        # ventosa ventrale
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

    # granuli rifrangenti: due fasce ai lati, più qualcuno sparso
    gV, gF = granules(leaf, rng)
    core.mesh_object('giovane · granuli', gV, gF, coll, parent=root, material=M['granuli'])

    if spines:
        tmpl_V, tmpl_F = spine_mesh(2.2, 1.2, points=1)
        tmpl = core.mesh_object('forma · spina semplice', tmpl_V, tmpl_F, coll, smooth=False,
                                material=M['spine'])
        tmpl.location = (-500, 0, 0)
        tmpl.hide_render = True
        t_vs = T_VS
        rings = [(t, 55) for t in np.linspace(t_vs + 0.05, 0.925, 45)]
        p, rot, scl, ph, _ = spine_points(leaf, rng, rings=rings, scattered=500, scatter_t=(0.03, t_vs + 0.03),
                                          avoid=[(s[0], s[1], s[2] * 0.55) for s in leaf.suckers],
                                          size=(0.85, 1.1))
        pc = core.point_cloud('giovane · spine', coll, p, parent=root, rot=rot, scl=scl, ph=ph)
        gn.add_instancer(pc, tmpl)
    for ob in root.children:
        if ob.type == 'MESH' and not ob.name.startswith('forma'):
            gn.add_wave(ob, L / 2, L, angle=0.0, wavelength=1.2 * L)
            if len(ob.modifiers) > 1:             # spine: prima si piegano i punti, poi si mettono le istanze
                ob.modifiers.move(len(ob.modifiers) - 1, 0)
    root['lunghezza_um'] = L
    return root, leaf


def granules(leaf, rng, n_band=130, n_free=20):
    """Sfere di 5–11 µm di diametro, dentro il corpo: due fasce lungo i lati (0,45–0,8 della semilarghezza)."""
    parts = []
    for k in range(n_band + n_free):
        if k < n_band:
            t = rng.uniform(0.08, 0.86)
            side = 1.0 if k % 2 else -1.0
            x = side * rng.uniform(0.45, 0.8) * float(leaf.w(t))
        else:
            t = rng.uniform(0.1, 0.8)
            x = rng.uniform(-0.4, 0.4) * float(leaf.w(t))
        r = rng.uniform(3.0, 6.0) if k < n_band else rng.uniform(2.0, 4.0)
        z = float(leaf.mid_z(t, x)) + rng.uniform(-0.25, 0.25) * float(leaf.T(t))
        parts.append(core.uv_ellipsoid((x, float(leaf.y(t)), z), (r, r, r), nu=8, nv=10))
    return core.join_arrays(parts)


def make_materials():
    return {
        # nel video (3:13–3:31) il corpo è vetroso, quasi trasparente, con il contorno brillante; le ventose e
        # l'intestino si indovinano appena; spiccano i granuli scuri del sistema escretore
        'corpo': mat.tissue('giovane · tessuto', density=0.0011, color=(0.9, 0.88, 0.82),
                            absorption=(0.86, 0.8, 0.7), granules=(1.4, 0.8), ior=1.38,
                            rim=(0.02, (0.95, 0.93, 0.88), 0.45)),
        'muscolo': mat.organ('giovane · muscolo', density=0.0045, color=(0.93, 0.91, 0.87),
                             absorption=(0.85, 0.8, 0.75)),
        'intestino': mat.organ('giovane · intestino', density=0.0028, color=(0.82, 0.74, 0.58),
                               absorption=(0.7, 0.58, 0.4)),
        'spine': mat.translucent('giovane · spine', color=(0.62, 0.6, 0.55), scatter=0.08, roughness=0.3, gloss=0.35),
        'granuli': mat.glassy('giovane · granuli', tint=(0.9, 0.86, 0.78), ior=1.55, roughness=0.12,
                              absorption=(0.42, 0.36, 0.28), density=0.16, gloss=0.6),
    }
