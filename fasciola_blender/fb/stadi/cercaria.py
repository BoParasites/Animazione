"""Cercaria (gimnocefala).

Dati: parte anteriore del corpo con piccole depressioni regolari, ciascuna con una spina; coda senza spine con
pieghe dorsolaterali (Køie et al. 1977); la coda batte nel piano laterale a ~8 Hz, ha due creste laterali che
fanno da bordo d'attacco e una fila di 32 papille sensoriali sulla linea medio-ventrale (Bennett 2001); ghiandole
cistogene che producono la parete della cisti (fonte nel README della versione 2D).

Stime mie: corpo 280 × 190 µm, spessore 90 µm; coda 560 µm (il video di riferimento indica un corpo di 250–350 µm);
posizione e dimensione di ventose, faringe e ciechi; numero e dimensione delle cellule cistogene; spine di 1,2 µm.
"""
import math

import numpy as np

from .. import core, gn, mat
from .verme import Leaf, spine_mesh, spine_points

L = 280.0
TAIL = 560.0


def make_leaf():
    leaf = Leaf(L,
                halfwidth=[(0, 0.0), (0.01, 0.12), (0.05, 0.22), (0.15, 0.29), (0.35, 0.335), (0.5, 0.34),
                           (0.65, 0.33), (0.8, 0.29), (0.9, 0.23), (0.96, 0.16), (0.99, 0.09), (1.0, 0.0)],
                thickness=[(0, 0.0), (0.01, 0.09), (0.06, 0.2), (0.2, 0.29), (0.5, 0.32), (0.8, 0.28),
                           (0.95, 0.2), (0.99, 0.1), (1.0, 0.0)],
                dorsal=0.56, edge_exp=1.0)
    leaf.add_sucker(0.93, 0.0, 26.0, 9.0, 4.0)        # ventosa orale
    leaf.add_sucker(0.45, 0.0, 30.0, 10.0, 7.0)       # ventosa ventrale
    return leaf


def tail_mesh(nu=160, nv=48, y_base=None):
    """Coda: sezione ellittica con due creste laterali sottili; s = 0 punta, s = 1 attacco al corpo."""
    y_base = -L / 2 + 6.0 if y_base is None else y_base
    s = core.cos_spacing(nu)
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    S, PH = np.meshgrid(s, phi, indexing='ij')
    r = 27.0 * np.clip(0.32 + 0.68 * S ** 0.8, 0, None) * core.round_profile(S, 0.03, 0.03) ** 0.6
    # creste laterali (phi = 0 e pi), più alte a metà coda
    dphi = np.minimum(np.abs(np.angle(np.exp(1j * PH))), np.abs(np.angle(np.exp(1j * (PH - np.pi)))))
    fin = 0.45 * np.exp(-(dphi / 0.16) ** 2) * np.clip(np.sin(np.pi * S) * 1.5, 0, 1)
    rx = r * (1.0 + fin)
    rz = r * 0.82
    x = rx * np.cos(PH)
    z = rz * np.sin(PH)
    y = y_base - (1 - S) * TAIL
    P = np.stack([x, y, z], -1)
    return core.loft_grid(P)


def build(coll, parent=None, seed=17, spines=True, tail=True, materials=None, name='Cercaria'):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    leaf = make_leaf()
    root = core.empty(name, coll, parent=parent, size=80)
    V, F = leaf.mesh(nu=200, nv=128)
    body = core.mesh_object('cercaria · corpo', V, F, coll, parent=root, material=M['corpo'])

    # ventose (anelli muscolari), faringe, esofago e ciechi
    parts = []
    for (ts, xs, R, depth, rim, side) in leaf.suckers:
        y = float(leaf.y(ts))
        zb = float(leaf.z_bot(ts, xs))
        parts.append(core.torus_mesh((xs, y, zb + 0.36 * R + 2.0), 0.6 * R, 0.36 * R))
    V, F = core.join_arrays(parts)
    core.mesh_object('cercaria · ventose', V, F, coll, parent=root, material=M['muscolo'])
    tp = 0.835
    V, F = core.uv_ellipsoid((0, float(leaf.y(tp)), float(leaf.mid_z(tp, 0))), (10.0, 12.0, 10.0), nu=14, nv=20)
    core.mesh_object('cercaria · faringe', V, F, coll, parent=root, material=M['muscolo'])
    gut = []
    tb = 0.72
    P = np.array([[0, leaf.y(tp - 0.03), leaf.mid_z(tp - 0.03, 0)], [0, leaf.y(tb), leaf.mid_z(tb, 0, 0.2)]])
    gut.append(core.tube(P, 3.5, nv=10))
    for sgn in (-1, 1):
        ts = np.linspace(tb, 0.12, 24)
        xs = sgn * 0.36 * leaf.w(ts) * np.clip((tb - ts) / 0.07, 0, 1) ** 0.5
        zs = leaf.mid_z(ts, xs, 0.3)
        P = core.smooth_path(np.stack([xs, leaf.y(ts), zs], -1), 50)
        gut.append(core.tube(P, 7.0, nv=12))
    V, F = core.join_arrays(gut)
    core.mesh_object('cercaria · intestino', V, F, coll, parent=root, material=M['intestino'])

    # vescica escretrice, al polo posteriore
    V, F = core.uv_ellipsoid((0, float(leaf.y(0.05)), float(leaf.mid_z(0.05, 0))), (13.0, 9.0, 10.0), nu=12, nv=16)
    core.mesh_object('cercaria · vescica escretrice', V, F, coll, parent=root, material=M['vescica'])

    # cellule cistogene: riempiono i campi laterali e il dorso, non le ventose né l'asse dell'intestino
    cells = []
    for _ in range(40000):
        if len(cells) >= 320:
            break
        t = rng.uniform(0.06, 0.9)
        w = float(leaf.w(t))
        x = rng.uniform(-w, w)
        r = rng.uniform(6.0, 9.5)
        if abs(x) > w - r - 4:
            continue
        zt = float(leaf.z_top(t, x))
        zb = float(leaf.z_bot(t, x))
        if zt - zb < 2 * r + 6:
            continue
        z = rng.uniform(zb + r + 3, zt - r - 3)
        y = float(leaf.y(t))
        p = np.array([x, y, z])
        bad = False
        for (ts, xs, R, *_r) in leaf.suckers:
            if math.hypot(x - xs, y - float(leaf.y(ts))) < R * 0.9 and z < float(leaf.mid_z(ts, xs, 0.3)):
                bad = True
        if abs(x) < 10 and t > 0.68:
            bad = True
        if bad:
            continue
        if all(np.linalg.norm(p - c[0]) > r + c[1] + 0.8 for c in cells):
            cells.append((p, r))
    parts = [core.uv_ellipsoid(p, (r, r * rng.uniform(0.9, 1.25), r * 0.8), nu=10, nv=14) for p, r in cells]
    V, F = core.join_arrays(parts)
    core.mesh_object('cercaria · ghiandole cistogene', V, F, coll, parent=root, material=M['cistogene'])

    if tail:
        V, F = tail_mesh()
        core.mesh_object('cercaria · coda', V, F, coll, parent=root, material=M['coda'])
        # 32 papille sensoriali sulla linea medio-ventrale della coda
        ys = np.linspace(-L / 2 - 30, -L / 2 - TAIL + 60, 32)
        pts = []
        for y in ys:
            s = 1 - (-(y - (-L / 2 + 6.0))) / TAIL
            r = 27.0 * (0.32 + 0.68 * s ** 0.8) * 0.82
            pts.append(core.uv_ellipsoid((0, y, -r + 0.3), (1.6, 1.6, 1.2), nu=6, nv=8))
        V, F = core.join_arrays(pts)
        core.mesh_object('cercaria · papille della coda', V, F, coll, parent=root, material=M['muscolo'])

    if spines:
        tV, tF = spine_mesh(1.3, 0.8, points=1)
        tmpl = core.mesh_object('forma · spina della cercaria', tV, tF, coll, smooth=False, material=M['spine'])
        tmpl.location = (-500, 0, 0)
        tmpl.hide_render = True
        rings = [(t, 70) for t in np.linspace(0.5, 0.975, 60)]
        p, rot, scl, ph, _ = spine_points(leaf, rng, rings=rings,
                                          avoid=[(s[0], s[1], s[2] * 0.5) for s in leaf.suckers], size=(0.8, 1.1))
        pc = core.point_cloud('cercaria · spine', coll, p, parent=root, rot=rot, scl=scl, ph=ph)
        gn.add_instancer(pc, tmpl)
    root['lunghezza_corpo_um'] = L
    root['lunghezza_coda_um'] = TAIL
    return root, leaf


def make_materials():
    return {
        'corpo': mat.tissue('cercaria · tessuto', density=0.004, color=(0.9, 0.88, 0.82),
                            absorption=(0.85, 0.8, 0.7), granules=(1.4, 1.6), rim=(0.012, (0.95, 0.93, 0.88))),
        'muscolo': mat.organ('cercaria · muscolo', density=0.02, color=(0.93, 0.91, 0.87),
                             absorption=(0.85, 0.8, 0.75)),
        'intestino': mat.organ('cercaria · intestino', density=0.008, color=(0.88, 0.85, 0.78),
                               absorption=(0.8, 0.75, 0.65)),
        'vescica': mat.organ('cercaria · vescica', density=0.002, color=(0.9, 0.9, 0.9), absorption=(0.95, 0.95, 0.95)),
        'cistogene': mat.organ('cercaria · ghiandole cistogene', density=0.05, color=(0.82, 0.72, 0.55),
                               absorption=(0.55, 0.42, 0.25), granules=(1.0, 1.8)),
        'coda': mat.tissue('cercaria · coda', density=0.003, color=(0.92, 0.91, 0.88),
                           absorption=(0.9, 0.88, 0.84), rim=(0.012, (0.95, 0.94, 0.9))),
        'spine': mat.translucent('cercaria · spine', color=(0.96, 0.94, 0.86), scatter=0.15, roughness=0.2),
    }
