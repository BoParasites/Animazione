"""Cercaria (gimnocefala) che nuota.

Dati: parte anteriore del corpo con piccole depressioni regolari, ciascuna con una spina; coda senza spine con
pieghe dorsolaterali (Køie et al. 1977); la coda batte nel piano laterale a ~8 Hz, ha due creste laterali che
fanno da bordo d'attacco e una fila di 32 papille sensoriali sulla linea medio-ventrale (Bennett 2001); il corpo
è pieno di ghiandole cistogene granulose che producono la parete della cisti, per questo da vivo appare scuro e
opaco, con le ventose più chiare (fonti nel README).

Stime mie: corpo 280 × 210 µm, spessore 85 µm; coda 560 µm, larga ~50 µm alla base (il video di riferimento
indica un corpo di 250–350 µm); posizione e dimensione di ventose, faringe e ciechi; spessore dello strato di
ghiandole (~30 µm sul dorso, ~14 µm sul ventre) e dimensione delle cellule (~15 µm); spine di 1,3 µm.

La coda si piega con il gruppo di nodi "Flessione a onda" (modificatore "onda"): per farla battere si dà una
Velocità in rad/s (2π · frequenza), che fa correre l'onda col tempo della scena, oppure si anima la Fase.
"""
import numpy as np

from .. import core, gn, mat, sdf
from .verme import Leaf, spine_mesh, spine_points

L = 280.0
TAIL = 560.0
TAIL_BASE = -L / 2 + 8.0          # la coda entra di 8 µm nel corpo
TAIL_R = 25.0                     # raggio alla base


def make_leaf():
    leaf = Leaf(L,
                halfwidth=[(0, 0.0), (0.01, 0.1), (0.05, 0.2), (0.12, 0.28), (0.25, 0.345), (0.42, 0.375),
                           (0.55, 0.372), (0.7, 0.34), (0.82, 0.285), (0.91, 0.215), (0.96, 0.15), (0.99, 0.075),
                           (1.0, 0.0)],
                thickness=[(0, 0.0), (0.01, 0.09), (0.06, 0.2), (0.2, 0.28), (0.5, 0.305), (0.8, 0.275),
                           (0.95, 0.2), (0.99, 0.1), (1.0, 0.0)],
                dorsal=0.56, edge_exp=1.0)
    leaf.add_sucker(0.925, 0.0, 25.0, 9.0, 4.0)       # ventosa orale
    leaf.add_sucker(0.47, 0.0, 28.0, 10.0, 6.0)       # ventosa ventrale
    return leaf


def tail_radius(s):
    """s = 0 alla base (attacco al corpo), 1 in punta."""
    s = np.asarray(s, dtype=np.float64)
    r = TAIL_R * (1 - 0.78 * s ** 1.15)
    r = r * np.sqrt(np.clip((1 - s) / 0.02, 0, 1))                  # punta arrotondata
    r = r * (1 - 0.12 * np.exp(-((s - 0.025) / 0.02) ** 2))           # leggera strozzatura all'attacco
    return np.clip(r, 0.0, None)


def tail_mesh(nu=220, nv=40):
    """Coda dritta lungo -Y (la piega la dà il modificatore): sezione quasi tonda con due creste laterali basse."""
    s = core.cos_spacing(nu)                           # 0 attacco, 1 punta
    phi = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    S, PH = np.meshgrid(s, phi, indexing='ij')
    r = tail_radius(S)
    r = r * (0.35 + 0.65 * np.sqrt(np.clip(S / 0.012, 0, 1)))       # base chiusa dentro il corpo
    dphi = np.minimum(np.abs(np.angle(np.exp(1j * PH))), np.abs(np.angle(np.exp(1j * (PH - np.pi)))))
    ridge = 0.16 * np.exp(-(dphi / 0.22) ** 2) * np.clip(np.sin(np.pi * S) * 1.6, 0, 1)
    x = r * (1 + ridge) * np.cos(PH)
    z = r * 0.9 * np.sin(PH)
    y = TAIL_BASE - S * TAIL
    return core.loft_grid(np.stack([x, y, z], -1))


TP = 0.84          # faringe
TB = 0.68          # biforcazione dell'intestino


def gut_paths(leaf):
    """Esofago e due ciechi: lista di (punti, raggio)."""
    out = [(np.array([[0, leaf.y(TP - 0.03), leaf.mid_z(TP - 0.03, 0)], [0, leaf.y(TB), leaf.mid_z(TB, 0, 0.2)]]),
            3.5)]
    for sgn in (-1, 1):
        ts = np.linspace(TB, 0.12, 24)
        xs = sgn * 0.4 * leaf.w(ts) * np.clip((TB - ts) / 0.07, 0, 1) ** 0.5
        zs = leaf.mid_z(ts, xs, 0.1)
        out.append((core.smooth_path(np.stack([xs, leaf.y(ts), zs], -1), 50), 6.0))
    return out


def cystogenous_cells(leaf, rng, h=1.0, spacing=13.0, dorsal=40.0, ventral=16.0):
    """Ghiandole cistogene: cellule poliedriche accostate che riempiono il parenchima, fitte sul dorso e ai lati,
    in uno strato più sottile sul ventre; lasciano libere le ventose, la faringe, l'intestino e la vescica."""
    from scipy.spatial import cKDTree
    tt = np.linspace(0, 1, 200)
    wmax = float(leaf.w(tt).max())
    zmax = float(leaf.z_top(tt, 0).max())
    zmin = float(leaf.z_bot(tt, 0).min())
    lo = np.array([-wmax - 3, leaf.y0 - 3, zmin - 3])
    hi = np.array([wmax + 3, leaf.y0 + L + 3, zmax + 3])
    g = sdf.Grid(lo, hi, h)
    sl, X, Y, Z = g.all()
    X, Y, Z = np.broadcast_arrays(X, Y, Z)
    D = leaf.depth(X, Y, Z)
    t = np.clip(leaf.t_of_y(Y), 0, 1)
    zmid = leaf.mid_z(t, np.minimum(np.abs(X), leaf.w(t)))
    thick = np.where(Z < zmid, ventral, dorsal)
    d = np.maximum(2.5 - D, D - thick)
    for (ts, xs, R, depth, rim, side) in leaf.suckers:          # ventose
        ys = float(leaf.y(ts))
        r = np.sqrt((X - xs) ** 2 + (Y - ys) ** 2)
        zc = float(leaf.mid_z(ts, xs, 0.4))
        d = np.maximum(d, -np.maximum(r - (R + 4.0), Z - zc))
    yp = float(leaf.y(TP))                                        # faringe
    ph = np.sqrt((X / 17.0) ** 2 + ((Y - yp) / 19.0) ** 2 + ((Z - float(leaf.mid_z(TP, 0))) / 17.0) ** 2) - 1
    d = np.maximum(d, -ph * 14.0)
    for P, r in gut_paths(leaf):                                  # intestino
        seg = core.smooth_path(P, max(4, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())))
        dist = cKDTree(seg).query(np.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], -1),
                                  distance_upper_bound=r + 8)[0].reshape(X.shape)
        d = np.maximum(d, (r + 2.5) - np.minimum(dist, 1e3))
    yb = float(leaf.y(0.05))                                      # vescica escretrice
    ves = np.sqrt((X / 19.0) ** 2 + ((Y - yb) / 16.0) ** 2 + ((Z - float(leaf.mid_z(0.05, 0))) / 16.0) ** 2) - 1
    d = np.maximum(d, -ves * 14.0)
    C = sdf.dart_throw(d, X, Y, Z, 4000, spacing, rng, margin=2.0)
    cell, _ = sdf.voronoi_field(C, X, Y, Z, gap=1.3)
    g.d[sl] = np.maximum(cell, d).astype(np.float32)
    v, f = g.mesh()
    v = sdf.taubin(v, f, iters=6)
    return v, f, len(C)


def build(coll, parent=None, seed=17, spines=True, tail=True, materials=None, name='Cercaria',
          tail_angle=0.55, tail_phase=1.3):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    leaf = make_leaf()
    root = core.empty(name, coll, parent=parent, size=80)
    V, F = leaf.mesh(nu=240, nv=288)
    V = core.surface_bumps(V, F, rng, spacing=10.0, amp=0.9)      # le cellule sollevano appena il tegumento
    core.mesh_object('cercaria · corpo', V, F, coll, parent=root, material=M['corpo'])

    # ghiandole cistogene
    V, F, n = cystogenous_cells(leaf, rng)
    ob = core.mesh_object('cercaria · ghiandole cistogene', V, F, coll, parent=root, material=M['cistogene'])
    ob['cellule'] = n

    # ventose (anelli muscolari), faringe, esofago e ciechi
    parts = []
    for (ts, xs, R, depth, rim, side) in leaf.suckers:
        y = float(leaf.y(ts))
        zb = float(leaf.z_bot(ts, xs))
        parts.append(core.torus_mesh((xs, y, zb + 0.36 * R + 2.0), 0.6 * R, 0.36 * R))
    V, F = core.join_arrays(parts)
    core.mesh_object('cercaria · ventose', V, F, coll, parent=root, material=M['muscolo'])
    V, F = core.uv_ellipsoid((0, float(leaf.y(TP)), float(leaf.mid_z(TP, 0))), (10.0, 12.0, 10.0), nu=14, nv=20)
    core.mesh_object('cercaria · faringe', V, F, coll, parent=root, material=M['muscolo'])
    V, F = core.join_arrays([core.tube(P, r, nv=12) for P, r in gut_paths(leaf)])
    core.mesh_object('cercaria · intestino', V, F, coll, parent=root, material=M['intestino'])

    # vescica escretrice, al polo posteriore
    V, F = core.uv_ellipsoid((0, float(leaf.y(0.05)), float(leaf.mid_z(0.05, 0))), (13.0, 9.0, 10.0), nu=12, nv=16)
    core.mesh_object('cercaria · vescica escretrice', V, F, coll, parent=root, material=M['vescica'])

    if tail:
        y_edge = leaf.y0                                     # bordo posteriore del corpo: da qui la coda si piega
        bend_len = y_edge - (TAIL_BASE - TAIL)
        V, F = tail_mesh()
        ob = core.mesh_object('cercaria · coda', V, F, coll, parent=root, material=M['coda'])
        gn.add_wave(ob, y_edge, bend_len, angle=tail_angle, wavelength=0.95 * TAIL, phase=tail_phase)
        # 32 papille sensoriali sulla linea medio-ventrale della coda
        s = np.linspace(0.06, 0.9, 32)
        pts = [core.uv_ellipsoid((0, TAIL_BASE - si * TAIL, -0.9 * float(tail_radius(si)) + 0.5), (1.7, 1.7, 1.3),
                                 nu=6, nv=8) for si in s]
        V, F = core.join_arrays(pts)
        ob = core.mesh_object('cercaria · papille della coda', V, F, coll, parent=root, material=M['muscolo'])
        gn.add_wave(ob, y_edge, bend_len, angle=tail_angle, wavelength=0.95 * TAIL, phase=tail_phase)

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
        'corpo': mat.tissue('cercaria · tessuto', density=0.0012, color=(0.9, 0.88, 0.82), roughness=0.3,
                            gloss=0.55, absorption=(0.85, 0.8, 0.7), granules=(3.0, 4.0),
                            rim=(0.02, (0.95, 0.93, 0.88), 0.45)),
        'cistogene': mat.organ('cercaria · ghiandole cistogene', density=0.0035, color=(0.86, 0.74, 0.54),
                               absorption=(0.62, 0.48, 0.28), granules=(2.6, 6.0), mottle=(12.0, 0.85)),
        'muscolo': mat.organ('cercaria · muscolo', density=0.02, color=(0.93, 0.91, 0.87),
                             absorption=(0.85, 0.8, 0.75)),
        'intestino': mat.organ('cercaria · intestino', density=0.008, color=(0.88, 0.85, 0.78),
                               absorption=(0.8, 0.75, 0.65)),
        'vescica': mat.organ('cercaria · vescica', density=0.002, color=(0.9, 0.9, 0.9), absorption=(0.95, 0.95, 0.95)),
        'coda': mat.tissue('cercaria · coda', density=0.003, color=(0.92, 0.91, 0.88), roughness=0.3, gloss=0.55,
                           absorption=(0.9, 0.88, 0.84), granules=(3.0, 4.0), mottle=(9.0, 0.5),
                           rim=(0.03, (0.95, 0.94, 0.9), 0.6)),
        'spine': mat.translucent('cercaria · spine', color=(0.96, 0.94, 0.86), scatter=0.15, roughness=0.2),
    }
