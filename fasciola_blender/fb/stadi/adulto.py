"""Adulto (fegato, dotti biliari).

Dati: tegumento con spine che diventano a più punte (10–15 punte davanti, fino a 30 dietro), anelli di spine
davanti alla ventosa ventrale per tutta la vita (Bennett 1975, J Parasitol 61:892). Dai manuali: corpo a foglia
di 20–30 × 8–13 mm con cono cefalico e "spalle"; ventosa orale all'apice del cono, ventrale alla sua base;
intestino a due ciechi con molti rami laterali ramificati fino alla parte posteriore; due testicoli molto
ramificati uno dietro l'altro nel campo centrale; ovario ramificato davanti ai testicoli, da un lato; vitellarie a
follicoli nei campi laterali, che dietro ai testicoli occupano tutta la larghezza; dotti vitellini trasversi fino
alla ghiandola di Mehlis; utero corto e avvolto fra ovario e ventosa ventrale, pieno di uova giallo-brune; tasca
del cirro e poro genitale davanti alla ventosa ventrale.

Stime mie: misure (25 × 10,4 mm, spessore 1,25 mm, cono di 4 mm), diametro delle ventose (1,0 e 1,6 mm),
disposizione e calibro dei rami (generati con un algoritmo di crescita, non copiati da un esemplare), numero di
follicoli (~4000), uova nell'utero (~3000), spine (~31000, lunghe ~50 µm; un adulto vero ne ha molte di più).
"""
import math

import numpy as np

from .. import core, gn, mat, sdf
from .verme import Leaf, branches, colonize, murray_radii, spine_mesh, spine_points

L = 25000.0
T_SHOULDER = 0.84


def make_leaf():
    leaf = Leaf(L,
                halfwidth=[(0, 0.0), (0.01, 0.015), (0.04, 0.04), (0.1, 0.08), (0.2, 0.13), (0.35, 0.17),
                           (0.5, 0.198), (0.65, 0.207), (0.75, 0.198), (0.8, 0.182), (0.822, 0.155),
                           (0.836, 0.095), (0.85, 0.07), (0.9, 0.059), (0.95, 0.046), (0.98, 0.031),
                           (0.995, 0.015), (1.0, 0.0)],
                thickness=[(0, 0.0), (0.01, 0.008), (0.05, 0.018), (0.2, 0.035), (0.45, 0.048), (0.6, 0.05),
                           (0.75, 0.046), (0.82, 0.04), (0.86, 0.034), (0.95, 0.026), (0.99, 0.012), (1.0, 0.0)],
                dorsal=0.55, edge_exp=1.3)
    leaf.add_sucker(0.972, 0.0, 440.0, 200.0, 90.0)       # ventosa orale (subterminale)
    leaf.add_sucker(0.823, 0.0, 800.0, 360.0, 200.0)      # ventosa ventrale
    leaf.add_sucker(0.848, 0.0, 150.0, 60.0, 25.0)        # poro genitale
    return leaf


def _sample_in(leaf, rng, n, tlo, thi, test, margin=200.0):
    """n punti (x, y) dentro il contorno, fra t = tlo e thi, che soddisfano test(t, x, w)."""
    out = []
    tries = 0
    while len(out) < n and tries < n * 60:
        tries += 1
        t = rng.uniform(tlo, thi)
        w = float(leaf.w(t))
        x = rng.uniform(-w, w)
        if abs(x) > w - margin or not test(t, x, w):
            continue
        out.append((x, float(leaf.y(t))))
    return np.asarray(out)


def _tree_sdf(grid, P3, parent, radii, k):
    for br in branches(parent):
        if len(br) < 2:
            continue
        sdf.path(P3[br], radii[br], grid, k=k)


def _grid_for(leaf, tlo, thi, xfrac=1.0, pad=400.0, h=30.0):
    ts = np.linspace(tlo, thi, 50)
    w = float(leaf.w(ts).max()) * xfrac
    zt = float(leaf.z_top(ts, 0).max())
    zb = float(leaf.z_bot(ts, 0).min())
    lo = np.array([-w - pad, float(leaf.y(tlo)) - pad, zb - pad])
    hi = np.array([w + pad, float(leaf.y(thi)) + pad, zt + pad])
    return sdf.Grid(lo, hi, h)


def _mesh_from(grid, smooth=6):
    v, f = grid.mesh()
    return sdf.taubin(v, f, iters=smooth), f


def caeca(leaf, rng):
    t_b = 0.86                                           # biforcazione, davanti alla ventosa ventrale
    roots, fixed = [], []
    for sgn in (-1, 1):
        ts = np.linspace(t_b, 0.03, 70)
        w = leaf.w(ts)
        x = sgn * np.minimum(0.2 * w, 1900.0) * np.clip((t_b - ts) / 0.035, 0, 1) ** 0.5
        x += sgn * 0.012 * w * np.sin(ts * 31 + sgn)
        start = len(roots)
        for i, (xi, ti) in enumerate(zip(x, ts)):
            roots.append((xi, float(leaf.y(ti))))
            fixed.append(-1 if i == 0 else start + i - 1)
    att = _sample_in(leaf, rng, 14000, 0.02, T_SHOULDER - 0.015, lambda t, x, w: True, margin=260.0)
    nodes, parent = colonize(np.asarray(roots), att, step=140.0, infl=650.0, kill=230.0, max_iter=400,
                             fixed=fixed, jitter=0.35, rng=rng)
    radii = murray_radii(parent, 65.0, exponent=2.6, r_max=240.0)
    radii[:len(roots)] = np.maximum(radii[:len(roots)], 190.0)
    t = leaf.t_of_y(nodes[:, 1])
    z = leaf.mid_z(t, nodes[:, 0], 0.22)
    P3 = np.stack([nodes[:, 0], nodes[:, 1], z], -1)
    g = _grid_for(leaf, 0.0, t_b + 0.12, h=32.0)
    _tree_sdf(g, P3, parent, radii, k=70.0)
    # esofago dalla faringe alla biforcazione
    tq = np.linspace(0.955, t_b, 12)
    E = np.stack([0 * tq, leaf.y(tq), leaf.mid_z(tq, 0, 0.1)], -1)
    sdf.path(E, np.full(len(tq), 110.0), g, k=60.0)
    return _mesh_from(g), len(nodes)


def branched_organ(leaf, rng, tlo, thi, field, root_xy, n_att, step, infl, kill, r_tip, r_max, frac, h=26.0):
    att = _sample_in(leaf, rng, n_att, tlo, thi, field, margin=350.0)
    nodes, parent = colonize(np.asarray([root_xy]), att, step=step, infl=infl, kill=kill, max_iter=300,
                             jitter=0.3, rng=rng)
    radii = murray_radii(parent, r_tip, exponent=2.4, r_max=r_max)
    t = leaf.t_of_y(nodes[:, 1])
    z = leaf.mid_z(t, nodes[:, 0], frac) + rng.normal(0, 40.0, len(nodes))
    P3 = np.stack([nodes[:, 0], nodes[:, 1], z], -1)
    g = _grid_for(leaf, tlo - 0.02, thi + 0.02, h=h)
    _tree_sdf(g, P3, parent, radii, k=50.0)
    return _mesh_from(g)


def uterus_path(leaf, rng, n=900):
    """Utero: anse fitte fra la ghiandola di Mehlis (dietro) e il poro genitale (davanti alla ventosa ventrale)."""
    s = np.linspace(0, 1, n)
    t = 0.662 + (0.846 - 0.662) * s
    w = leaf.w(t)
    env = np.sin(np.pi * np.clip(s * 1.05, 0, 1)) ** 0.6
    # davanti si stringe attorno alla ventosa ventrale (la scavalca sul dorso)
    x = 0.34 * w * env * np.sin(2 * np.pi * 7.5 * s + 0.6) + 0.06 * w * np.sin(2 * np.pi * 23 * s)
    zf = 0.35 * np.sin(2 * np.pi * 5 * s + 1.0) + np.where((t > 0.79) & (t < 0.86), 0.6, 0.0)
    z = leaf.mid_z(t, x, zf)
    P = np.stack([x, leaf.y(t), z], -1)
    r = 260.0 * (0.75 + 0.25 * np.sin(2 * np.pi * 3 * s + 0.4) ** 2) * np.clip(s / 0.05, 0.5, 1) * \
        np.clip((1 - s) / 0.06, 0.45, 1)
    return core.smooth_path(P, n), np.interp(np.linspace(0, 1, n), s, r)


def build(coll, parent=None, seed=3, materials=None, name='Adulto', spines=True, eggs=True):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    leaf = make_leaf()
    root = core.empty(name, coll, parent=parent, size=2000)
    V, F = leaf.mesh(nu=420, nv=320)
    V = core.surface_bumps(V, F, rng, spacing=260.0, amp=14.0)
    core.mesh_object('adulto · corpo', V, F, coll, parent=root, material=M['corpo'])

    # ventose, faringe, tasca del cirro
    parts = []
    for (ts, xs, R, depth, rim, side) in leaf.suckers[:2]:
        y = float(leaf.y(ts))
        zb = float(leaf.z_bot(ts, xs))
        parts.append(core.torus_mesh((xs, y, zb + 0.36 * R + 60.0), 0.6 * R, 0.36 * R, nu=56, nv=20))
    tp = 0.945
    parts.append(core.uv_ellipsoid((0, float(leaf.y(tp)), float(leaf.mid_z(tp, 0, -0.1))), (300.0, 380.0, 260.0)))
    V, F = core.join_arrays(parts)
    core.mesh_object('adulto · ventose e faringe', V, F, coll, parent=root, material=M['muscolo'])
    a = np.array([150.0, float(leaf.y(0.849)), float(leaf.mid_z(0.849, 150, 0.3))])
    b = np.array([420.0, float(leaf.y(0.806)), float(leaf.mid_z(0.806, 420, 0.45))])
    V, F = core.tube(core.smooth_path(np.stack([a, 0.5 * (a + b) + [80, 0, 0], b]), 20),
                     np.linspace(170, 260, 20), nv=16)
    core.mesh_object('adulto · tasca del cirro', V, F, coll, parent=root, material=M['cirro'])

    # intestino
    (V, F), n = caeca(leaf, rng)
    ob = core.mesh_object('adulto · intestino', V, F, coll, parent=root, material=M['intestino'])
    ob['nodi'] = n

    # testicoli (anteriore e posteriore), ovario, ghiandola di Mehlis
    def field_t(tlo, thi):
        return lambda t, x, w: abs(x) < 0.58 * w * math.sin(math.pi * (t - tlo) / (thi - tlo)) ** 0.35
    tA = (0.45, 0.63)
    tB = (0.25, 0.45)
    VA, FA = branched_organ(leaf, rng, *tA, field_t(*tA), (0.0, float(leaf.y(0.54))), 1300, 115.0, 900.0, 150.0,
                            50.0, 165.0, -0.15)
    VB, FB = branched_organ(leaf, rng, *tB, field_t(*tB), (0.0, float(leaf.y(0.35))), 1300, 115.0, 900.0, 150.0,
                            50.0, 165.0, -0.15)
    V, F = core.join_arrays([(VA, FA), (VB, FB)])
    core.mesh_object('adulto · testicoli', V, F, coll, parent=root, material=M['testicoli'])
    to = (0.645, 0.73)
    V, F = branched_organ(leaf, rng, *to, lambda t, x, w: 0.04 * w < x < 0.42 * w,
                          (0.12 * float(leaf.w(0.665)), float(leaf.y(0.665))), 320, 95.0, 700.0, 120.0,
                          45.0, 130.0, -0.25, h=22.0)
    core.mesh_object('adulto · ovario', V, F, coll, parent=root, material=M['ovario'])
    tm = 0.655
    mehlis = np.array([0.0, float(leaf.y(tm)), float(leaf.mid_z(tm, 0, -0.1))])
    V, F = core.uv_ellipsoid(mehlis, (380.0, 320.0, 260.0), nu=20, nv=28)
    core.mesh_object('adulto · ghiandola di Mehlis', V, F, coll, parent=root, material=M['mehlis'])

    # vitellarie: follicoli nei campi laterali e, dietro ai testicoli, su tutta la larghezza
    pts = _sample_in(leaf, rng, 4200, 0.025, 0.815,
                     lambda t, x, w: abs(x) > 0.62 * w or t < 0.22, margin=180.0)
    t = leaf.t_of_y(pts[:, 1])
    z = leaf.mid_z(t, pts[:, 0], rng.uniform(-0.55, 0.55, len(pts)))
    P = np.stack([pts[:, 0], pts[:, 1], z], -1)
    sph = core.uv_ellipsoid((0, 0, 0), (1.0, 1.0, 1.0), nu=8, nv=12)
    tmpl = core.mesh_object('forma · follicolo vitellino', sph[0], sph[1], coll, material=M['vitellarie'])
    tmpl.location = (-30000, 0, 0)
    tmpl.hide_render = True
    rot = rng.uniform(0, 2 * math.pi, (len(P), 3))
    pc = core.point_cloud('adulto · vitellarie', coll, P, parent=root, rot=rot,
                          scl=rng.uniform(75.0, 125.0, len(P)), ph=np.zeros(len(P)))
    gn.add_instancer(pc, tmpl)
    # dotti vitellini trasversi
    ducts = []
    for sgn in (-1, 1):
        xs = np.linspace(sgn * 0.66 * float(leaf.w(tm)), 0, 30)
        ys = np.full(30, float(leaf.y(tm))) + 120 * np.sin(np.linspace(0, np.pi, 30))
        Pd = np.stack([xs, ys, leaf.mid_z(tm, xs, -0.05)], -1)
        ducts.append(core.tube(core.smooth_path(Pd, 40), 70.0, nv=10))
    V, F = core.join_arrays(ducts)
    core.mesh_object('adulto · dotti vitellini', V, F, coll, parent=root, material=M['vitellarie'])

    # utero con le uova
    Pu, Ru = uterus_path(leaf, rng)
    V, F = core.tube(Pu, Ru, nv=14)
    core.mesh_object('adulto · utero', V, F, coll, parent=root, material=M['utero'])
    if eggs:
        k = 3000
        idx = rng.integers(0, len(Pu), k)
        Tn, Nn, Bn = core.frames_along(Pu)
        ang = rng.uniform(0, 2 * math.pi, k)
        rad = np.sqrt(rng.uniform(0, 1, k)) * Ru[idx] * 0.7
        E = Pu[idx] + (np.cos(ang) * rad)[:, None] * Nn[idx] + (np.sin(ang) * rad)[:, None] * Bn[idx]
        egg = core.uv_ellipsoid((0, 0, 0), (0.5 * 0.56, 0.5, 0.5 * 0.56), nu=10, nv=14)
        tmpl = core.mesh_object('forma · uovo nell\'utero', egg[0], egg[1], coll, material=M['uova'])
        tmpl.location = (-30000, 2000, 0)
        tmpl.hide_render = True
        pc = core.point_cloud('adulto · uova', coll, E, parent=root, rot=rng.uniform(0, 2 * math.pi, (k, 3)),
                              scl=rng.uniform(125.0, 150.0, k), ph=np.zeros(k))
        gn.add_instancer(pc, tmpl)

    if spines:
        sV, sF = spine_mesh(50.0, 38.0, points=12)
        tmpl = core.mesh_object('forma · spina a più punte', sV, sF, coll, smooth=False, material=M['spine'])
        tmpl.location = (-30000, -2000, 0)
        tmpl.hide_render = True
        rings = [(t, 260) for t in np.linspace(0.835, 0.975, 34)]
        p, rot, scl, ph, _ = spine_points(leaf, rng, rings=rings, scattered=22000, scatter_t=(0.02, 0.84),
                                          scatter_density=lambda t, ph: 0.25 + 0.75 * t ** 1.5,
                                          avoid=[(s[0], s[1], s[2] * 0.6) for s in leaf.suckers], tilt=0.5,
                                          size=(0.7, 1.05), ring_jitter=0.0016)
        pc = core.point_cloud('adulto · spine', coll, p, parent=root, rot=rot, scl=scl, ph=ph)
        gn.add_instancer(pc, tmpl)
    root['lunghezza_um'] = L
    return root, leaf


def make_materials():
    return {
        'corpo': mat.tissue('adulto · tessuto', density=0.0006, color=(0.8, 0.74, 0.64), roughness=0.35, gloss=0.6,
                            absorption=(0.74, 0.64, 0.5), granules=(70.0, 1.2), rim=(0.012, (0.9, 0.85, 0.76), 0.3)),
        'muscolo': mat.organ('adulto · muscolo', density=0.0018, color=(0.88, 0.82, 0.74),
                             absorption=(0.8, 0.7, 0.58)),
        'cirro': mat.organ('adulto · tasca del cirro', density=0.0025, color=(0.92, 0.88, 0.82),
                           absorption=(0.85, 0.78, 0.68)),
        'intestino': mat.organ('adulto · intestino', density=0.006, color=(0.3, 0.2, 0.12),
                               absorption=(0.16, 0.09, 0.05), granules=(60.0, 1.5)),
        'testicoli': mat.organ('adulto · testicoli', density=0.004, color=(0.95, 0.93, 0.88),
                               absorption=(0.9, 0.86, 0.78), granules=(40.0, 1.0)),
        'ovario': mat.organ('adulto · ovario', density=0.004, color=(0.95, 0.9, 0.86), absorption=(0.9, 0.8, 0.74)),
        'mehlis': mat.organ('adulto · ghiandola di Mehlis', density=0.003, color=(0.95, 0.93, 0.88),
                            absorption=(0.9, 0.86, 0.78)),
        'vitellarie': mat.organ('adulto · vitellarie', density=0.007, color=(0.97, 0.92, 0.72),
                                absorption=(0.92, 0.82, 0.55)),
        'utero': mat.organ('adulto · utero', density=0.0015, color=(0.9, 0.85, 0.75), absorption=(0.85, 0.75, 0.6)),
        'uova': mat.organ('adulto · uova', density=0.03, color=(0.7, 0.48, 0.2), absorption=(0.42, 0.24, 0.07)),
        'spine': mat.translucent('adulto · spine', color=(0.95, 0.92, 0.84), scatter=0.07, roughness=0.35,
                                 gloss=0.6),
    }
