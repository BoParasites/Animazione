"""Metacercaria: cisti attaccata a un supporto, con la giovane ripiegata dentro.

Dati: la parete esterna della cisti si forma dai granuli secreti dal tegumento di tutto il corpo tranne la ventosa
ventrale; quasi tutti i granuli diventano fibrille che formano lo spesso strato esterno spugnoso; la cisti interna
all'inizio aderisce alla metacercaria, poi si distende, e a cisti finita la metacercaria giace libera nella cisti
interna, piatta e circolare; il tappo ventrale è formato dalla ventosa ventrale (Køie et al. 1977); parete esterna
color cuoio ("tan-colored") e parete interna distinte (Han Hsu 1986); in F. gigantica lo strato più esterno è
ruvido con solchi irregolari e gli strati sotto sono lisci (Mohamed et al. 1999).

Stime mie: diametro esterno ~250 µm e altezza ~160 µm (le fonti divulgative danno ~0,2 mm per la metacercaria),
spessore della parete esterna (~22 µm in alto, ~8 µm alla base), cisti interna 190 × 95 µm, tappo di ~50 µm;
la giovane dentro è la stessa del modello "giovane", ridotta al 72 % e incurvata a C.
"""
import math

import numpy as np

from .. import core, mat, sdf
from . import giovane as GI

R_OUT = 125.0
H_OUT = 160.0
INNER = (95.0, 95.0, 46.0)
INNER_Z = 62.0


def curl_objects(root, base, length, curl, skip=('forma',)):
    """Incurva nel piano X-Y (come il modificatore "Flessione a onda" con il solo Ricciolo) le mesh sotto root:
    la piega parte da y = base e va verso -y per length µm."""
    k = curl / length
    for ob in root.children_recursive:
        if ob.type != 'MESH' or any(s in ob.name for s in skip):
            continue
        me = ob.data
        n = len(me.vertices)
        V = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        u = np.clip(base - V[:, 1], 0, length)
        th = k * u
        X = (1 - np.cos(th)) / k
        Y = base - np.sin(th) / k
        x = V[:, 0]
        W = np.stack([X + x * np.cos(th), Y + x * np.sin(th), V[:, 2]], -1)
        W[V[:, 1] > base] = V[V[:, 1] > base]
        me.vertices.foreach_set('co', W.reshape(-1).astype(np.float32))
        me.update()


def mesh_bounds(root, skip=('forma',)):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for ob in root.children_recursive:
        if ob.type != 'MESH' or any(s in ob.name for s in skip):
            continue
        n = len(ob.data.vertices)
        V = np.empty(n * 3)
        ob.data.vertices.foreach_get('co', V)
        V = V.reshape(-1, 3)
        lo = np.minimum(lo, V.min(0))
        hi = np.maximum(hi, V.max(0))
    return lo, hi


def outer_wall(rng, h=1.0, rough=3.0):
    """Parete esterna: cupola a base piatta, spessa e ruvida fuori (solchi irregolari), liscia dentro."""
    from scipy.ndimage import gaussian_filter
    c = np.array([0.0, 0.0, H_OUT - 95.0])
    radii = np.array([R_OUT, R_OUT, 95.0])
    lo = np.array([-R_OUT - 10, -R_OUT - 10, -4.0])
    hi = np.array([R_OUT + 10, R_OUT + 10, H_OUT + 10])
    g = sdf.Grid(lo, hi, h)
    sl, X, Y, Z = g.all()
    f, _, _ = sdf.ellipsoid(c, radii)
    d = f(X, Y, Z)
    d = sdf.smax(d, -Z + 0.0 * d, 8.0)                                  # base piatta (z = 0)
    # solchi: rumore liscio solo fuori
    noise = gaussian_filter(rng.normal(size=d.shape).astype(np.float32), sigma=3.5 / h)
    noise /= noise.std() + 1e-9
    ridges = 1.0 - np.abs(np.tanh(noise * 1.2))                         # creste e solchi
    d_out = d + rough * (0.6 * noise + 0.8 * ridges)
    # spessore: ~22 µm in alto, ~8 alla base
    t = 8.0 + 14.0 * np.clip(Z / H_OUT, 0, 1) ** 0.7
    d_in = sdf.smax(f(X, Y, Z) + t, -Z + 2.0, 4.0)                       # cavità interna, appena sopra la base
    g.d[sl] = np.maximum(d_out, -d_in).astype(np.float32)
    v, fc = g.mesh()
    v = sdf.taubin(v, fc, iters=6)
    return v, fc


def inner_cyst(h=0.8, wall=4.0):
    """Cisti interna: lente piatta e circolare a parete sottile, con il tappo ventrale verso la base."""
    c = np.array([0.0, 0.0, INNER_Z])
    lo = c - np.array(INNER) - 6
    hi = c + np.array(INNER) + 6
    lo[2] = min(lo[2], 4.0)
    g = sdf.Grid(lo, hi, h)
    sl, X, Y, Z = g.all()
    f, _, _ = sdf.ellipsoid(c, INNER)
    d = f(X, Y, Z)
    shell = np.maximum(d, -d - wall)
    fp, _, _ = sdf.ellipsoid(np.array([0.0, 0.0, INNER_Z - INNER[2] + 6.0]), (26.0, 26.0, 11.0))
    plug = fp(X, Y, Z)
    g.d[sl] = sdf.smin(shell, plug, 5.0).astype(np.float32)
    v, fc = g.mesh()
    v = sdf.taubin(v, fc, iters=6)
    return v, fc


def build(coll, parent=None, seed=23, materials=None, name='Metacercaria', juvenile=True):
    rng = np.random.default_rng(seed)
    M = materials or make_materials()
    root = core.empty(name, coll, parent=parent, size=100)
    V, F = outer_wall(rng)
    core.mesh_object('metacercaria · parete esterna', V, F, coll, parent=root, material=M['esterna'])
    V, F = inner_cyst()
    core.mesh_object('metacercaria · cisti interna e tappo', V, F, coll, parent=root, material=M['interna'])
    root['diametro_um'] = 2 * R_OUT
    if not juvenile:
        return root
    jr, leaf = GI.build(coll, parent=root, spines=False, name='metacercaria · giovane')
    curl_objects(jr, GI.L / 2, GI.L, 2.6)
    lo, hi = mesh_bounds(jr)
    ctr = 0.5 * (lo + hi)
    s = 0.72
    Rz = core.rot_axis((0, 0, 1), 0.5)
    core.set_transform(jr, Rz, np.array([0.0, 0.0, INNER_Z - 4.0]) - s * (Rz @ ctr), s)
    return root


def make_materials():
    return {
        'esterna': mat.tissue('metacercaria · parete esterna', density=0.012, color=(0.88, 0.74, 0.5),
                              absorption=(0.66, 0.46, 0.22), granules=(1.6, 3.5), cells=(7.0, 0.45),
                              roughness=0.45, gloss=0.4, surface_tint=(0.98, 0.94, 0.86),
                              rim=(0.012, (0.92, 0.82, 0.62), 0.35)),
        'interna': mat.tissue('metacercaria · cisti interna', density=0.02, color=(0.95, 0.92, 0.84),
                              absorption=(0.88, 0.82, 0.66), roughness=0.2, gloss=0.6,
                              rim=(0.01, (0.96, 0.94, 0.88), 0.3)),
    }
